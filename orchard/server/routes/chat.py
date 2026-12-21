import asyncio
import json
import logging
import os
import random
from collections import defaultdict
from collections.abc import AsyncIterable, Sequence
from contextlib import AsyncExitStack
from typing import Any

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import JSONResponse
from sse_starlette.sse import EventSourceResponse

from orchard.app.ipc_dispatch import EngineDisconnectedError
from orchard.clients.replay import splice_replays, take_replays
from orchard.defaults import MAX_GENERATED_TOKENS
from orchard.ipc.serialization import _build_request_payload
from orchard.ipc.utils import (
    ResponseDeltaDict,
    normalise_delta_payload,
    release_delta_resources,
)
from orchard.server.dependencies import IPCStateDep, ModelRegistryDep
from orchard.server.exceptions import InferenceError
from orchard.server.models.chat import (
    ChatCompletionChoice,
    ChatCompletionChunk,
    ChatCompletionChunkChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionUsage,
    ChatMessage,
)
from orchard.server.models.chat.logprobs import ChatCompletionLogProbs
from orchard.server.models.chat.output import (
    generate_chat_completion_id,
    get_current_timestamp,
)
from orchard.server.models.reasoning import DEFAULT_BOOLEAN_REASONING_EFFORT
from orchard.server.models.tools import ToolCall
from orchard.server.routes._common import (
    _ModelNotReadyError,
    managed_stream_session,
    resolve_model,
)
from orchard.server.utils.batching import normalize_chat_request

logger = logging.getLogger(__name__)

chat_router = APIRouter()


def _dedupe_stop_sequences(raw_stop: list[str] | str | None) -> list[str]:
    if isinstance(raw_stop, str):
        raw_stop = [raw_stop]
    return list(dict.fromkeys(item for item in raw_stop or [] if item))


@chat_router.post(
    "/chat/completions",
    summary="Create a chat completion",
    tags=["Chat"],
    response_model=None,  # Disable automatic response model to support streaming
)
async def handle_completion_request(
    request: ChatCompletionRequest,
    ipc_state: IPCStateDep,
    model_registry: ModelRegistryDep,
) -> ChatCompletionResponse | EventSourceResponse | JSONResponse:
    """
    Handles requests to the `/v1/chat/completions` endpoint.
    """
    logger.info("Chat completion request for model: %s", request.model)

    try:
        canonical_id, model_info = await resolve_model(model_registry, request.model)
    except _ModelNotReadyError as exc:
        return exc.response

    formatter = model_info.formatter
    model_path = model_info.model_path

    try:
        normalized_instances = normalize_chat_request(request)
    except ValueError as exc:
        logger.error("Validation error normalizing batch parameters: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    batch_size = len(normalized_instances)
    logger.debug("Normalized chat batch size: %d", batch_size)
    request_fields = request.model_fields_set

    fanout_counts = [instance.best_of for instance in normalized_instances]
    final_candidate_counts = [
        instance.final_candidates for instance in normalized_instances
    ]
    total_expected_sequences = sum(fanout_counts)
    if total_expected_sequences <= 0:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="At least one candidate must be requested.",
        )

    if batch_size == 0:
        logger.error("No prompts provided.")
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="At least one prompt is required.",
        )

    prompt_payloads: list[dict[str, Any]] = []
    thinking_flags: list[bool] = []
    reasoning_inputs = request.get_normalized_field("reasoning")
    for instance in normalized_instances:
        # Replies this model generated earlier in the conversation are sent as their
        # token ids when the engine takes token segments.
        messages_as_dicts, replays = take_replays(
            [msg.model_dump(exclude_none=True) for msg in instance.messages],
            canonical_id if model_info.takes_token_segments() else None,
        )
        core_tools_payload = (
            [tool.to_dict() for tool in instance.tools] if instance.tools else None
        )
        if core_tools_payload:
            core_tools_payload.sort(key=lambda tool: tool.get("name", ""))
        tool_schemas_str = json.dumps(core_tools_payload) if core_tools_payload else ""
        max_generated_tokens = instance.max_completion_tokens or MAX_GENERATED_TOKENS
        native_reasoning = formatter.supports_native_thinking()
        reasoning_input = reasoning_inputs[instance.prompt_index]
        default_reasoning = (
            native_reasoning
            and instance.reasoning_effort is None
            and reasoning_input is not False
        )
        reasoning_effort = instance.reasoning_effort or (
            DEFAULT_BOOLEAN_REASONING_EFFORT if default_reasoning else None
        )
        reasoning_flag = reasoning_effort is not None and native_reasoning
        thinking_flags.append(reasoning_flag)
        prompt_text = formatter.apply_template(
            messages_as_dicts,
            reasoning=reasoning_flag,
            reasoning_effort=reasoning_effort,
            tools=core_tools_payload,
        )
        logger.info("Prompt text: %s", prompt_text)
        stop_sequences = _dedupe_stop_sequences(instance.stop_sequences)
        response_format_str = (
            json.dumps(instance.response_format.to_dict())
            if instance.response_format
            else ""
        )
        generation_defaults = formatter.get_generation_defaults(
            "recommended" if instance.deterministic else "default"
        )
        temperature = instance.temperature
        top_p = instance.top_p
        top_k = instance.top_k
        min_p = instance.min_p
        if "temperature" not in request_fields:
            temperature = float(generation_defaults.get("temperature", temperature))
        if "top_p" not in request_fields:
            top_p = float(generation_defaults.get("top_p", top_p or 1.0))
        if "top_k" not in request_fields:
            top_k = int(
                generation_defaults.get("top_k", top_k if top_k is not None else -1)
            )
        if "min_p" not in request_fields:
            min_p = float(generation_defaults.get("min_p", min_p or 0.0))
        frequency_penalty = float(generation_defaults.get("frequency_penalty", 0.0))
        presence_penalty = float(generation_defaults.get("presence_penalty", 0.0))
        repetition_context_size = int(
            generation_defaults.get("repetition_context_size", 60)
        )
        repetition_penalty = float(generation_defaults.get("repetition_penalty", 1.0))

        prompt_text, layout, token_segments = splice_replays(
            prompt_text,
            [{"type": "text", "length": len(prompt_text.encode("utf-8"))}],
            replays,
        )

        payload: dict[str, Any] = {
            "prompt": prompt_text,
            "sampling_params": {
                "temperature": temperature,
                "top_p": top_p if top_p is not None else 1.0,
                "top_k": top_k if top_k is not None else -1,
                "min_p": min_p if min_p is not None else 0.0,
                "rng_seed": 11
                if instance.deterministic
                else random.randint(0, 2**32 - 1),
                "deterministic": instance.deterministic,
            },
            "logits_params": {
                "top_logprobs": instance.top_logprobs,
                "frequency_penalty": frequency_penalty,
                "logit_bias": {},
                "presence_penalty": presence_penalty,
                "repetition_context_size": repetition_context_size,
                "repetition_penalty": repetition_penalty,
            },
            "max_generated_tokens": max_generated_tokens,
            "stop_sequences": stop_sequences,
            "tool_schemas_json": tool_schemas_str,
            "active_tool_schemas_json": tool_schemas_str,
            "response_format_json": response_format_str,
            "image_buffers": [],
            "layout": layout,
            "token_segments": token_segments,
            "num_candidates": instance.best_of,
            "best_of": instance.best_of,
            "final_candidates": instance.final_candidates,
        }
        if instance.task is not None:
            payload["task_name"] = instance.task
        if reasoning_flag:
            payload["reasoning_effort"] = reasoning_effort

        payload["tool_calling_tokens"] = formatter.get_tool_calling_tokens()
        payload["output_frame_tokens"] = formatter.get_output_frame_tokens()
        payload["thinking_tokens"] = (
            formatter.get_thinking_tokens()
            if formatter.supports_native_thinking()
            else {"start": "", "end": ""}
        )
        payload["tool_choice"] = (
            request.tool_choice.to_dict() if request.tool_choice else "auto"
        )
        prompt_payloads.append(payload)

    current_request_id = await ipc_state.get_next_request_id()
    logger.debug("Generated request ID: %d", current_request_id)
    response_channel_id = ipc_state.response_channel_id or current_request_id

    response_queue = asyncio.Queue[ResponseDeltaDict]()
    request_completed = False
    exit_stack = AsyncExitStack()
    await exit_stack.enter_async_context(
        managed_stream_session(
            ipc_state,
            current_request_id,
            response_queue,
            cancel_on_exit=True,
            completed=lambda: request_completed,
        )
    )

    try:
        logger.debug("Submitting batched request %d to C++ engine", current_request_id)
        request_bytes = _build_request_payload(
            request_id=current_request_id,
            model_id=canonical_id,
            model_path=model_path,
            request_type="generation",
            response_channel_id=response_channel_id,
            prompts=prompt_payloads,
        )
        await ipc_state.send_request(request_bytes)
        logger.info("Submitted batched request %d successfully", current_request_id)
        if request.stream:
            logger.debug("Handling streaming for request %d", current_request_id)

            async def event_stream() -> AsyncIterable[dict[str, str]]:
                nonlocal request_completed
                try:
                    async for chunk in stream_response_generator(
                        current_request_id,
                        response_queue,
                        ipc_state,
                        request.model,
                        total_expected_sequences,
                        canonical_id,
                        thinking_flags,
                        released_text=model_info.releases_held_text,
                        include_usage=bool(
                            request.stream_options
                            and request.stream_options.include_usage
                        ),
                    ):
                        yield chunk
                    request_completed = True
                finally:
                    await exit_stack.aclose()

            return EventSourceResponse(
                content=event_stream(),
                media_type="text/event-stream",
            )

        logger.debug("Handling non-streaming for request %d", current_request_id)
        response_data = await gather_non_streaming_batch_response(
            current_request_id,
            response_queue,
            ipc_state,
            fanout_counts,
            final_candidate_counts,
            canonical_id,
            thinking_flags,
            released_text=model_info.releases_held_text,
        )
        usage = ChatCompletionUsage(
            input_tokens=response_data["prompt_tokens"],
            output_tokens=response_data["completion_tokens"],
            reasoning_tokens=response_data["reasoning_tokens"],
            cached_tokens=response_data["cached_tokens"],
            total_tokens=response_data["prompt_tokens"]
            + response_data["completion_tokens"]
            + response_data["reasoning_tokens"],
        )
        final_response = ChatCompletionResponse(
            id=generate_chat_completion_id(),
            created=get_current_timestamp(),
            model=request.model,
            choices=response_data["choices"],
            usage=usage,
        )
        logger.info("Non-streaming request %d successful.", current_request_id)
        request_completed = True
        await exit_stack.aclose()
        return final_response
    except HTTPException:
        await exit_stack.aclose()
        raise
    except (InferenceError, EngineDisconnectedError) as exc:
        await exit_stack.aclose()
        logger.error(
            "Inference error during chat request %d: %s",
            current_request_id,
            exc,
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc
    except Exception as e:
        await exit_stack.aclose()
        logger.exception("Error submitting request")
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred during completion.",
        ) from e


async def gather_non_streaming_batch_response(
    request_id: int,
    queue: asyncio.Queue[ResponseDeltaDict],
    ipc_state: IPCStateDep,
    prompt_fanout_counts: list[int],
    prompt_final_counts: list[int],
    generation_model: str | None = None,
    thinking_flags: Sequence[bool] = (),
    *,
    released_text: bool = False,
) -> dict[str, Any]:
    """Collects deltas for all sequences belonging to a parent request.

    `generation_model` is the canonical id of the model asked and `thinking_flags`
    the thinking mode each prompt was rendered with: given a model, every returned
    message carries a `generation` record made of both and the reply's token ids.

    ``released_text`` selects the complete engine text stream.
    """

    total_expected = sum(prompt_fanout_counts)
    prompt_states: list[list[dict[str, Any]]] = [
        [
            {
                "content": "",
                "message_order": [],
                "message_items": {},
                "reasoning": {},
                "tool_calls": {},
                "tokens": [],
                "finish_reason": "unknown",
                "completion_tokens": 0,
                "logprobs_entries": [],
                "sequence_id": None,
                "completed": False,
                "error_message": None,
                "cumulative_logprob": None,
                "generation_len": 0,
                "reasoning_tokens": 0,
            }
            for _ in range(candidate_count)
        ]
        for candidate_count in prompt_fanout_counts
    ]
    prompt_token_totals: list[int] = [0 for _ in prompt_fanout_counts]
    cached_token_totals: list[int] = [0 for _ in prompt_fanout_counts]

    remaining_sequences = total_expected

    while remaining_sequences > 0:
        try:
            delta = await ipc_state.next_delta(queue)
        except EngineDisconnectedError as exc:
            raise InferenceError(str(exc)) from exc
        except TimeoutError as exc:
            logger.error(
                "Timeout waiting for delta for non-streaming request %d", request_id
            )
            raise InferenceError("Timeout receiving response from engine.") from exc
        else:
            try:
                normalise_delta_payload(delta)
                prompt_index = delta.get("prompt_index")
                candidate_index = delta.get("candidate_index")
                sequence_id = delta.get("sequence_id")

                if (delta.get("finish_reason") or "").lower() == "error":
                    raise InferenceError(
                        delta.get("error_message")
                        or delta.get("error")
                        or delta.get("content")
                        or delta.get("message")
                        or "Inference request failed."
                    )

                if prompt_index is None or candidate_index is None:
                    logger.warning(
                        "Received delta missing prompt/candidate index for request %d: %s",
                        request_id,
                        delta,
                    )
                    continue

                if not (0 <= prompt_index < len(prompt_states)):
                    logger.warning(
                        "Prompt index %s out of range for request %d",
                        prompt_index,
                        request_id,
                    )
                    continue

                if not (0 <= candidate_index < len(prompt_states[prompt_index])):
                    logger.warning(
                        "Candidate index %s out of range for request %d prompt %d",
                        candidate_index,
                        request_id,
                        prompt_index,
                    )
                    continue

                state = prompt_states[prompt_index][candidate_index]
                if state["sequence_id"] is None and sequence_id is not None:
                    state["sequence_id"] = sequence_id

                prompt_token_count = delta.get("prompt_token_count", 0)
                if prompt_token_count > 0 and prompt_token_totals[prompt_index] == 0:
                    prompt_token_totals[prompt_index] = prompt_token_count

                cached_token_totals[prompt_index] = max(
                    cached_token_totals[prompt_index],
                    int(delta.get("cached_token_count") or 0),
                )
                state_events = delta.get("state_events") or []
                _collect_tool_calls(
                    state["tool_calls"],
                    state_events,
                    f"call_{request_id}_{prompt_index}_{candidate_index}",
                )
                if os.getenv("ORCHARD_DUMP_DELTAS"):
                    logger.info(
                        "DELTA-DUMP req=%s p=%s c=%s content=%r spans=%r final=%r",
                        request_id,
                        delta.get("prompt_index"),
                        delta.get("candidate_index"),
                        delta.get("content"),
                        [
                            (
                                event.get("item_type"),
                                event.get("event_type"),
                                str(event.get("delta", event.get("value", "")))[:60],
                            )
                            for event in state_events
                        ],
                        delta.get("finish_reason"),
                    )
                if state_events:
                    # Message content_delta spans are the ground truth for
                    # chat content: each span appears exactly once, so joining
                    # them survives coalesced deltas, and reasoning-item spans
                    # (whose text the wire mirrors into top-level content)
                    # stay out of message content. Every candidate carries
                    # state events (forked candidates clone their steppers),
                    # so all candidates assemble through this branch.
                    span_deltas: list[str] = []
                    message_order: list[tuple[int, str]] = state["message_order"]
                    message_items: dict[tuple[int, str], str] = state["message_items"]
                    delta_message_keys: list[tuple[int, str]] = []
                    completed_message_keys: set[tuple[int, str]] = set()
                    for event in state_events:
                        if event.get("item_type") != "message":
                            continue
                        key = (
                            int(event.get("output_index") or 0),
                            str(event.get("identifier") or "message"),
                        )
                        if key not in message_items:
                            message_order.append(key)
                            message_items[key] = ""
                        event_type = event.get("event_type")
                        if event_type == "content_delta":
                            piece = str(event.get("delta", ""))
                            if piece:
                                span_deltas.append(piece)
                                message_items[key] += piece
                                delta_message_keys.append(key)
                        elif event_type == "item_completed" and event.get("value") is not None:
                            completed = str(event["value"])
                            if completed:
                                message_items[key] = completed
                                completed_message_keys.add(key)
                    joined = "".join(span_deltas)
                    delta_content = joined
                    if not released_text:
                        # Engines without released_text: top-level content is used
                        # only when it extends the span join on an uncompleted item
                        # (a stop matched mid-token ships its pre-match tail solely
                        # in content).
                        content_field = delta.get("content") or ""
                        if span_deltas and content_field.startswith(joined):
                            extra_tail = content_field[len(joined) :]
                            if (
                                extra_tail
                                and delta_message_keys
                                and delta_message_keys[-1] not in completed_message_keys
                            ):
                                message_items[delta_message_keys[-1]] += extra_tail
                                delta_content = content_field
                    # Reasoning-item spans are the reply's think block, aggregated as
                    # Client._aggregate_structured_items does.
                    for event in state_events:
                        if event.get("item_type") != "reasoning":
                            continue
                        identifier = str(event.get("identifier") or "reasoning")
                        if event.get("event_type") == "content_delta":
                            state["reasoning"][identifier] = state["reasoning"].get(
                                identifier, ""
                            ) + str(event.get("delta", ""))
                        elif (
                            event.get("event_type") == "item_completed"
                            and "value" in event
                        ):
                            state["reasoning"][identifier] = str(event["value"])
                    if not state.get("saw_state_events"):
                        state["saw_state_events"] = True
                        # Anything accumulated before the first state event is
                        # structural marker text (a bare think-open token ships
                        # event-less ahead of its item_started).
                        state["content"] = ""
                    state["content"] = "".join(
                        message_items[key] for key in message_order
                    )
                else:
                    # Event-classified streams route all content through spans;
                    # a stray event-less delta there is structural or coalesced
                    # duplicate text. Pure content-only streams keep this path.
                    delta_content = (
                        ""
                        if state.get("saw_state_events")
                        else (delta.get("content") or "")
                    )
                    if delta_content:
                        state["content"] += delta_content

                tokens = delta.get("tokens", [])
                state["completion_tokens"] += len(tokens)
                state["tokens"].extend(tokens)

                if top_logprobs_data := delta.get("top_logprobs"):
                    top_logprobs_list: list[ChatCompletionLogProbs] = []
                    for item in top_logprobs_data:
                        token_val = (
                            (item.get("token") or "") if isinstance(item, dict) else ""
                        )
                        try:
                            raw_logprob = item.get("logprob", item.get("probability"))
                            if not isinstance(raw_logprob, (int | float)):
                                continue
                            logprob_val = round(float(raw_logprob), 6)
                        except (TypeError, ValueError):
                            logger.debug(
                                "Skipping top_logprobs entry without numeric logprob for request %d: %s",
                                request_id,
                                item,
                            )
                            continue

                        top_logprobs_list.append(
                            ChatCompletionLogProbs(
                                token=token_val,
                                logprob=logprob_val,
                                bytes=list(token_val.encode("utf-8")),
                            )
                        )

                    chosen_token_str = delta_content
                    if released_text and delta_content:
                        # The entry describes the sampled token, whose text is
                        # top-level content; a span can hold part of it back
                        # or carry text of an earlier token.
                        chosen_token_str = delta.get("content") or ""
                    chosen_token_logprob = -999.0
                    for item in top_logprobs_data:
                        if (
                            isinstance(item, dict)
                            and item.get("token") == chosen_token_str
                            and (
                                raw_logprob := item.get(
                                    "logprob", item.get("probability")
                                )
                            )
                            is not None
                            and isinstance(raw_logprob, (int, float))
                        ):
                            chosen_token_logprob = float(raw_logprob)
                            break

                    logprob_entry = ChatCompletionLogProbs(
                        token=chosen_token_str,
                        logprob=chosen_token_logprob,
                        bytes=list(chosen_token_str.encode("utf-8")),
                        top_logprobs=top_logprobs_list,
                    )
                    state["logprobs_entries"].append(logprob_entry)

                finish_reason = delta.get("finish_reason") or "unknown"
                if finish_reason.lower() == "error":
                    state["error_message"] = (
                        delta.get("error_message")
                        or delta_content
                        or delta.get("message")
                        or "Inference request failed."
                    )

                if delta.get("is_final_delta", False) and not state["completed"]:
                    state["finish_reason"] = finish_reason
                    state["completed"] = True
                    cumulative_val = delta.get("cumulative_logprob")
                    if cumulative_val is not None:
                        try:
                            state["cumulative_logprob"] = float(cumulative_val)
                        except (TypeError, ValueError):
                            logger.debug(
                                "Failed to parse cumulative_logprob for request %d prompt %d candidate %d: %s",
                                request_id,
                                prompt_index,
                                candidate_index,
                                cumulative_val,
                            )
                    generation_len_val = delta.get("generation_len")
                    if generation_len_val is not None:
                        try:
                            state["generation_len"] = int(generation_len_val)
                        except (TypeError, ValueError):
                            logger.debug(
                                "Failed to parse generation_len for request %d prompt %d candidate %d: %s",
                                request_id,
                                prompt_index,
                                candidate_index,
                                generation_len_val,
                            )
                    reasoning_tokens_val = delta.get("reasoning_tokens")
                    if reasoning_tokens_val is not None:
                        try:
                            state["reasoning_tokens"] = int(reasoning_tokens_val)
                        except (TypeError, ValueError):
                            logger.debug(
                                "Failed to parse reasoning_tokens for request %d prompt %d candidate %d: %s",
                                request_id,
                                prompt_index,
                                candidate_index,
                                reasoning_tokens_val,
                            )
                    if state["generation_len"] > 0:
                        state["completion_tokens"] = max(
                            state["generation_len"] - state["reasoning_tokens"],
                            0,
                        )
                    remaining_sequences -= 1
                    logger.debug(
                        "Sequence %s for request %d (prompt %d, candidate %d) completed with reason %s",
                        sequence_id,
                        request_id,
                        prompt_index,
                        candidate_index,
                        finish_reason,
                    )
            finally:
                queue.task_done()
                release_delta_resources(delta)

    total_prompt_tokens = sum(prompt_token_totals)

    total_completion_tokens = sum(
        candidate_state["completion_tokens"]
        for prompt_state in prompt_states
        for candidate_state in prompt_state
    )
    total_reasoning_tokens = sum(
        candidate_state["reasoning_tokens"]
        for prompt_state in prompt_states
        for candidate_state in prompt_state
    )

    first_error = next(
        (
            candidate_state["error_message"]
            for prompt_state in prompt_states
            for candidate_state in prompt_state
            if candidate_state["error_message"] is not None
        ),
        None,
    )
    if first_error is not None:
        raise InferenceError(first_error)

    selections: list[list[tuple[float, int, dict[str, Any]]]] = []
    for prompt_idx, candidate_states in enumerate(prompt_states):
        if not candidate_states:
            selections.append([])
            continue
        fanout = (
            prompt_fanout_counts[prompt_idx]
            if prompt_idx < len(prompt_fanout_counts)
            else len(candidate_states)
        )
        final_target = (
            prompt_final_counts[prompt_idx]
            if prompt_idx < len(prompt_final_counts)
            else len(candidate_states)
        )
        if final_target <= 0:
            final_target = 1
        final_target = min(final_target, len(candidate_states))

        scored_candidates: list[tuple[float, int, dict[str, Any]]] = []
        for idx, candidate_state in enumerate(candidate_states):
            cumulative = candidate_state.get("cumulative_logprob")
            generation_len = candidate_state.get("generation_len", 0)
            if cumulative is not None and generation_len and generation_len > 0:
                score = float(cumulative) / float(generation_len)
            else:
                score = float("-inf")
            candidate_state["average_logprob"] = score
            scored_candidates.append((score, idx, candidate_state))

        if final_target < fanout:
            scored_candidates.sort(key=lambda entry: (-entry[0], entry[1]))
            selections.append(scored_candidates[:final_target])
        else:
            selections.append(scored_candidates)

    choices: list[ChatCompletionChoice] = []
    single_prompt = len(prompt_states) == 1
    running_index = 0
    for prompt_idx, selected_entries in enumerate(selections):
        for rank_within_prompt, (_, _, candidate_state) in enumerate(selected_entries):
            logprobs_object = None
            if candidate_state["logprobs_entries"]:
                logprobs_object = ChatCompletionLogProbs.LogProbsContent(
                    content=candidate_state["logprobs_entries"]
                )

            choice_content = (
                candidate_state["error_message"]
                if candidate_state["error_message"] is not None
                else candidate_state["content"]
            )

            choice_index = rank_within_prompt if single_prompt else running_index
            running_index += 1

            reasoning = [
                value
                for _, value in sorted(candidate_state["reasoning"].items())
                if value
            ]
            generation = None
            if generation_model is not None and candidate_state["tokens"]:
                generation = {
                    "model": generation_model,
                    "tokens": candidate_state["tokens"],
                    "thinking": thinking_flags[prompt_idx],
                }

            choices.append(
                ChatCompletionChoice(
                    index=choice_index,
                    message=ChatMessage(
                        role="assistant",
                        content=choice_content,
                        reasoning_content="\n".join(reasoning) if reasoning else None,
                        generation=generation,
                        tool_calls=[
                            ToolCall.model_validate(call)
                            for _, call in sorted(candidate_state["tool_calls"].items())
                            if call.get("completed")
                        ],
                    ),
                    finish_reason="tool_calls"
                    if any(
                        call.get("completed")
                        for call in candidate_state["tool_calls"].values()
                    )
                    else candidate_state["finish_reason"],
                    logprobs=logprobs_object,
                )
            )

    return {
        "choices": choices,
        "prompt_tokens": total_prompt_tokens,
        "completion_tokens": total_completion_tokens,
        "reasoning_tokens": total_reasoning_tokens,
        "cached_tokens": sum(cached_token_totals),
    }


def _collect_tool_calls(
    calls: dict[int, dict[str, Any]], events: list[dict[str, Any]], prefix: str
) -> list[int]:
    """Collect structured calls; completion values replace non-JSON partial argument syntax.

    Only completed calls are executable. A cut-off argument stream is never promoted into
    a tool request. The returned indices are newly completed calls, emitted once on SSE.
    """
    completed: list[int] = []
    for event in events:
        if event.get("item_type") != "tool_call":
            continue
        index = int(event.get("output_index") or 0)
        identifier = str(event.get("identifier") or "")
        call = calls.setdefault(
            index,
            {
                "id": f"{prefix}_{index}",
                "type": "function",
                "function": {"name": "", "arguments": ""},
            },
        )
        if identifier.startswith("tool_call:"):
            call["function"]["name"] = identifier.removeprefix("tool_call:")
        if event.get("event_type") == "content_delta" and identifier == "arguments":
            call["function"]["arguments"] += str(event.get("delta", ""))
        if event.get("event_type") != "item_completed" or "value" not in event:
            continue
        value = event["value"]
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                if identifier != "arguments":
                    continue
        if isinstance(value, dict) and identifier != "arguments":
            if value.get("name") is not None:
                call["function"]["name"] = str(value["name"])
            if "arguments" in value:
                arguments = value["arguments"]
                call["function"]["arguments"] = (
                    arguments
                    if isinstance(arguments, str)
                    else json.dumps(arguments, ensure_ascii=False)
                )
            if not call.get("completed"):
                call["completed"] = True
                completed.append(index)
        elif identifier == "arguments":
            call["function"]["arguments"] = (
                value
                if isinstance(value, str)
                else json.dumps(value, ensure_ascii=False)
            )
    return completed


class _StreamedMessageText:
    """What the stream shows of each delta of one candidate.

    The rule of ``gather_non_streaming_batch_response``, applied as the deltas
    arrive. ``content`` ahead of the first state event is collected, not shown,
    and is the text only if no event ever comes.
    """

    __slots__ = ("pending_content", "saw_state_events", "streamed_by_item")

    def __init__(self) -> None:
        self.pending_content = ""
        self.saw_state_events = False
        self.streamed_by_item: dict[tuple[int, str], str] = {}

    def of(self, delta: ResponseDeltaDict) -> str:
        text = ""
        state_events = delta.get("state_events") or []
        if state_events:
            self.saw_state_events = True
            pieces: list[str] = []
            for event in state_events:
                if event.get("item_type") != "message":
                    continue
                key = (
                    int(event.get("output_index") or 0),
                    str(event.get("identifier") or "message"),
                )
                event_type = event.get("event_type")
                if event_type == "content_delta":
                    piece = str(event.get("delta", ""))
                    if piece:
                        self.streamed_by_item[key] = (
                            self.streamed_by_item.get(key, "") + piece
                        )
                        pieces.append(piece)
                elif event_type == "item_completed" and event.get("value") is not None:
                    completed = str(event["value"])
                    emitted = self.streamed_by_item.get(key, "")
                    if completed.startswith(emitted) and len(completed) > len(emitted):
                        tail = completed[len(emitted) :]
                        self.streamed_by_item[key] = completed
                        pieces.append(tail)
                    elif not emitted and completed:
                        self.streamed_by_item[key] = completed
                        pieces.append(completed)
            text = "".join(pieces)
        elif not self.saw_state_events:
            self.pending_content += delta.get("content") or ""
            if delta.get("is_final_delta", False):
                text = self.pending_content
        return text


async def stream_response_generator(
    request_id: int,
    queue: asyncio.Queue[ResponseDeltaDict],
    ipc_state: IPCStateDep,
    model_name: str,
    expected_sequences: int,
    generation_model: str,
    thinking_flags: list[bool],
    *,
    released_text: bool,
    include_usage: bool = False,
) -> AsyncIterable[dict[str, str]]:
    """
    Generates Server-Sent Events (SSE) from the response queue.

    This generator handles streaming responses from the C++ engine, converting
    them to OpenAI-compatible SSE format. It ensures proper cleanup of resources
    even in case of errors or client disconnections.

    Each candidate's final chunk carries the complete `generation` record of its
    reply (see `gather_non_streaming_batch_response`).
    """
    tokens_by_candidate: defaultdict[tuple[int, int], list[int]] = defaultdict(list)
    message_text_by_candidate: defaultdict[tuple[int, int], _StreamedMessageText] = (
        defaultdict(_StreamedMessageText)
    )
    tool_calls_by_candidate: defaultdict[tuple[int, int], dict[int, dict[str, Any]]] = (
        defaultdict(dict)
    )
    prompt_tokens: defaultdict[int, int] = defaultdict(int)
    cached_tokens: defaultdict[int, int] = defaultdict(int)
    generated_tokens: defaultdict[tuple[int, int], int] = defaultdict(int)
    reasoning_tokens: defaultdict[tuple[int, int], int] = defaultdict(int)
    completed_sequences: set[int] = set()
    completed_candidate_slots: set[tuple[int, int]] = set()
    remaining_sequences = expected_sequences
    chat_completion_id = generate_chat_completion_id()
    created_at = get_current_timestamp()
    error_reported = False
    logger.info("Starting SSE stream for request %d", request_id)

    while True:
        try:
            delta_dict = await ipc_state.next_delta(queue)
        except EngineDisconnectedError as exc:
            logger.error("Engine disconnected during streaming request %d", request_id)
            if not error_reported:
                error_chunk = ChatCompletionChunk(
                    id=chat_completion_id,
                    created=created_at,
                    model=model_name,
                    choices=[
                        ChatCompletionChunkChoice(
                            index=0,
                            delta=ChatMessage(role="assistant", content=str(exc)),
                            finish_reason="error",
                        )
                    ],
                )
                yield {"data": error_chunk.model_dump_json(exclude_none=True)}
            break
        except TimeoutError:
            logger.error(
                "Timeout waiting for delta for streaming request %d", request_id
            )
            break
        else:
            try:
                prompt_index = int(delta_dict.get("prompt_index", 0) or 0)
                candidate_index = int(delta_dict.get("candidate_index", 0) or 0)
                candidate_key = (prompt_index, candidate_index)

                normalise_delta_payload(delta_dict)
                prompt_tokens[prompt_index] = max(
                    prompt_tokens[prompt_index],
                    int(delta_dict.get("prompt_token_count") or 0),
                )
                cached_tokens[prompt_index] = max(
                    cached_tokens[prompt_index],
                    int(delta_dict.get("cached_token_count") or 0),
                )
                complete_calls = _collect_tool_calls(
                    tool_calls_by_candidate[candidate_key],
                    delta_dict.get("state_events") or [],
                    f"call_{request_id}_{prompt_index}_{candidate_index}",
                )

                chunk_choice = ChatCompletionChunkChoice(
                    index=candidate_index,
                    delta=ChatMessage(
                        # only send assistant role for the first chunk
                        role=None
                        if tokens_by_candidate[candidate_key]
                        else "assistant",
                        # Without released_text the stream stays what it
                        # was: content as it comes.
                        content=message_text_by_candidate[candidate_key].of(delta_dict)
                        if released_text
                        else delta_dict.get("content", None),
                    ),
                    finish_reason=None,
                    logprobs=None,
                )
                chunk = ChatCompletionChunk(
                    id=chat_completion_id,
                    created=created_at,
                    model=model_name,
                    choices=[chunk_choice],
                )

                token_list = delta_dict.get("tokens", [])
                tokens_by_candidate[candidate_key].extend(token_list)

                payload = chunk.model_dump(exclude_none=True)
                if complete_calls:
                    payload["choices"][0]["delta"]["tool_calls"] = [
                        {
                            "index": list(tool_calls_by_candidate[candidate_key]).index(
                                index
                            ),
                            **{
                                key: value
                                for key, value in tool_calls_by_candidate[
                                    candidate_key
                                ][index].items()
                                if key != "completed"
                            },
                        }
                        for index in complete_calls
                    ]
                yield {"data": json.dumps(payload, ensure_ascii=False)}

                if delta_dict.get("is_final_delta", False):
                    finish_reason = (
                        "tool_calls"
                        if any(
                            call.get("completed")
                            for call in tool_calls_by_candidate[candidate_key].values()
                        )
                        else delta_dict.get("finish_reason", "stop")
                    )
                    generated_tokens[candidate_key] = int(
                        delta_dict.get("generation_len")
                        or len(tokens_by_candidate[candidate_key])
                    )
                    reasoning_tokens[candidate_key] = int(
                        delta_dict.get("reasoning_tokens") or 0
                    )
                    sequence_id = delta_dict.get("sequence_id")

                    if (
                        sequence_id is not None
                        and sequence_id not in completed_sequences
                    ):
                        completed_sequences.add(sequence_id)
                        remaining_sequences -= 1
                    elif (
                        sequence_id is None
                        and candidate_key not in completed_candidate_slots
                    ):
                        completed_candidate_slots.add(candidate_key)
                        remaining_sequences -= 1

                    generation = None
                    if tokens_by_candidate[candidate_key]:
                        generation = {
                            "model": generation_model,
                            "tokens": tokens_by_candidate[candidate_key],
                            "thinking": thinking_flags[prompt_index],
                        }
                    final_chunk_choice = ChatCompletionChunkChoice(
                        index=candidate_index,
                        delta=ChatMessage(
                            role=None, content=None, generation=generation
                        ),
                        finish_reason=finish_reason,
                        logprobs=None,
                    )
                    final_chunk = ChatCompletionChunk(
                        id=chat_completion_id,
                        created=created_at,
                        model=model_name,
                        choices=[final_chunk_choice],
                    )
                    yield {"data": final_chunk.model_dump_json(exclude_none=True)}
                    error_reported = error_reported or finish_reason == "error"
                    if remaining_sequences <= 0:
                        break
            finally:
                queue.task_done()
                release_delta_resources(delta_dict)

    if include_usage:
        generated = sum(generated_tokens.values())
        reasoning = sum(reasoning_tokens.values())
        usage = ChatCompletionUsage(
            input_tokens=sum(prompt_tokens.values()),
            output_tokens=max(generated - reasoning, 0),
            reasoning_tokens=reasoning,
            cached_tokens=sum(cached_tokens.values()),
            total_tokens=sum(prompt_tokens.values()) + generated,
        )
        chunk = ChatCompletionChunk(
            id=chat_completion_id,
            created=created_at,
            model=model_name,
            choices=[],
            usage=usage,
        )
        yield {"data": chunk.model_dump_json(exclude_none=True)}
    yield {"data": "[DONE]"}
    logger.info("SSE stream for request %d completed", request_id)
