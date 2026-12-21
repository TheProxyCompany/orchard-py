import json
import logging
import random
from collections.abc import AsyncGenerator
from typing import Any

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import JSONResponse
from sse_starlette.sse import EventSourceResponse

from orchard.app.ipc_dispatch import EngineDisconnectedError
from orchard.ipc.serialization import _build_request_payload
from orchard.ipc.utils import (
    normalise_delta_payload,
    release_delta_resources,
)
from orchard.server.dependencies import IPCStateDep, ModelRegistryDep
from orchard.server.exceptions import InferenceError
from orchard.server.models.chat.logprobs import ChatCompletionLogProbs
from orchard.server.models.chat.output import ChatCompletionChoice
from orchard.server.models.completions import (
    CompletionChoice,
    CompletionRequest,
    CompletionResponse,
    CompletionUsage,
    generate_completion_id,
    get_current_timestamp,
)
from orchard.server.routes._common import (
    StreamSession,
    _ModelNotReadyError,
    resolve_model,
    run_non_streaming_request,
    stream_request,
)
from orchard.server.routes.chat import (
    _StreamedMessageText,
    gather_non_streaming_batch_response,
)

logger = logging.getLogger(__name__)

completions_router = APIRouter()


@completions_router.post(
    "/completions",
    response_model=CompletionResponse,
    summary="Create a text completion",
    tags=["Completions"],
)
async def handle_completion_request(
    request: CompletionRequest,
    http_request: Request,
    ipc_state: IPCStateDep,
    model_registry: ModelRegistryDep,
) -> CompletionResponse | JSONResponse | EventSourceResponse:
    """Handles requests to the `/v1/completions` endpoint."""
    logger.info("Handling completion request for model: %s", request.model)

    if request.stream and request.best_of is not None and request.best_of != request.n:
        raise HTTPException(400, "Streaming cannot rank candidates before they finish.")

    prompts = _normalize_prompt_inputs(request.prompt)

    try:
        canonical_id, model_info = await resolve_model(model_registry, request.model)
    except _ModelNotReadyError as exc:
        return exc.response

    formatter = model_info.formatter
    model_path = model_info.model_path
    generation_defaults = formatter.get_generation_defaults(
        "recommended" if request.deterministic else "default"
    )
    request_fields = request.model_fields_set

    current_request_id = await ipc_state.get_next_request_id()
    response_channel_id = ipc_state.response_channel_id or current_request_id

    fanout_counts: list[int] = []
    final_candidate_counts: list[int] = []
    prompt_payloads: list[dict[str, Any]] = []

    for prompt_text in prompts:
        effective_prompt = prompt_text
        if request.apply_chat_template:
            try:
                effective_prompt = formatter.apply_template(
                    [{"role": "user", "content": prompt_text}]
                )
            except Exception as exc:  # pragma: no cover - template errors
                logger.exception("Failed to apply chat template")
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="Failed to render prompt template.",
                ) from exc

        prompt_bytes = effective_prompt.encode("utf-8")
        layout_segments = [
            {
                "type": "text",
                "length": len(prompt_bytes),
            }
        ]

        rng_seed = 11 if request.deterministic else random.randint(0, 2**32 - 1)
        temperature = request.temperature
        top_p = request.top_p
        top_k = request.top_k if request.top_k > 0 else -1
        min_p = request.min_p
        if "temperature" not in request_fields:
            temperature = float(generation_defaults.get("temperature", temperature))
        if "top_p" not in request_fields:
            top_p = float(generation_defaults.get("top_p", top_p))
        if "top_k" not in request_fields:
            top_k = int(generation_defaults.get("top_k", top_k))
        if "min_p" not in request_fields:
            min_p = float(generation_defaults.get("min_p", min_p))
        frequency_penalty = float(generation_defaults.get("frequency_penalty", 0.0))
        presence_penalty = float(generation_defaults.get("presence_penalty", 0.0))
        repetition_context_size = int(
            generation_defaults.get("repetition_context_size", 60)
        )
        repetition_penalty = float(generation_defaults.get("repetition_penalty", 1.0))
        num_candidates = request.best_of if request.best_of is not None else request.n
        num_candidates = max(1, num_candidates)
        final_candidates = min(max(1, request.n), num_candidates)

        prompt_payloads.append(
            {
                "prompt_bytes": prompt_bytes,
                "image_buffers": [],
                "layout": layout_segments,
                "sampling_params": {
                    "temperature": temperature,
                    "top_p": top_p,
                    "top_k": top_k,
                    "min_p": min_p,
                    "rng_seed": rng_seed,
                    "deterministic": request.deterministic,
                },
                "logits_params": {
                    "top_logprobs": request.logprobs or 0,
                    "frequency_penalty": frequency_penalty,
                    "logit_bias": {},
                    "presence_penalty": presence_penalty,
                    "repetition_context_size": repetition_context_size,
                    "repetition_penalty": repetition_penalty,
                },
                "max_generated_tokens": request.max_completion_tokens,
                "stop_sequences": [],
                "tool_schemas_json": "",
                "response_format_json": "",
                "num_candidates": num_candidates,
                "best_of": num_candidates,
                "final_candidates": final_candidates,
                "tool_calling_tokens": formatter.get_tool_calling_tokens(),
                "output_frame_tokens": formatter.get_output_frame_tokens(),
                "thinking_tokens": formatter.get_thinking_tokens(),
            }
        )
        fanout_counts.append(num_candidates)
        final_candidate_counts.append(final_candidates)

    if not prompt_payloads:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="At least one prompt is required.",
        )

    try:
        request_bytes = _build_request_payload(
            request_id=current_request_id,
            model_id=canonical_id,
            model_path=model_path,
            request_type="generation",
            response_channel_id=response_channel_id,
            lossless_responses=ipc_state.lossless_responses,
            prompts=prompt_payloads,
        )

        if request.stream:
            return EventSourceResponse(
                stream_request(
                    ipc_state,
                    current_request_id,
                    request_bytes,
                    lambda session: _stream_completions(
                        ipc_state,
                        session,
                        request,
                        len(prompts),
                        model_info.releases_held_text,
                    ),
                )
            )

        response_data = await run_non_streaming_request(
            http_request,
            ipc_state,
            current_request_id,
            request_bytes,
            lambda response_queue: gather_non_streaming_batch_response(
                current_request_id,
                response_queue,
                ipc_state,
                fanout_counts,
                final_candidate_counts,
                released_text=model_info.releases_held_text,
            ),
        )

        completion_choices = _convert_chat_choices(response_data["choices"])
        output_tokens = (
            response_data["completion_tokens"] + response_data["reasoning_tokens"]
        )
        usage = CompletionUsage(
            input_tokens=response_data["prompt_tokens"],
            output_tokens=output_tokens,
            total_tokens=response_data["prompt_tokens"] + output_tokens,
        )
        response = CompletionResponse(
            model=request.model,
            choices=completion_choices,
            usage=usage,
        )
        logger.info("Completion request %d completed successfully.", current_request_id)
        return response
    except HTTPException:
        raise
    except (InferenceError, EngineDisconnectedError) as exc:
        logger.error(
            "Inference error processing completion request %d: %s",
            current_request_id,
            exc,
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc
    except Exception as exc:  # pragma: no cover - defensive
        logger.exception(
            "Unexpected error while processing completion request %d",
            current_request_id,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred during completion.",
        ) from exc


def _normalize_prompt_inputs(prompt: str | list[str]) -> list[str]:
    if isinstance(prompt, str):
        return [prompt]
    if isinstance(prompt, list) and prompt:
        if not all(isinstance(entry, str) for entry in prompt):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="All prompt entries must be strings.",
            )
        return prompt
    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail="Invalid prompt format. Expecting string or non-empty list of strings.",
    )


def _convert_chat_choices(
    chat_choices: list[ChatCompletionChoice],
) -> list[CompletionChoice]:
    completion_choices: list[CompletionChoice] = []
    for choice in chat_choices:
        message_content = ""
        if choice.message and choice.message.content is not None:
            message_content = str(choice.message.content)
        completion_choices.append(
            CompletionChoice(
                index=choice.index,
                text=message_content,
                logprobs=_extract_logprob_values(choice.logprobs),
                finish_reason=choice.finish_reason,
            )
        )
    return completion_choices


def _extract_logprob_values(
    logprob_content: ChatCompletionLogProbs.LogProbsContent | None,
) -> list[float] | None:
    if not logprob_content or not logprob_content.content:
        return None
    values = []
    for entry in logprob_content.content:
        try:
            values.append(float(entry.logprob))
        except (TypeError, ValueError):
            continue
    return values or None


async def _stream_completions(
    ipc_state: IPCStateDep,
    session: StreamSession,
    request: CompletionRequest,
    prompt_count: int,
    released_text: bool,
) -> AsyncGenerator[dict[str, str], None]:
    pending = {
        (p, c): _StreamedMessageText()
        for p in range(prompt_count)
        for c in range(request.n)
    }
    header = {
        "id": generate_completion_id(),
        "created": get_current_timestamp(),
        "model": request.model,
        "object": "text_completion",
    }
    try:
        if session.submission_error:
            raise InferenceError(session.submission_error)
        while pending:
            delta = await ipc_state.next_delta(session.queue)
            try:
                normalise_delta_payload(delta)
                p = int(delta.get("prompt_index") or 0)
                c = int(delta.get("candidate_index") or 0)
                if (delta.get("finish_reason") or "").lower() == "error":
                    pending.pop((p, c), None)
                    session.cancel_on_exit = bool(pending)
                    raise InferenceError(
                        delta.get("error_message")
                        or delta.get("error")
                        or delta.get("content")
                        or delta.get("message")
                        or "Inference request failed."
                    )
                state = pending[p, c]
                text = state.of(delta) if released_text else delta.get("content") or ""
                reason = None
                if delta.get("is_final_delta"):
                    del pending[p, c]
                    session.cancel_on_exit = bool(pending)
                    reason = delta.get("finish_reason") or "stop"
                probabilities = delta.get("top_logprobs") or []
                values = [
                    float(item.get("logprob", item.get("probability")))
                    for item in probabilities
                    if item.get("token") == delta.get("content")
                ]
                choice = CompletionChoice(
                    index=p * request.n + c,
                    text=text,
                    finish_reason=reason,
                    logprobs=values or None,
                )
            finally:
                session.queue.task_done()
                release_delta_resources(delta)
            yield {"data": json.dumps({**header, "choices": [choice.model_dump()]})}
    except (EngineDisconnectedError, TimeoutError, InferenceError) as exc:
        yield {
            "data": json.dumps(
                {"error": {"message": str(exc) or "Completion timed out"}}
            )
        }
    yield {"data": "[DONE]"}
