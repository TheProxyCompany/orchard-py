from __future__ import annotations

import json
import logging
import random
from typing import Any, TypeVar

from orchard.clients.replay import splice_replays, take_replays
from orchard.defaults import MAX_GENERATED_TOKENS
from orchard.engine import ClientDelta, ClientResponse, UsageStats
from orchard.formatter import ChatFormatter
from orchard.formatter.multimodal import (
    build_multimodal_layout,
    build_multimodal_messages,
)
from orchard.ipc.serialization import _build_request_payload
from orchard.server.models.reasoning import DEFAULT_BOOLEAN_REASONING_EFFORT

logger = logging.getLogger(__name__)
T = TypeVar("T")


class PromptPayloads:
    @staticmethod
    def _normalize_stop_sequences(raw: Any) -> list[str]:
        if not raw:
            return []
        if isinstance(raw, str):
            return [raw]
        result: list[str] = []
        for candidate in raw:
            if not candidate:
                continue
            if candidate not in result:
                result.append(str(candidate))
        return result

    @staticmethod
    def _serialize_optional_payload(value: Any) -> str:
        if not value:
            return ""
        payload = value
        if hasattr(value, "model_dump"):
            payload = value.model_dump()
        elif hasattr(value, "to_dict"):
            payload = value.to_dict()
        return json.dumps(payload)

    @staticmethod
    def _serialize_tools(tools: Any) -> str:
        if not tools:
            return ""
        serializable: list[dict[str, Any]] = []
        for tool in tools:
            if hasattr(tool, "model_dump"):
                serializable.append(tool.model_dump())
            elif hasattr(tool, "to_dict"):
                serializable.append(tool.to_dict())
            elif isinstance(tool, dict):
                serializable.append(tool)
            else:
                raise TypeError(
                    "Tools entries must be dict-like or expose a to_dict() method."
                )
        serializable.sort(key=PromptPayloads._tool_schema_name)
        return json.dumps(serializable)

    @staticmethod
    def _tool_schema_name(tool: Any) -> str:
        if isinstance(tool, dict):
            function = tool.get("function")
            if isinstance(function, dict):
                return str(function.get("name") or "")
            return str(tool.get("name") or "")
        return ""

    @staticmethod
    def _normalize_tool_choice_payload(value: Any) -> str | dict[str, Any]:
        if value is None:
            return "auto"
        if hasattr(value, "model_dump"):
            return value.model_dump(exclude_none=True)
        if hasattr(value, "to_dict"):
            return value.to_dict()
        if isinstance(value, dict | str):
            return value
        return str(value)

    @staticmethod
    def _extract_usage(deltas: list[ClientDelta]) -> UsageStats:
        usage = UsageStats()
        for delta in deltas:
            if delta.prompt_token_count is not None:
                usage.prompt_tokens = max(usage.prompt_tokens, delta.prompt_token_count)
            if delta.reasoning_tokens is not None:
                usage.reasoning_tokens = max(
                    usage.reasoning_tokens, delta.reasoning_tokens
                )
            if delta.generation_len is not None:
                # Completion is the whole generated sequence. Reasoning is a
                # subset of that sequence, including when no visible text exists.
                usage.completion_tokens = max(
                    usage.completion_tokens, delta.generation_len
                )
        usage.total_tokens = usage.prompt_tokens + usage.completion_tokens
        return usage

    @staticmethod
    def _aggregate_message_text(deltas: list[ClientDelta]) -> str:
        saw_state_events = any(delta.state_events for delta in deltas)
        if not saw_state_events:
            return "".join(filter(None, (delta.content or "" for delta in deltas)))

        items_text: dict[tuple[int, str], str] = {}
        for delta in deltas:
            for event in delta.state_events:
                if event.get("item_type") != "message":
                    continue
                key = (
                    int(event.get("output_index") or 0),
                    str(event.get("identifier") or "message"),
                )
                items_text.setdefault(key, "")
                event_type = event.get("event_type")
                if event_type == "content_delta":
                    items_text[key] += str(event.get("delta", ""))
                elif event_type == "item_completed" and event.get("value") is not None:
                    completed = str(event["value"])
                    if completed.startswith(items_text[key]):
                        items_text[key] = completed
        return "".join(items_text.values())

    @staticmethod
    def _aggregate_structured_items(
        deltas: list[ClientDelta],
    ) -> tuple[list[str], list[dict]]:
        reasoning_by_identifier: dict[str, str] = {}
        tool_calls_by_index: dict[int, dict] = {}

        for delta in deltas:
            for event in delta.state_events:
                event_type = event.get("event_type")
                item_type = event.get("item_type")
                identifier = str(event.get("identifier") or item_type or "")

                if item_type == "reasoning":
                    current = reasoning_by_identifier.get(identifier, "")
                    if event_type == "content_delta":
                        reasoning_by_identifier[identifier] = current + str(
                            event.get("delta", "")
                        )
                    elif event_type == "item_completed" and "value" in event:
                        reasoning_by_identifier[identifier] = str(event["value"])
                    continue

                if item_type != "tool_call":
                    continue

                output_index = int(event.get("output_index") or 0)
                tool_call = tool_calls_by_index.setdefault(
                    output_index,
                    {"name": identifier.removeprefix("tool_call:"), "arguments": ""},
                )
                if identifier.startswith("tool_call:"):
                    tool_call["name"] = identifier.removeprefix("tool_call:")

                if identifier == "arguments" and event_type == "content_delta":
                    tool_call["arguments"] = str(tool_call.get("arguments", "")) + str(
                        event.get("delta", "")
                    )
                elif event_type == "item_completed" and "value" in event:
                    value = event["value"]
                    if isinstance(value, str):
                        try:
                            parsed_value = json.loads(value)
                            if isinstance(parsed_value, dict):
                                value = parsed_value
                        except json.JSONDecodeError:
                            pass
                    if isinstance(value, dict):
                        name = value.get("name")
                        arguments = value.get("arguments")
                        if name is not None:
                            tool_call["name"] = str(name)
                        if arguments is not None:
                            tool_call["arguments"] = arguments
                    elif identifier == "arguments":
                        tool_call["arguments"] = value

        reasoning = [
            value for _, value in sorted(reasoning_by_identifier.items()) if value
        ]
        tool_calls = [
            value
            for _, value in sorted(tool_calls_by_index.items())
            if value.get("name")
        ]
        return reasoning, tool_calls

    def _aggregate_response(self, deltas: list[ClientDelta]) -> ClientResponse:
        self._raise_on_error_delta(deltas, "Inference request failed.")

        aggregated_text = self._aggregate_message_text(deltas)
        finish_reason = next(
            (delta.finish_reason for delta in reversed(deltas) if delta.finish_reason),
            None,
        )
        usage = self._extract_usage(deltas)
        reasoning, tool_calls = self._aggregate_structured_items(deltas)
        return ClientResponse(
            text=aggregated_text,
            finish_reason=finish_reason,
            usage=usage,
            reasoning=reasoning,
            tool_calls=tool_calls,
            deltas=deltas,
        )

    def _aggregate_batch_response(
        self, deltas: list[ClientDelta], batch_size: int
    ) -> list[ClientResponse]:
        """Aggregate deltas into a list of ClientResponses, one per prompt in batch."""
        # Group deltas by prompt_index
        deltas_by_prompt: dict[int, list[ClientDelta]] = {
            i: [] for i in range(batch_size)
        }
        for delta in deltas:
            idx = delta.prompt_index if delta.prompt_index is not None else 0
            if idx < batch_size:
                deltas_by_prompt[idx].append(delta)

        # Create a ClientResponse for each prompt
        return [
            self._aggregate_response(deltas_by_prompt[i]) for i in range(batch_size)
        ]

    def _prepare_prompt_payload(
        self,
        *,
        model_id: str,
        model_path: str,
        formatter: ChatFormatter,
        messages: list[dict[str, Any]],
        replay_model: str | None = None,
        **kwargs: Any,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        # `replay_model` is the model being asked when its engine takes token segments:
        # replies that model generated earlier in the conversation are then sent as
        # their token ids.
        messages, replays = take_replays(messages, replay_model)
        requested_reasoning_effort = kwargs.get("reasoning_effort")
        max_generated_tokens = int(
            kwargs.get("max_generated_tokens", MAX_GENERATED_TOKENS)
        )
        reasoning_flag = self._reasoning_flag(formatter, kwargs)
        reasoning_effort = (
            requested_reasoning_effort or DEFAULT_BOOLEAN_REASONING_EFFORT
            if reasoning_flag
            else None
        )
        thinking_tokens = (
            formatter.get_thinking_tokens()
            if formatter.supports_native_thinking()
            else {"start": "", "end": ""}
        )
        try:
            (
                messages_for_template,
                image_buffers,
                audio_buffers,
                capabilities,
                content_order,
            ) = build_multimodal_messages(
                formatter=formatter,
                items=messages,
                instructions=kwargs.get("instructions"),
            )
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid chat message payload: {exc}") from exc

        if not messages_for_template:
            raise ValueError("Chat request must include at least one content segment.")

        core_tools_payload = kwargs.get("core_tools")
        if core_tools_payload is None:
            core_tools_payload = kwargs.get("tools")
        active_tools_payload = kwargs.get("active_tools")
        if not active_tools_payload:
            active_tools_payload = core_tools_payload
        if core_tools_payload:
            core_tools_payload = sorted(core_tools_payload, key=self._tool_schema_name)
        if active_tools_payload:
            active_tools_payload = sorted(
                active_tools_payload, key=self._tool_schema_name
            )
        prompt_text = formatter.apply_template(
            messages_for_template,
            reasoning=reasoning_flag,
            reasoning_effort=reasoning_effort,
            task=kwargs.get("task_name"),
            tools=core_tools_payload,
        )
        try:
            layout_segments = build_multimodal_layout(
                prompt_text,
                image_buffers,
                audio_buffers,
                capabilities,
                content_order,
                formatter.image_placeholder,
                formatter.should_clip_image_placeholder,
                audio_placeholder=formatter.get_audio_placeholder(),
                coord_placeholder=formatter.get_coord_placeholder(),
            )
        except ValueError as exc:
            raise ValueError(f"Invalid multimodal layout: {exc}") from exc

        prompt_text, layout_segments, token_segments = splice_replays(
            formatter.strip_template_placeholders(prompt_text),
            layout_segments,
            replays,
        )

        prompt_bytes = prompt_text.encode("utf-8")
        deterministic = bool(kwargs.get("deterministic", False))
        generation_defaults = formatter.get_generation_defaults(
            "recommended" if deterministic else "default"
        )
        temperature = float(
            self._generation_value(kwargs, generation_defaults, "temperature", 1.0)
        )
        top_p = float(self._generation_value(kwargs, generation_defaults, "top_p", 1.0))
        top_k = int(self._generation_value(kwargs, generation_defaults, "top_k", -1))
        min_p = float(self._generation_value(kwargs, generation_defaults, "min_p", 0.0))
        rng_seed = int(
            kwargs.get(
                "rng_seed", 11 if deterministic else random.randint(0, 2**32 - 1)
            )
        )
        top_logprobs = int(kwargs.get("top_logprobs", 0))
        frequency_penalty = float(
            self._generation_value(
                kwargs, generation_defaults, "frequency_penalty", 0.0
            )
        )
        presence_penalty = float(
            self._generation_value(kwargs, generation_defaults, "presence_penalty", 0.0)
        )
        repetition_context_size = int(
            self._generation_value(
                kwargs, generation_defaults, "repetition_context_size", 60
            )
        )
        repetition_penalty = float(
            self._generation_value(
                kwargs, generation_defaults, "repetition_penalty", 1.0
            )
        )
        logit_bias = {
            int(k): float(v) for k, v in (kwargs.get("logit_bias") or {}).items()
        }
        stop_sequences = self._normalize_stop_sequences(kwargs.get("stop"))
        if not stop_sequences and formatter.control_tokens.end_of_sequence:
            stop_sequences = [formatter.control_tokens.end_of_sequence]
        tool_schemas_json = self._serialize_tools(core_tools_payload)
        active_tool_schemas_json = self._serialize_tools(active_tools_payload)
        response_format_json = self._serialize_optional_payload(
            kwargs.get("response_format")
        )
        num_candidates = max(1, int(kwargs.get("n", 1)))
        best_of = int(kwargs.get("best_of", num_candidates))
        if best_of <= 0:
            best_of = num_candidates
        final_candidates = int(kwargs.get("final_candidates", best_of))
        if final_candidates <= 0:
            final_candidates = best_of
        min_tool_calls = int(kwargs.get("min_tool_calls") or 1)
        max_tool_calls = int(kwargs.get("max_tool_calls") or 0)
        normalized_tool_choice = self._normalize_tool_choice_payload(
            kwargs.get("tool_choice")
        )
        capabilities_payload = [
            {"name": cap.name, "payload": cap.payload, "position": 0}
            for cap in capabilities
        ]
        prompt_payload = {
            "prompt_bytes": prompt_bytes,
            "image_buffers": image_buffers,
            "audio_buffers": audio_buffers,
            "capabilities": capabilities_payload,
            "layout": layout_segments,
            "token_segments": token_segments,
            "sampling_params": {
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "min_p": min_p,
                "rng_seed": rng_seed,
                "deterministic": deterministic,
            },
            "logits_params": {
                "top_logprobs": top_logprobs,
                "frequency_penalty": frequency_penalty,
                "presence_penalty": presence_penalty,
                "repetition_context_size": repetition_context_size,
                "repetition_penalty": repetition_penalty,
                "logit_bias": logit_bias,
            },
            "max_generated_tokens": max_generated_tokens,
            "stop_sequences": stop_sequences,
            "tool_schemas_json": tool_schemas_json,
            "active_tool_schemas_json": active_tool_schemas_json,
            "response_format_json": response_format_json,
            "num_candidates": num_candidates,
            "best_of": best_of,
            "final_candidates": final_candidates,
            "task_name": kwargs.get("task_name"),
            "reasoning_effort": reasoning_effort,
            "min_tool_calls": min_tool_calls,
            "max_tool_calls": max_tool_calls,
            "tool_calling_tokens": formatter.get_tool_calling_tokens(),
            "output_frame_tokens": formatter.get_output_frame_tokens(),
            "thinking_tokens": thinking_tokens,
            "tool_choice": normalized_tool_choice,
            "prefix_cache": bool(kwargs.get("prefix_cache", True)),
        }
        capture_payload = {
            "model_id": model_id,
            "model_path": model_path,
            "rendered_prompt_text": prompt_text,
            "sampling_params": {
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "min_p": min_p,
                "rng_seed": rng_seed,
                "deterministic": deterministic,
                "top_logprobs": top_logprobs,
                "frequency_penalty": frequency_penalty,
                "presence_penalty": presence_penalty,
                "repetition_context_size": repetition_context_size,
                "repetition_penalty": repetition_penalty,
                "logit_bias": logit_bias,
                "n": num_candidates,
                "best_of": best_of,
                "final_candidates": final_candidates,
            },
            "max_generated_tokens": max_generated_tokens,
            "stop_sequences": stop_sequences,
            "tool_schemas_json": tool_schemas_json,
            "response_format_json": response_format_json,
            "task_name": kwargs.get("task_name"),
            "reasoning_effort": reasoning_effort,
            "min_tool_calls": min_tool_calls,
            "max_tool_calls": max_tool_calls,
            "tool_calling_tokens": formatter.get_tool_calling_tokens(),
            "output_frame_tokens": formatter.get_output_frame_tokens(),
            "thinking_tokens": thinking_tokens,
            "tool_choice": normalized_tool_choice,
        }
        return prompt_payload, capture_payload

    @staticmethod
    def _reasoning_flag(formatter: ChatFormatter, kwargs: dict[str, Any]) -> bool:
        """The thinking flag a chat request with these parameters is rendered with."""
        requested_reasoning = kwargs.get("reasoning")
        requested_reasoning_effort = kwargs.get("reasoning_effort")
        native_reasoning = formatter.supports_native_thinking()
        default_reasoning = (
            native_reasoning
            and requested_reasoning is None
            and requested_reasoning_effort is None
        )
        return bool(
            (requested_reasoning is not False)
            and (requested_reasoning or requested_reasoning_effort or default_reasoning)
            and native_reasoning
        )

    @staticmethod
    def _generation_value(
        kwargs: dict[str, Any],
        defaults: dict[str, Any],
        key: str,
        fallback: Any,
    ) -> Any:
        value = kwargs.get(key)
        if value is not None:
            return value
        default_value = defaults.get(key)
        return fallback if default_value is None else default_value

    async def _asubmit_request(
        self, request_id: int, model_id: str, messages: list[dict], **kwargs: Any
    ):
        """Prepares and submits a single-conversation request."""
        await self._asubmit_request_batch(request_id, model_id, [messages], **kwargs)

    async def _asubmit_request_batch(
        self,
        request_id: int,
        model_id: str,
        conversations: list[list[dict]],
        **kwargs: Any,
    ):
        """Prepares and submits a batched request over the pynng IPC channel."""
        info = await self._model_info(model_id)
        engine_model_id = info.model_id

        # Build a prompt payload for each conversation
        prompt_payloads = []
        batch_size = len(conversations)
        for prompt_index, messages in enumerate(conversations):
            prompt_kwargs = self._kwargs_for_prompt(kwargs, prompt_index, batch_size)
            prompt_payload, _ = self._prepare_prompt_payload(
                model_id=engine_model_id,
                model_path=info.model_path,
                formatter=info.formatter,
                messages=messages,
                replay_model=engine_model_id if info.takes_token_segments() else None,
                **prompt_kwargs,
            )
            prompt_payloads.append(prompt_payload)

        response_channel_id = self._ipc_state.response_channel_id or request_id
        logger.debug(
            f"Submitting batched request {request_id} for model {engine_model_id} "
            f"with {len(prompt_payloads)} prompts, response channel: {response_channel_id}"
        )
        request_bytes = _build_request_payload(
            request_id=request_id,
            model_id=engine_model_id,
            model_path=info.model_path,
            request_type="generation",
            response_channel_id=response_channel_id,
            lossless_responses=self._ipc_state.lossless_responses,
            prompts=prompt_payloads,
        )
        await self._ipc_state.send_request(request_bytes)
