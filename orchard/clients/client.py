from __future__ import annotations

import contextlib
import logging
from collections.abc import AsyncIterator, Iterable, Iterator
from typing import Any, Literal, TypeVar, overload

from orchard.clients.responses import (
    ResponseEvent,
    ResponsesRequest,
    aggregate_non_streaming_response,
    iter_response_events,
)
from orchard.engine import ClientDelta, ClientResponse
from orchard.server.models.responses import OutputTextDeltaEvent, ResponseObject

logger = logging.getLogger(__name__)
T = TypeVar("T")


from orchard.clients.payload import PromptPayloads
from orchard.clients.transport import AudioClient as AudioClient
from orchard.clients.transport import ClientTransport
from orchard.clients.transport import ImagesClient as ImagesClient
from orchard.clients.transport import ModalArtifact as ModalArtifact


class Client(ClientTransport, PromptPayloads):
    def _build_responses_request(
        self,
        *,
        request: ResponsesRequest | None,
        input: str | list[dict[str, Any]] | None,
        stream: bool,
        **kwargs: Any,
    ) -> ResponsesRequest:
        if request is not None:
            return request
        if input is None:
            raise ValueError("Responses request requires either 'input' or 'request'.")

        request_payload: dict[str, Any] = {"input": input, "stream": stream}
        request_payload.update(kwargs)
        filtered_payload = {
            key: value for key, value in request_payload.items() if value is not None
        }
        return ResponsesRequest(**filtered_payload)

    @staticmethod
    def _is_batched_messages(messages: list) -> bool:
        """Check if messages is a batch (list of conversations) or single conversation."""
        if not messages:
            return False
        # Batched: [[{role, content}, ...], [{role, content}, ...]]
        # Single: [{role, content}, ...]
        return isinstance(messages[0], list)

    @staticmethod
    def _normalize_messages(messages: list) -> list[list[dict]]:
        """Normalize messages to always be a list of conversations."""
        if Client._is_batched_messages(messages):
            return messages
        return [messages]

    @staticmethod
    def _kwargs_for_prompt(
        kwargs: dict[str, Any], prompt_index: int, batch_size: int
    ) -> dict[str, Any]:
        prompt_kwargs = dict(kwargs)
        response_format = kwargs.get("response_format")
        if isinstance(response_format, list):
            if len(response_format) == batch_size:
                prompt_kwargs["response_format"] = response_format[prompt_index]
            elif len(response_format) == 1:
                prompt_kwargs["response_format"] = response_format[0]
            else:
                raise ValueError(
                    f"Length of 'response_format' ({len(response_format)}) does not match batch size {batch_size}."
                )
        return prompt_kwargs

    async def arender_prompt(
        self,
        model_id: str,
        messages: list[dict[str, Any]],
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Render a single chat prompt exactly as Orchard will submit it."""
        info = await self._model_info(model_id)
        _, capture_payload = self._prepare_prompt_payload(
            model_id=model_id,
            model_path=info.model_path,
            formatter=info.formatter,
            messages=messages,
            replay_model=info.model_id if info.takes_token_segments() else None,
            **kwargs,
        )
        return capture_payload

    def render_prompt(
        self,
        model_id: str,
        messages: list[dict[str, Any]],
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Synchronous wrapper for `arender_prompt()`."""
        return self._sync_submit(self.arender_prompt(model_id, messages, **kwargs))

    async def arender_responses_prompt(
        self,
        model_id: str,
        *,
        input: str | list[dict[str, Any]] | None = None,
        request: ResponsesRequest | None = None,
        stream: bool = False,
        instructions: str | None = None,
        tools: list[Any] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        min_p: float | None = None,
        deterministic: bool | None = None,
        max_output_tokens: int | None = None,
        frequency_penalty: float | None = None,
        presence_penalty: float | None = None,
        top_logprobs: int | None = None,
        reasoning: Any | None = None,
        metadata: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Render a Responses API prompt exactly as Orchard will submit it."""
        request_kwargs: dict[str, Any] = {
            "instructions": instructions,
            "tools": tools,
            "tool_choice": tool_choice,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "min_p": min_p,
            "deterministic": deterministic,
            "max_output_tokens": max_output_tokens,
            "frequency_penalty": frequency_penalty,
            "presence_penalty": presence_penalty,
            "top_logprobs": top_logprobs,
            "reasoning": reasoning,
            "metadata": metadata,
        }
        request_kwargs.update(kwargs)
        response_request = self._build_responses_request(
            request=request,
            input=input,
            stream=stream,
            **request_kwargs,
        )
        return await self.arender_prompt(
            model_id,
            response_request.to_messages(),
            **response_request.to_submit_kwargs(),
        )

    def render_responses_prompt(
        self,
        model_id: str,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Synchronous wrapper for `arender_responses_prompt()`."""
        return self._sync_submit(self.arender_responses_prompt(model_id, **kwargs))

    async def aassistant_message(
        self,
        model_id: str,
        params: dict[str, Any],
        deltas: Iterable[ClientDelta],
    ) -> dict[str, Any]:
        """
        The assistant message to append to the conversation for a finished reply.

        Besides the visible text it keeps the reply's reasoning and tool calls, and a
        `generation` record with the exact token ids the model produced. Sent back on
        the next turn to the same model, the reply is replayed id for id, so the engine
        reuses its cached keys and values for all of it. Any other model reads the text.

        Args:
            model_id: The model the reply came from.
            params: The generation parameters the request was made with.
            deltas: The reply's deltas: the ones a stream yielded, or a complete
                   response's `deltas`.
        """
        deltas = list(deltas)
        info = await self._model_info(model_id)
        reasoning, tool_calls = self._aggregate_structured_items(deltas)
        tokens = [token for delta in deltas for token in delta.tokens]

        message: dict[str, Any] = {
            "role": "assistant",
            "content": self._aggregate_message_text(deltas),
        }
        if reasoning:
            message["reasoning_content"] = "\n".join(reasoning)
        if tool_calls:
            message["tool_calls"] = [
                {"type": "function", "function": tool_call} for tool_call in tool_calls
            ]
        if tokens:
            message["generation"] = {
                "model": info.model_id,
                "tokens": tokens,
                "thinking": self._reasoning_flag(info.formatter, params),
            }
        return message

    def assistant_message(
        self,
        model_id: str,
        params: dict[str, Any],
        deltas: Iterable[ClientDelta],
    ) -> dict[str, Any]:
        """Synchronous wrapper for `aassistant_message()`."""
        return self._sync_submit(self.aassistant_message(model_id, params, deltas))

    async def achat(
        self,
        model_id: str,
        messages: list[dict] | list[list[dict]],
        stream: bool = False,
        **kwargs: Any,
    ) -> ClientResponse | list[ClientResponse] | AsyncIterator[ClientDelta]:
        """
        Asynchronously performs a chat completion.

        Args:
            model_id: The model to use for generation.
            messages: Either a single conversation (list of message dicts) or
                     a batch of conversations (list of list of message dicts).
            stream: If True, returns an async iterator of deltas.
            **kwargs: Additional generation parameters.

        Returns:
            - Single conversation, non-streaming: ClientResponse
            - Batched conversations, non-streaming: list[ClientResponse]
            - Streaming (single or batched): AsyncIterator[ClientDelta]
              (use delta.prompt_index to demultiplex batched streams)
        """
        if self._ipc_state.engine_dead:
            raise RuntimeError("Engine process is dead; cannot submit new requests.")

        is_batched = self._is_batched_messages(messages)
        conversations = self._normalize_messages(messages)
        batch_size = len(conversations)

        request_id, response_queue = await self._open_request()
        stream_managed_cleanup = False

        try:
            await self._asubmit_request_batch(
                request_id, model_id, conversations, **kwargs
            )

            if stream:
                stream_managed_cleanup = True
                return self._stream_deltas(
                    request_id, response_queue, batch_size if is_batched else 1
                )
            else:
                deltas = [
                    delta
                    async for delta in self._async_process_stream(
                        response_queue,
                        batch_size if is_batched else 1,
                        on_cancel=lambda: self._cancel_request_for_cleanup(request_id),
                    )
                ]
                responses = self._aggregate_batch_response(deltas, batch_size)
                return responses if is_batched else responses[0]
        finally:
            if not stream_managed_cleanup:
                self._close_request(request_id)

    @overload
    async def aresponses(
        self,
        model_id: str,
        *,
        input: str | list[dict[str, Any]] | None = None,
        request: ResponsesRequest | None = None,
        stream: Literal[False] = False,
        instructions: str | None = None,
        tools: list[Any] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        min_p: float | None = None,
        max_output_tokens: int | None = None,
        frequency_penalty: float | None = None,
        presence_penalty: float | None = None,
        top_logprobs: int | None = None,
        reasoning: Any | None = None,
        metadata: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> ResponseObject: ...

    @overload
    async def aresponses(
        self,
        model_id: str,
        *,
        input: str | list[dict[str, Any]] | None = None,
        request: ResponsesRequest | None = None,
        stream: Literal[True],
        instructions: str | None = None,
        tools: list[Any] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        min_p: float | None = None,
        max_output_tokens: int | None = None,
        frequency_penalty: float | None = None,
        presence_penalty: float | None = None,
        top_logprobs: int | None = None,
        reasoning: Any | None = None,
        metadata: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ResponseEvent]: ...

    async def aresponses(
        self,
        model_id: str,
        *,
        input: str | list[dict[str, Any]] | None = None,
        request: ResponsesRequest | None = None,
        stream: bool = False,
        instructions: str | None = None,
        tools: list[Any] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        min_p: float | None = None,
        max_output_tokens: int | None = None,
        frequency_penalty: float | None = None,
        presence_penalty: float | None = None,
        top_logprobs: int | None = None,
        reasoning: Any | None = None,
        metadata: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> ResponseObject | AsyncIterator[ResponseEvent]:
        """Run a Responses API request over IPC.

        Args:
            model_id: Model ID to execute against.
            input: String or item-list input (common path).
            request: Optional pre-built `ResponsesRequest` for power users.
            stream: When True, returns a typed event stream.
            kwargs: Additional Responses fields (for example `text`, `max_tool_calls`).
        Returns:
            `ResponseObject` for non-streaming calls, or `AsyncIterator[ResponseEvent]`.
        Example:
            `resp = await client.aresponses("llama3", input="hi")`
            `events = await client.aresponses("llama3", input="hi", stream=True)`
        """
        if self._ipc_state.engine_dead:
            raise RuntimeError("Engine process is dead; cannot submit new requests.")

        request_kwargs: dict[str, Any] = {
            "instructions": instructions,
            "tools": tools,
            "tool_choice": tool_choice,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "min_p": min_p,
            "max_output_tokens": max_output_tokens,
            "frequency_penalty": frequency_penalty,
            "presence_penalty": presence_penalty,
            "top_logprobs": top_logprobs,
            "reasoning": reasoning,
            "metadata": metadata,
        }
        request_kwargs.update(kwargs)
        response_request = self._build_responses_request(
            request=request,
            input=input,
            stream=stream,
            **request_kwargs,
        )

        request_id, response_queue = await self._open_request()
        stream_managed_cleanup = False

        try:
            await self._asubmit_request(
                request_id,
                model_id,
                response_request.to_messages(),
                **response_request.to_submit_kwargs(),
            )

            async def _response_stream() -> AsyncIterator[ResponseEvent]:
                raw_stream = self._async_process_raw_stream(
                    response_queue,
                    on_cancel=lambda: self._cancel_request_for_cleanup(request_id),
                )
                event_stream = iter_response_events(
                    raw_stream,
                    model_id=model_id,
                    stream_tokens=response_request.stream_tokens,
                )
                try:
                    async for event in event_stream:
                        yield event
                finally:
                    with contextlib.suppress(Exception):
                        await event_stream.aclose()
                    await raw_stream.aclose()
                    self._close_request(request_id)

            if response_request.stream:
                stream_managed_cleanup = True
                return _response_stream()

            deltas = [
                delta
                async for delta in self._async_process_raw_stream(
                    response_queue,
                    on_cancel=lambda: self._cancel_request_for_cleanup(request_id),
                )
            ]
            return aggregate_non_streaming_response(deltas, model_id, response_request)
        finally:
            if not stream_managed_cleanup:
                self._close_request(request_id)

    def chat(
        self,
        model_id: str,
        messages: list[dict] | list[list[dict]],
        stream: bool = False,
        **kwargs: Any,
    ) -> ClientResponse | list[ClientResponse] | Iterator[ClientDelta]:
        """
        Synchronously performs a chat completion.

        Args:
            model_id: The model to use for generation.
            messages: Either a single conversation (list of message dicts) or
                     a batch of conversations (list of list of message dicts).
            stream: If True, returns an iterator of deltas.
            **kwargs: Additional generation parameters.

        Returns:
            - Single conversation, non-streaming: ClientResponse
            - Batched conversations, non-streaming: list[ClientResponse]
            - Streaming (single or batched): Iterator[ClientDelta]
              (use delta.prompt_index to demultiplex batched streams)
        """
        result = self._sync_submit(
            self.achat(model_id, messages, stream=stream, **kwargs)
        )

        if stream and isinstance(result, AsyncIterator):
            # If streaming, the result is an async generator. We need to wrap it
            # in a synchronous generator that pulls from it.
            return self._sync_iterator_bridge(result)
        else:
            assert not isinstance(result, AsyncIterator)
            # Could be ClientResponse or list[ClientResponse]
            return result

    def responses(
        self,
        model_id: str,
        **kwargs: Any,
    ) -> ResponseObject | Iterator[ResponseEvent]:
        """Synchronous wrapper for Responses API IPC calls.

        Args:
            model_id: Model ID to execute against.
            kwargs: Same keyword arguments accepted by `aresponses`.
        Returns:
            `ResponseObject` for non-streaming calls, or `Iterator[ResponseEvent]`.
        Example:
            `resp = client.responses("llama3", input="hi")`
            `for event in client.responses("llama3", input="hi", stream=True): ...`
        """
        result = self._sync_submit(self.aresponses(model_id, **kwargs))

        if isinstance(result, AsyncIterator):
            return self._sync_iterator_bridge(result)

        assert not isinstance(result, AsyncIterator)
        return result

    async def aresponses_text(
        self,
        model_id: str,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        """Stream only text delta chunks from `response.output_text.delta` events."""
        stream = await self.aresponses(model_id, stream=True, **kwargs)
        async for event in stream:
            if isinstance(event, OutputTextDeltaEvent):
                yield event.delta

    def responses_text(
        self,
        model_id: str,
        **kwargs: Any,
    ) -> Iterator[str]:
        """Stream only text delta chunks from synchronous Responses calls."""
        stream = self.responses(model_id, stream=True, **kwargs)
        for event in stream:
            if isinstance(event, OutputTextDeltaEvent):
                yield event.delta
