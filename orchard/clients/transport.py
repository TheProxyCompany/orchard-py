from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import os
import sys
import threading
import time
from array import array
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Awaitable,
    Callable,
    Iterable,
    Iterator,
)
from dataclasses import dataclass
from typing import Any, TypeVar

from orchard.app.ipc_dispatch import IPCState, QueueRegistration
from orchard.app.model_registry import ModelInfo, ModelRegistry
from orchard.clients.diarization import DiarizationSession
from orchard.clients.duplex import DuplexSession
from orchard.defaults import DELTA_HARD_TIMEOUT_S, DELTA_TIMEOUT_S
from orchard.engine import ClientDelta
from orchard.ipc.serialization import _build_request_payload
from orchard.ipc.utils import (
    ResponseDeltaDict,
    normalise_delta_payload,
    release_delta_resources,
)
from orchard.server.exceptions import InferenceError

logger = logging.getLogger(__name__)
T = TypeVar("T")


@dataclass(frozen=True)
class ModalArtifact:
    type: str
    event: str
    mime_type: str
    decoder_id: str
    data: bytes
    metadata: dict[str, Any] | None
    deltas: list[ClientDelta]


class AudioClient:
    def __init__(self, client: ClientTransport):
        self._client = client

    async def duplex(
        self,
        model_id: str = "kyutai/moshika-rag-candle-bf16",
        *,
        binary: str | os.PathLike[str] | None = None,
        options: dict[str, Any] | None = None,
        ready_timeout: float = 300.0,
    ) -> DuplexSession:
        """Open independent native microphone/speech streams alongside PIE requests."""
        return await DuplexSession.open(
            model_id, binary=binary, options=options, ready_timeout=ready_timeout
        )

    async def diarization(
        self,
        model_id: str = "nvidia/Nemotron-3-Diarization",
        *,
        binary: str | os.PathLike[str] | None = None,
        options: dict[str, Any] | None = None,
        ready_timeout: float = 300.0,
    ) -> DiarizationSession:
        """Track anonymous speakers independently of speech generation and ASR."""
        return await DiarizationSession.open(
            model_id, binary=binary, options=options, ready_timeout=ready_timeout
        )

    async def agenerate(
        self,
        model_id: str,
        text: str,
        *,
        reference_audio: bytes | bytearray | memoryview | None = None,
        language: str | None = None,
        speaker: str | None = None,
        tone: str | None = None,
        sample_rate: int | None = None,
        max_output_tokens: int = 8192,
        stream: bool = False,
        **options: Any,
    ) -> list[ModalArtifact] | AsyncIterator[ClientDelta]:
        modal_options = {
            "language": language,
            "speaker": speaker,
            "tone": tone,
            "sample_rate": sample_rate,
            "streaming": stream,
            **options,
        }
        audio_buffers = [bytes(reference_audio)] if reference_audio is not None else []
        return await self._client._amodal_artifacts(
            request_type="audio",
            model_id=model_id,
            prompt=text,
            task_name="text_to_speech",
            modal_options=modal_options,
            audio_buffers=audio_buffers,
            max_generated_tokens=max_output_tokens,
            stream=stream,
        )

    def generate(
        self,
        model_id: str,
        text: str,
        *,
        reference_audio: bytes | bytearray | memoryview | None = None,
        language: str | None = None,
        speaker: str | None = None,
        sample_rate: int | None = None,
        max_output_tokens: int = 8192,
        stream: bool = False,
        **options: Any,
    ) -> list[ModalArtifact] | Iterator[ClientDelta]:
        result = self._client._sync_submit(
            self.agenerate(
                model_id,
                text,
                reference_audio=reference_audio,
                language=language,
                speaker=speaker,
                sample_rate=sample_rate,
                max_output_tokens=max_output_tokens,
                stream=stream,
                **options,
            )
        )
        if isinstance(result, AsyncIterator):
            return self._client._sync_iterator_bridge(result)
        return result

    async def atranscribe(
        self,
        model_id: str,
        pcm: Iterable[float],
    ) -> str:
        return await self._client._atranscribe_audio(model_id, pcm)

    def transcribe(self, model_id: str, pcm: Iterable[float]) -> str:
        return self._client._sync_submit(self.atranscribe(model_id, pcm))


class ImagesClient:
    def __init__(self, client: ClientTransport):
        self._client = client

    async def agenerate(
        self,
        model_id: str,
        prompt: str,
        *,
        height: int = 1024,
        width: int = 1024,
        num_steps: int = 48,
        guidance_scale: float = 7.0,
        seed: int | None = None,
        stream: bool = False,
        **options: Any,
    ) -> list[ModalArtifact] | AsyncIterator[ClientDelta]:
        modal_options = {
            "height": height,
            "width": width,
            "num_steps": num_steps,
            "guidance_scale": guidance_scale,
            "seed": seed,
            **options,
        }
        return await self._client._amodal_artifacts(
            request_type="image",
            model_id=model_id,
            prompt=prompt,
            task_name="text_to_image",
            modal_options=modal_options,
            max_generated_tokens=0,
            stream=stream,
        )

    def generate(
        self,
        model_id: str,
        prompt: str,
        *,
        height: int = 1024,
        width: int = 1024,
        num_steps: int = 48,
        guidance_scale: float = 7.0,
        seed: int | None = None,
        stream: bool = False,
        **options: Any,
    ) -> list[ModalArtifact] | Iterator[ClientDelta]:
        result = self._client._sync_submit(
            self.agenerate(
                model_id,
                prompt,
                height=height,
                width=width,
                num_steps=num_steps,
                guidance_scale=guidance_scale,
                seed=seed,
                stream=stream,
                **options,
            )
        )
        if isinstance(result, AsyncIterator):
            return self._client._sync_iterator_bridge(result)
        return result

    async def aedit(
        self,
        model_id: str,
        image: bytes | bytearray | memoryview,
        prompt: str,
        *,
        height: int | None = None,
        width: int | None = None,
        num_steps: int = 50,
        true_cfg_scale: float = 4.0,
        negative_prompt: str = " ",
        seed: int | None = None,
        stream: bool = False,
        **options: Any,
    ) -> list[ModalArtifact] | AsyncIterator[ClientDelta]:
        modal_options = {
            "height": height,
            "width": width,
            "num_steps": num_steps,
            "true_cfg_scale": true_cfg_scale,
            "negative_prompt": negative_prompt,
            "seed": seed,
            **options,
        }
        return await self._client._amodal_artifacts(
            request_type="image",
            model_id=model_id,
            prompt=prompt,
            task_name="image_to_image",
            modal_options=modal_options,
            max_generated_tokens=0,
            stream=stream,
            image_buffers=[bytes(image)],
        )

    def edit(
        self,
        model_id: str,
        image: bytes | bytearray | memoryview,
        prompt: str,
        *,
        height: int | None = None,
        width: int | None = None,
        num_steps: int = 50,
        true_cfg_scale: float = 4.0,
        negative_prompt: str = " ",
        seed: int | None = None,
        stream: bool = False,
        **options: Any,
    ) -> list[ModalArtifact] | Iterator[ClientDelta]:
        result = self._client._sync_submit(
            self.aedit(
                model_id,
                image,
                prompt,
                height=height,
                width=width,
                num_steps=num_steps,
                true_cfg_scale=true_cfg_scale,
                negative_prompt=negative_prompt,
                seed=seed,
                stream=stream,
                **options,
            )
        )
        if isinstance(result, AsyncIterator):
            return self._client._sync_iterator_bridge(result)
        return result


class ClientTransport:
    """
    A high-level Python client for the Proxy Inference Engine (PIE).

    Provides both synchronous and asynchronous interfaces for interacting
    with the shared, on-demand engine service managed by InferenceEngine.
    """

    def __init__(self, ipc_state: IPCState, model_registry: ModelRegistry):
        self._ipc_state = ipc_state
        self._model_registry = model_registry
        self.audio = AudioClient(self)
        self.images = ImagesClient(self)

        # For the synchronous wrapper
        self._sync_loop: asyncio.AbstractEventLoop | None = None
        self._sync_thread: threading.Thread | None = None
        self._sync_start_lock = threading.Lock()

    async def acancel_request(self, request_id: int) -> dict[str, Any]:
        """Cancel an in-flight PIE request by request id."""
        return await self._ipc_state.cancel_request(request_id)

    def cancel_request(self, request_id: int) -> dict[str, Any]:
        """Synchronous wrapper for canceling an in-flight PIE request."""
        return self._sync_submit(self.acancel_request(request_id))

    async def acancel_model_load(self, model_id: str) -> dict | None:
        """Cancel an in-progress PIE model load or activation."""
        return await self._model_registry.cancel_activation(model_id)

    def cancel_model_load(self, model_id: str) -> dict | None:
        """Synchronous wrapper for canceling an in-progress model load."""
        return self._sync_submit(self.acancel_model_load(model_id))

    async def _cancel_request_for_cleanup(self, request_id: int) -> None:
        await self._ipc_state.cancel_request_for_cleanup(request_id)

    def _sync_submit(self, coro: Any) -> Any:
        if (
            not self._sync_loop
            or not self._sync_thread
            or not self._sync_thread.is_alive()
        ):
            self._start_sync_event_loop()

        assert self._sync_loop, "Sync loop not initialized"
        future = asyncio.run_coroutine_threadsafe(coro, self._sync_loop)
        return future.result()

    async def _open_request(self) -> tuple[int, asyncio.Queue[ResponseDeltaDict]]:
        """Allocate a request id and register its response queue on this loop."""
        request_id = await self._ipc_state.get_next_request_id()
        response_queue: asyncio.Queue[ResponseDeltaDict] = asyncio.Queue()
        self._ipc_state.active_request_queues[request_id] = QueueRegistration(
            loop=asyncio.get_running_loop(), queue=response_queue
        )
        return request_id, response_queue

    def _close_request(self, request_id: int) -> None:
        self._ipc_state.active_request_queues.pop(request_id, None)

    async def _stream_deltas(
        self,
        request_id: int,
        response_queue: asyncio.Queue[ResponseDeltaDict],
        expected_finals: int = 1,
    ) -> AsyncIterator[ClientDelta]:
        stream_processor = self._async_process_stream(
            response_queue,
            expected_finals,
            bounded_wait=expected_finals > 1,
            on_cancel=lambda: self._cancel_request_for_cleanup(request_id),
        )
        try:
            async for delta in stream_processor:
                yield delta
        finally:
            await stream_processor.aclose()
            self._close_request(request_id)

    async def _amodal_artifacts(
        self,
        *,
        request_type: str,
        model_id: str,
        prompt: str,
        task_name: str,
        modal_options: dict[str, Any],
        max_generated_tokens: int,
        stream: bool,
        image_buffers: list[bytes] | None = None,
        audio_buffers: list[bytes] | None = None,
    ) -> list[ModalArtifact] | AsyncIterator[ClientDelta]:
        if self._ipc_state.engine_dead:
            raise RuntimeError("Engine process is dead; cannot submit new requests.")

        request_id, response_queue = await self._open_request()
        stream_managed_cleanup = False

        try:
            info = await self._model_info(model_id)
            response_channel_id = self._ipc_state.response_channel_id or request_id
            prompt_bytes = prompt.encode("utf-8")
            image_buffers = image_buffers or []
            audio_buffers = audio_buffers or []
            layout: list[dict[str, int | str]] = []
            if prompt_bytes or (not image_buffers and not audio_buffers):
                layout.append({"type": "text", "length": len(prompt_bytes)})
            layout.extend(
                {"type": "image", "length": len(buffer)} for buffer in image_buffers
            )
            layout.extend(
                {"type": "audio", "length": len(buffer)} for buffer in audio_buffers
            )
            clean_options = {
                key: value for key, value in modal_options.items() if value is not None
            }
            if (
                request_type == "audio"
                and info.formatter
                and "speaker" in clean_options
            ):
                aliases = info.formatter.capabilities.get("audio_generation", {}).get(
                    "voice_aliases", {}
                )
                speaker = clean_options["speaker"]
                if isinstance(speaker, str):
                    clean_options["speaker"] = aliases.get(speaker, speaker)
            modal_options_json = json.dumps(
                clean_options,
                separators=(",", ":"),
                ensure_ascii=False,
                sort_keys=True,
            )
            request_bytes = _build_request_payload(
                request_id=request_id,
                model_id=info.model_id,
                model_path=info.model_path,
                request_type=request_type,
                response_channel_id=response_channel_id,
                lossless_responses=self._ipc_state.lossless_responses,
                prompts=[
                    {
                        "prompt_bytes": prompt_bytes,
                        "image_buffers": image_buffers,
                        "audio_buffers": audio_buffers,
                        "layout": layout,
                        "max_generated_tokens": max_generated_tokens,
                        "task_name": task_name,
                        "modal_options_json": modal_options_json,
                        "sampling_params": {
                            "temperature": float(clean_options.get("temperature", 1.0)),
                            "top_p": float(clean_options.get("top_p", 1.0)),
                            "top_k": int(clean_options.get("top_k", -1)),
                            "min_p": float(clean_options.get("min_p", 0.0)),
                            "rng_seed": int(clean_options.get("seed", 0)),
                            "deterministic": bool(
                                clean_options.get("deterministic", False)
                            ),
                        },
                    }
                ],
            )
            await self._ipc_state.send_request(request_bytes)

            if stream:
                stream_managed_cleanup = True
                return self._stream_deltas(request_id, response_queue)

            deltas = [
                delta
                async for delta in self._async_process_stream(
                    response_queue,
                    on_cancel=lambda: self._cancel_request_for_cleanup(request_id),
                )
            ]
            return self._modal_artifacts_from_deltas(deltas)
        finally:
            if not stream_managed_cleanup:
                self._close_request(request_id)

    @staticmethod
    def _raise_on_error_delta(deltas: list[ClientDelta], default: str) -> None:
        for delta in deltas:
            if delta.error_message or (delta.finish_reason or "").lower() == "error":
                raise InferenceError(delta.error_message or delta.content or default)

    @staticmethod
    def _modal_artifacts_from_deltas(deltas: list[ClientDelta]) -> list[ModalArtifact]:
        ClientTransport._raise_on_error_delta(deltas, "Modal artifact request failed.")

        artifacts: list[ModalArtifact] = []
        for delta in deltas:
            if not delta.modal_bytes_b64:
                continue
            metadata = None
            if delta.modal_metadata_json:
                metadata = json.loads(delta.modal_metadata_json)
            artifacts.append(
                ModalArtifact(
                    type=delta.modal_type or "",
                    event=delta.modal_event or "",
                    mime_type=delta.modal_mime_type or "",
                    decoder_id=delta.modal_decoder_id or "",
                    data=base64.b64decode(delta.modal_bytes_b64),
                    metadata=metadata,
                    deltas=deltas,
                )
            )
        return artifacts

    async def _atranscribe_audio(self, model_id: str, pcm: Iterable[float]) -> str:
        pcm_bytes = self._encode_float32_pcm_bytes(pcm)
        if not pcm_bytes:
            return ""
        if self._ipc_state.engine_dead:
            raise RuntimeError("Engine process is dead; cannot submit new requests.")

        request_id, response_queue = await self._open_request()

        try:
            info = await self._model_info(model_id)
            response_channel_id = self._ipc_state.response_channel_id or request_id
            request_bytes = _build_request_payload(
                request_id=request_id,
                model_id=info.model_id,
                model_path=info.model_path,
                request_type="omni",
                response_channel_id=response_channel_id,
                lossless_responses=self._ipc_state.lossless_responses,
                prompts=[
                    {
                        "prompt_bytes": b"",
                        "audio_buffers": [pcm_bytes],
                        "layout": [
                            {"type": "text", "length": 0},
                            {"type": "audio", "length": len(pcm_bytes)},
                        ],
                        "max_generated_tokens": 0,
                    }
                ],
            )
            await self._ipc_state.send_request(request_bytes)
            deltas = [
                delta
                async for delta in self._async_process_stream(
                    response_queue,
                    on_cancel=lambda: self._cancel_request_for_cleanup(request_id),
                )
            ]
            self._raise_on_error_delta(deltas, "Transcription request failed.")
            return "".join(delta.content or "" for delta in deltas)
        finally:
            self._close_request(request_id)

    @staticmethod
    def _encode_float32_pcm_bytes(pcm: Iterable[float]) -> bytes:
        values = array("f", (float(sample) for sample in pcm))
        if values.itemsize != 4:
            raise RuntimeError("Platform float array is not 32-bit.")
        if sys.byteorder != "little":
            values.byteswap()
        return values.tobytes()

    async def _async_process_stream(
        self,
        response_queue: asyncio.Queue[ResponseDeltaDict],
        expected_final_prompt_count: int = 1,
        on_cancel: Callable[[], Awaitable[None]] | None = None,
        *,
        bounded_wait: bool = False,
    ) -> AsyncGenerator[ClientDelta, None]:
        """The core async stream processor."""
        completed_prompt_indexes: set[int] = set()
        completed = False
        try:
            while True:
                if bounded_wait:
                    delta = await self._ipc_state.next_delta(response_queue)
                else:
                    delta = await response_queue.get()

                sanitized_delta = dict(delta)
                # Clear SHM-related fields before yielding
                for key in (
                    "bulk_content_view",
                    "bulk_content_bytes",
                    "embedding_bytes",
                ):
                    sanitized_delta.pop(key, None)

                try:
                    client_delta = ClientDelta.model_validate(sanitized_delta)
                    if client_delta.is_final:
                        index = client_delta.prompt_index
                        if expected_final_prompt_count <= 1 or (
                            index is None
                            and (
                                client_delta.error_message
                                or (client_delta.finish_reason or "").lower() == "error"
                            )
                        ):
                            completed = True
                        else:
                            if (
                                index is None
                                or not 0 <= index < expected_final_prompt_count
                            ):
                                raise RuntimeError(
                                    "Batch final has no valid prompt index."
                                )
                            completed_prompt_indexes.add(index)
                            completed = (
                                len(completed_prompt_indexes)
                                == expected_final_prompt_count
                            )
                    yield client_delta
                finally:
                    release_delta_resources(
                        delta
                    )  # Release resources after consumer is done

                if completed:
                    break
        finally:
            if not completed and on_cancel:
                await on_cancel()
            # Clean up any remaining items if the generator is exited early
            while not response_queue.empty():
                try:
                    leftover = response_queue.get_nowait()
                    release_delta_resources(leftover)
                except asyncio.QueueEmpty:
                    break

    async def _async_process_raw_stream(
        self,
        response_queue: asyncio.Queue[ResponseDeltaDict],
        on_cancel: Callable[[], Awaitable[None]] | None = None,
    ) -> AsyncIterator[ResponseDeltaDict]:
        """Yield raw response deltas for Responses API event mapping."""
        # Intentionally mirrors _async_process_stream, but yields raw payloads
        # (including state_events) instead of ClientDelta objects.
        completed = False
        try:
            while True:
                delta = await response_queue.get()
                normalise_delta_payload(delta)
                should_stop = bool(delta.get("is_final_delta"))
                if should_stop:
                    completed = True

                try:
                    yield delta
                finally:
                    release_delta_resources(delta)

                if should_stop:
                    break
        finally:
            if not completed and on_cancel:
                await on_cancel()
            while not response_queue.empty():
                try:
                    leftover = response_queue.get_nowait()
                    release_delta_resources(leftover)
                except asyncio.QueueEmpty:
                    break

    async def _asubmit_prefill_task(
        self,
        request_id: int,
        model_id: str,
        texts: list[str],
        task_name: str,
    ) -> None:
        info = await self._model_info(model_id)
        engine_model_id = info.model_id
        response_channel_id = self._ipc_state.response_channel_id or request_id
        request_bytes = _build_request_payload(
            request_id=request_id,
            model_id=engine_model_id,
            model_path=info.model_path,
            request_type="prefill_task",
            response_channel_id=response_channel_id,
            lossless_responses=self._ipc_state.lossless_responses,
            prompts=[
                {
                    "prompt_bytes": text.encode("utf-8"),
                    "max_generated_tokens": 0,
                    "task_name": task_name,
                }
                for text in texts
            ],
        )
        await self._ipc_state.send_request(request_bytes)

    async def aprefill_task(
        self,
        model_id: str,
        text: str,
        task_name: str,
        *,
        stream: bool = False,
    ) -> list[ClientDelta] | AsyncIterator[ClientDelta]:
        if self._ipc_state.engine_dead:
            raise RuntimeError("Engine process is dead; cannot submit new requests.")

        request_id, response_queue = await self._open_request()
        stream_managed_cleanup = False

        try:
            await self._asubmit_prefill_task(request_id, model_id, [text], task_name)

            if stream:
                stream_managed_cleanup = True
                return self._stream_deltas(request_id, response_queue)

            deltas = [
                delta
                async for delta in self._async_process_stream(
                    response_queue,
                    on_cancel=lambda: self._cancel_request_for_cleanup(request_id),
                )
            ]
            return deltas
        finally:
            if not stream_managed_cleanup:
                self._close_request(request_id)

    def prefill_task(
        self,
        model_id: str,
        text: str,
        task_name: str,
        *,
        stream: bool = False,
    ) -> list[ClientDelta] | Iterator[ClientDelta]:
        result = self._sync_submit(
            self.aprefill_task(model_id, text, task_name, stream=stream)
        )
        if isinstance(result, AsyncIterator):
            return self._sync_iterator_bridge(result)
        return result

    async def aprefill_task_batch(
        self,
        model_id: str,
        texts: list[str],
        task_name: str,
    ) -> list[list[ClientDelta]]:
        if not texts:
            return []
        if self._ipc_state.engine_dead:
            raise RuntimeError("Engine process is dead; cannot submit new requests.")

        request_id, response_queue = await self._open_request()

        try:
            await self._asubmit_prefill_task(request_id, model_id, texts, task_name)
            deltas = [
                delta
                async for delta in self._async_process_stream(
                    response_queue,
                    expected_final_prompt_count=len(texts),
                    on_cancel=lambda: self._cancel_request_for_cleanup(request_id),
                )
            ]
        finally:
            self._close_request(request_id)

        deltas_by_prompt: list[list[ClientDelta]] = [[] for _ in texts]
        for delta in deltas:
            prompt_index = delta.prompt_index if delta.prompt_index is not None else 0
            if 0 <= prompt_index < len(deltas_by_prompt):
                deltas_by_prompt[prompt_index].append(delta)
        return deltas_by_prompt

    def prefill_task_batch(
        self,
        model_id: str,
        texts: list[str],
        task_name: str,
    ) -> list[list[ClientDelta]]:
        return self._sync_submit(self.aprefill_task_batch(model_id, texts, task_name))

    def _start_sync_event_loop(self) -> None:
        """Starts a dedicated event loop in a background thread for sync calls."""
        with self._sync_start_lock:
            if self._sync_thread and self._sync_thread.is_alive():
                return

            loop_started = threading.Event()

            def _loop_target():
                with asyncio.Runner() as runner:
                    self._sync_loop = runner.get_loop()
                    loop_started.set()
                    self._sync_loop.run_forever()

            self._sync_thread = threading.Thread(
                target=_loop_target, name="pie-client-sync-bridge", daemon=True
            )
            self._sync_thread.start()
            loop_started.wait()

    async def _model_info(self, model_id: str) -> ModelInfo:
        # The SDK caller chose this model, so an explicit local path is theirs
        # to use. HTTP requests never come through here.
        self._model_registry.allow_local_path(model_id)
        return await self._model_registry.get_info(model_id)

    def _sync_iterator_bridge(self, async_iterator: AsyncIterator[T]) -> Iterator[T]:
        """Bridges an async iterator to a sync iterator.

        Each delta is awaited the way IPCState.next_delta awaits one: engine-wide
        progress keeps the wait alive, DELTA_TIMEOUT_S of engine-wide silence
        ends it, and the hard ceiling bounds a request the engine dropped.
        """
        hard_timeout_s = float(
            os.getenv("ORCHARD_SYNC_DELTA_TIMEOUT_S", str(DELTA_HARD_TIMEOUT_S))
        )

        async def _next_delta() -> T:
            return await async_iterator.__anext__()

        future = None
        try:
            while True:
                if self._ipc_state.engine_dead:
                    raise RuntimeError(
                        "Engine process is dead; cannot receive further deltas."
                    )
                future = asyncio.run_coroutine_threadsafe(
                    _next_delta(),
                    self._sync_loop or asyncio.new_event_loop(),
                )
                start = time.monotonic()
                try:
                    while True:
                        now = time.monotonic()
                        newest_progress = max(
                            start, self._ipc_state.last_progress_monotonic
                        )
                        deadline = min(
                            newest_progress + DELTA_TIMEOUT_S, start + hard_timeout_s
                        )
                        if now >= deadline:
                            raise RuntimeError(
                                f"Timed out waiting for inference delta after {now - start:.1f}s. "
                                "Engine may have crashed."
                            )
                        try:
                            delta = future.result(timeout=deadline - now)
                            break
                        except TimeoutError:
                            if future.done():
                                delta = future.result()
                                break
                except StopAsyncIteration:
                    break
                yield delta
        finally:
            if future is not None and not future.done():
                future.cancel()
            aclose = getattr(async_iterator, "aclose", None)
            if aclose and self._sync_loop and self._sync_loop.is_running():
                future = asyncio.run_coroutine_threadsafe(aclose(), self._sync_loop)
                with contextlib.suppress(Exception):
                    future.result(timeout=5)

    def close(self):
        """Stops the background event loop thread if it was started."""
        if self._sync_loop and self._sync_loop.is_running():
            self._sync_loop.call_soon_threadsafe(self._sync_loop.stop)
        if self._sync_thread and self._sync_thread.is_alive():
            self._sync_thread.join(timeout=5.0)
