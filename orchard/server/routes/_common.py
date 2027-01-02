import asyncio
import logging
from collections.abc import AsyncGenerator, Callable, Coroutine
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass
from typing import Any

from fastapi import HTTPException, Request, status
from fastapi.responses import JSONResponse

from orchard.app.ipc_dispatch import (
    EngineDisconnectedError,
    IPCState,
    QueueRegistration,
)
from orchard.app.model_registry import (
    ModelInfo,
    ModelLoadState,
    ModelRegistry,
    ModelResolutionError,
)
from orchard.ipc.utils import ResponseDeltaDict, release_delta_resources
from orchard.server.exceptions import InferenceError

logger = logging.getLogger(__name__)


async def resolve_model(
    model_registry: ModelRegistry,
    requested_model: str,
) -> tuple[str, ModelInfo]:
    """Resolve a model ID to canonical ID and ModelInfo.

    Raises HTTPException for resolution errors, loading/downloading (202),
    failed (503), and missing runtime info (500).
    """
    try:
        model_state, canonical_id = await model_registry.schedule_model(requested_model)
    except ModelResolutionError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"message": str(exc), "candidates": exc.candidates},
        ) from exc
    except EngineDisconnectedError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    if model_state in {ModelLoadState.LOADING, ModelLoadState.ACTIVATING}:
        try:
            model_info = await model_registry.ensure_loaded(canonical_id)
        except RuntimeError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc
        return canonical_id, model_info

    if model_state == ModelLoadState.DOWNLOADING:
        raise _ModelNotReadyError(
            JSONResponse(
                status_code=status.HTTP_202_ACCEPTED,
                content={
                    "status": "downloading",
                    "message": "Model download in progress. Retry after a short delay.",
                    "model_id": canonical_id,
                },
                headers={"Retry-After": "30"},
            )
        )

    if model_state == ModelLoadState.FAILED:
        error_detail = model_registry.get_error(canonical_id) or "Model failed to load."
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=error_detail,
        )

    model_info = model_registry.get_if_ready(canonical_id)
    if not model_info:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Model '{canonical_id}' reported READY but no runtime info was found.",
        )

    return canonical_id, model_info


class _ModelNotReadyError(Exception):
    """Raised when a model is loading/downloading. Carries a JSONResponse."""

    def __init__(self, response: JSONResponse) -> None:
        self.response = response


@dataclass
class StreamSession:
    queue: asyncio.Queue[ResponseDeltaDict]
    cancel_on_exit: bool
    submission_error: str | None = None

    async def submit(self, ipc_state: IPCState, payload: bytes) -> None:
        # Cancellation can arrive after NNG took the bytes but before we resume.
        self.cancel_on_exit = True
        try:
            await ipc_state.send_request(payload)
        except EngineDisconnectedError:
            self.cancel_on_exit = False
            raise


@asynccontextmanager
async def managed_stream_session(
    ipc_state: IPCState,
    request_id: int,
    queue: asyncio.Queue[ResponseDeltaDict],
    *,
    cancel_on_exit: bool = False,
):
    session = StreamSession(queue, cancel_on_exit)
    ipc_state.active_request_queues[request_id] = QueueRegistration(
        loop=asyncio.get_running_loop(), queue=queue
    )
    try:
        yield session
    finally:
        try:
            if session.cancel_on_exit:
                await ipc_state.cancel_request_for_cleanup(request_id)
        finally:
            ipc_state.active_request_queues.pop(request_id, None)
            while not queue.empty():
                release_delta_resources(queue.get_nowait())
                queue.task_done()


async def stream_request(
    ipc_state: IPCState,
    request_id: int,
    request_bytes: bytes,
    events: Callable[[StreamSession], AsyncGenerator[dict[str, str], None]],
) -> AsyncGenerator[dict[str, str], None]:
    async with managed_stream_session(
        ipc_state, request_id, asyncio.Queue()
    ) as session:
        try:
            await session.submit(ipc_state, request_bytes)
        except (RuntimeError, TimeoutError, InferenceError) as exc:
            logger.error("Failed to submit streaming request %d: %s", request_id, exc)
            session.submission_error = str(exc) or "Submission timed out"
        async with aclosing(events(session)) as stream:
            async for event in stream:
                yield event


async def run_non_streaming_request[T](
    request: Request,
    ipc_state: IPCState,
    request_id: int,
    request_bytes: bytes,
    gather: Callable[[asyncio.Queue[ResponseDeltaDict]], Coroutine[Any, Any, T]],
) -> T:
    async def _run() -> T:
        await session.submit(ipc_state, request_bytes)
        result = await gather(session.queue)
        session.cancel_on_exit = False
        return result

    async def _watch_disconnect() -> bool:
        try:
            while (await request.receive())["type"] != "http.disconnect":
                continue
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.debug(
                "Disconnect watcher stopped early for request %d.",
                request_id,
                exc_info=True,
            )
            return False
        return True

    async with managed_stream_session(
        ipc_state, request_id, asyncio.Queue()
    ) as session:
        work = asyncio.create_task(_run())
        watcher = asyncio.create_task(_watch_disconnect())
        try:
            done, _ = await asyncio.wait(
                (work, watcher), return_when=asyncio.FIRST_COMPLETED
            )
            if work not in done and watcher.result():
                raise HTTPException(status_code=499, detail="Client disconnected.")
            return await work
        finally:
            for task in (work, watcher):
                if not task.done():
                    task.cancel()
            await asyncio.gather(work, watcher, return_exceptions=True)
