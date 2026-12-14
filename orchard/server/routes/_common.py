import asyncio
import logging
from collections.abc import Callable, Coroutine
from contextlib import asynccontextmanager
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


@asynccontextmanager
async def managed_stream_session(
    ipc_state: IPCState,
    request_id: int,
    queue: asyncio.Queue[ResponseDeltaDict],
    *,
    cancel_on_exit: bool = False,
    completed: Callable[[], bool] | None = None,
):
    """Context manager for streaming session lifecycle.

    Registers the queue for the request, and ensures cleanup of any
    leftover deltas (including memoryview release) on exit.
    """
    loop = asyncio.get_running_loop()
    ipc_state.active_request_queues[request_id] = QueueRegistration(
        loop=loop, queue=queue
    )
    try:
        yield queue
    finally:
        try:
            if cancel_on_exit and not (completed and completed()):
                try:
                    await ipc_state.cancel_request(request_id)
                except Exception:
                    logger.debug(
                        "Failed to cancel interrupted PIE request %d.",
                        request_id,
                        exc_info=True,
                    )
        finally:
            ipc_state.active_request_queues.pop(request_id, None)
            try:
                while True:
                    leftover = queue.get_nowait()
                    release_delta_resources(leftover)
                    queue.task_done()
            except asyncio.QueueEmpty:
                pass


async def run_non_streaming_request[T](
    request: Request,
    ipc_state: IPCState,
    request_id: int,
    request_bytes: bytes,
    gather: Callable[[asyncio.Queue[ResponseDeltaDict]], Coroutine[Any, Any, T]],
) -> T:
    """Submit a non-streaming request and gather its reply, cancelling on HTTP disconnect."""
    queue = asyncio.Queue[ResponseDeltaDict]()
    completed = False

    async def _run() -> T:
        await ipc_state.send_request(request_bytes)
        return await gather(queue)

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
        ipc_state, request_id, queue, cancel_on_exit=True, completed=lambda: completed
    ):
        work = asyncio.create_task(_run())
        watcher = asyncio.create_task(_watch_disconnect())
        try:
            done, _ = await asyncio.wait(
                (work, watcher), return_when=asyncio.FIRST_COMPLETED
            )
            if work in done:
                result = work.result()
                completed = True
                return result
            if watcher.result():
                raise HTTPException(status_code=499, detail="Client disconnected.")
            result = await work
            completed = True
            return result
        finally:
            for task in (work, watcher):
                if not task.done():
                    task.cancel()
            await asyncio.gather(work, watcher, return_exceptions=True)
