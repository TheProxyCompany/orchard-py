from __future__ import annotations

import asyncio
import atexit
import json
import logging
import os
import random
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Self

import dotenv
import pynng
from filelock import FileLock

from orchard.app.ipc_dispatch import IPCState
from orchard.app.model_registry import ModelRegistry
from orchard.clients import Client, get_client
from orchard.engine.fetch import (
    check_for_updates_async,
    get_available_update,
    get_engine_path,
)
from orchard.engine.global_context import GlobalContext, global_context
from orchard.engine.io import (
    EnginePaths,
    close_sockets,
    get_engine_file_paths,
    initialize_sockets,
    remove_response_endpoint,
)
from orchard.engine.model_preparation import ModelLoadRequest, native_adapter
from orchard.engine.multiprocess import (
    pid_is_alive,
    read_pid_file,
    reap_engine_process,
    stop_engine_process,
    wait_for_engine_ready,
    wait_for_exit,
)
from orchard.ipc import endpoints as ipc_endpoints

logger = logging.getLogger(__name__)
dotenv.load_dotenv()

_log_handler: logging.Handler | None = None
_dispatcher_cleanup_registered = False
_in_atexit = False


_LOCK_TIMEOUT_S = 30.0


def _process_executable_path(pid: int) -> Path | None:
    proc_exe = Path("/proc") / str(pid) / "exe"
    if proc_exe.exists():
        try:
            return proc_exe.resolve(strict=True)
        except OSError:
            return None

    try:
        result = subprocess.run(
            ["ps", "-p", str(pid), "-o", "command="],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None

    command = result.stdout.strip()
    if not command:
        return None

    argv = shlex.split(command)
    if not argv:
        return None

    executable = Path(argv[0])
    if not executable.is_absolute():
        return None
    try:
        return executable.resolve(strict=True)
    except OSError:
        return None


def _pid_is_engine(pid: int) -> bool:
    """
    True if the pid currently belongs to a PIE engine binary.

    Pid files can go stale and the OS recycles pids, so a pid read from disk
    may name an arbitrary unrelated process. Every signal an engine lifecycle
    path sends must first pass this check.
    """
    executable = _process_executable_path(pid)
    return executable is not None and executable.name == "proxy_inference_engine"


def _mark_process_atexit() -> None:
    global _in_atexit
    _in_atexit = True


atexit.register(_mark_process_atexit)


class InferenceEngine:
    """Process-safe manager that launches and reference-counts orchard engine."""

    def __init__(
        self,
        client_log_file: Path | None = None,
        engine_log_file: Path | None = None,
        startup_timeout: float = 60.0,
        load_models: list[str | ModelLoadRequest] | None = None,
    ):
        check_for_updates_async()  # Fire-and-forget background update check

        self._paths = get_engine_file_paths(client_log_file, engine_log_file)
        self._setup_logging(client_log_file, engine_log_file)
        self._startup_timeout = float(startup_timeout)
        self._lock = FileLock(str(self._paths.lock_file), timeout=_LOCK_TIMEOUT_S)
        self._engine_bin = get_engine_path()
        self._lease_active = False
        self._closed = False
        self._launch_process: subprocess.Popen | None = None

        self._acquire_lease_and_init_global_context()
        if load_models:
            try:
                loop = asyncio.get_running_loop()
                task = loop.create_task(self.load_models(load_models))
                task.add_done_callback(
                    lambda t: t.result() if not t.cancelled() else None
                )
            except RuntimeError:
                asyncio.run(self.load_models(load_models))

    def __enter__(self) -> Self:
        if self._closed:
            raise RuntimeError("InferenceEngine instance already closed.")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    async def __aenter__(self) -> Self:
        # The startup logic is synchronous, so this is straightforward
        if self._closed:
            raise RuntimeError("InferenceEngine instance already closed.")
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        # The close logic is synchronous and blocking, so we run it in an executor
        # to avoid blocking the asyncio event loop.
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self.close)

    async def load_models(self, model_ids: list[str | ModelLoadRequest]):
        unique = {
            ModelLoadRequest(item).key() if isinstance(item, str) else item.key(): item
            for item in model_ids
        }
        requests = list(unique.values())
        names = [item if isinstance(item, str) else item.model_id for item in requests]
        logger.info("Loading models: %s", ", ".join(names))
        await asyncio.gather(
            *(
                self.load_model(item)
                if isinstance(item, str)
                else self.load_model(item.model_id, options=item.options)
                for item in requests
            )
        )
        logger.info("Models loaded: %s", ", ".join(names))

    async def load_model(self, model_id: str, *, options: dict | None = None):
        """
        Requests the engine to load a model and waits for it to become ready.
        """
        if not global_context.model_registry:
            raise RuntimeError("Model registry is not initialized.")
        if adapter := native_adapter(model_id):
            await adapter.prepare(model_id, options=options)
            return
        if options:
            raise ValueError(
                "This model adapter does not accept native streaming options"
            )
        global_context.model_registry.allow_local_path(model_id)
        await global_context.model_registry.ensure_loaded(model_id)

    def client(self, model_id: str | None = None) -> Client:
        if self._closed:
            raise RuntimeError("InferenceEngine has been closed.")
        if global_context.ipc_state is None:
            raise RuntimeError("IPC state is not initialized.")
        if global_context.model_registry is None:
            raise RuntimeError("Model registry is not initialized.")

        return get_client(
            model_id,
            ipc_state=global_context.ipc_state,
            model_registry=global_context.model_registry,
        )

    def ipc_state(self) -> IPCState:
        if self._closed:
            raise RuntimeError("InferenceEngine has been closed.")
        if global_context.ipc_state is None:
            raise RuntimeError("IPC state is not initialized.")
        return global_context.ipc_state

    def model_registry(self) -> ModelRegistry:
        if self._closed:
            raise RuntimeError("InferenceEngine has been closed.")
        if global_context.model_registry is None:
            raise RuntimeError("Model registry is not initialized.")
        return global_context.model_registry

    def close(self) -> None:
        if self._closed:
            return

        with self._lock:
            if self._closed:
                return

            try:
                if not self._lease_active:
                    return
                with global_context.lock:
                    if global_context.ref_count > 0:
                        global_context.ref_count -= 1
                    release_process_lease = global_context.ref_count == 0
                if not release_process_lease:
                    return

                engine_pid = read_pid_file(self._paths.pid_file)
                engine_running = engine_pid is not None and pid_is_alive(engine_pid)

                if engine_running:
                    try:
                        self._send_client_lifecycle_command("client_deregister")
                    except Exception:
                        logger.warning(
                            "Failed to deregister client PID %s from PIE during close.",
                            os.getpid(),
                            exc_info=True,
                        )

                self.shutdown_global_context(
                    global_context,
                    decrement_ref=False,
                )
            finally:
                self._lease_active = False
                self._closed = True

    def _launch_engine_locked(self) -> None:
        cache_dir = self._paths.cache_dir
        cache_dir.mkdir(parents=True, exist_ok=True)

        ready_file = self._paths.ready_file
        ready_file.unlink(missing_ok=True)
        self._paths.pid_file.unlink(missing_ok=True)

        cmd = [str(self._engine_bin)]
        process = None
        try:
            with open(self.engine_log_path, "w") as log_handle:
                process = subprocess.Popen(
                    cmd,
                    stdout=log_handle,
                    stderr=log_handle,
                    start_new_session=True,
                )
                self._launch_process = process
        except Exception as e:
            if process:
                process.terminate()
                process.wait(timeout=10)
            raise RuntimeError(
                f"Failed to launch orchard engine executable: {e}"
            ) from e

    def _acquire_lease_and_init_global_context(self):
        """
        Main startup logic. Manages engine process and in-process app state.
        This entire method is protected by a system-wide file lock.
        """
        if self._closed or self._lease_active:
            return

        deadline = time.monotonic() + self._startup_timeout
        while True:
            engine_pid = None
            launched_fresh = False
            try:
                with self._lock:
                    engine_pid = read_pid_file(self._paths.pid_file)
                    engine_running = (
                        engine_pid is not None
                        and pid_is_alive(engine_pid)
                        and _pid_is_engine(engine_pid)
                    )
                    if not engine_running:
                        engine_pid = None
                        self._paths.pid_file.unlink(missing_ok=True)
                        self._paths.ready_file.unlink(missing_ok=True)
                    elif self._must_restart_running_engine(engine_pid):
                        self._stop_engine_locked(engine_pid)
                        engine_pid = None
                        engine_running = False

                    launched_fresh = not engine_running
                    if launched_fresh:
                        logger.debug("Inference engine not running. Launching new instance.")
                        try:
                            self._launch_engine_locked()
                            engine_pid = self._wait_for_engine_ready()
                        except BaseException:
                            self._cleanup_failed_launch()
                            raise

                    try:
                        self._init_context_and_register()
                    except Exception:
                        if launched_fresh:
                            self._cleanup_failed_launch()
                        raise
                break
            except Exception:
                # A last-client shutdown may have committed before registration.
                # Let other clients close while waiting; an attach failure never
                # grants ownership of a live engine.
                if launched_fresh or engine_pid is None:
                    raise
                if not wait_for_exit(
                    engine_pid, timeout=max(0.0, deadline - time.monotonic())
                ) or time.monotonic() >= deadline:
                    raise

        if launched_fresh and global_context.ipc_state:
            global_context.ipc_state.launched_engine = True
        self._lease_active = True

    def _init_context_and_register(self) -> None:
        created_context = self.initialize_global_context(global_context, self._paths)
        if created_context:
            try:
                self._send_client_lifecycle_command("client_register")
            except Exception:
                self.shutdown_global_context(global_context, decrement_ref=True)
                raise

    def _must_restart_running_engine(self, pid: int) -> bool:
        if "PIE_LOCAL_BUILD" not in os.environ:
            return False

        running_engine = _process_executable_path(pid)
        expected_engine = self._engine_bin.resolve(strict=False)
        if running_engine == expected_engine:
            return False

        logger.info(
            "Running orchard engine PID %s uses %s, expected %s from PIE_LOCAL_BUILD; restarting.",
            pid,
            running_engine if running_engine is not None else "<unknown>",
            expected_engine,
        )
        return True

    def _wait_for_engine_ready(self) -> int:
        logger.info("Waiting for ENGINE_READY event from the C++ engine...")
        return wait_for_engine_ready(
            self._paths.pid_file,
            self._startup_timeout,
            process_alive_check=lambda: (
                self._launch_process is not None and self._launch_process.poll() is None
            ),
            expected_pid=self._launch_process.pid if self._launch_process else None,
        )

    def _cleanup_failed_launch(self) -> None:
        if self._launch_process and self._launch_process.poll() is None:
            self._launch_process.terminate()
            try:
                self._launch_process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._launch_process.kill()
                self._launch_process.wait(timeout=5)
        self._launch_process = None
        self._paths.pid_file.unlink(missing_ok=True)
        self._paths.ready_file.unlink(missing_ok=True)

    def _stop_engine_locked(self, pid: int) -> None:
        if not pid_is_alive(pid):
            logger.debug("orchard engine PID %s already exited.", pid)
            self._paths.pid_file.unlink(missing_ok=True)
            self._paths.ready_file.unlink(missing_ok=True)
            return

        if not _pid_is_engine(pid):
            logger.warning(
                "PID %s from stale pid file is not a proxy_inference_engine "
                "process; cleaning up without signaling it.",
                pid,
            )
            self._paths.pid_file.unlink(missing_ok=True)
            self._paths.ready_file.unlink(missing_ok=True)
            return

        if not stop_engine_process(pid, timeout=5.0):
            logger.warning("Failed to stop orchard engine PID %s.", pid)
            raise RuntimeError(f"Failed to stop orchard engine PID {pid}.")

        reap_engine_process(pid)
        self._paths.pid_file.unlink(missing_ok=True)
        self._paths.ready_file.unlink(missing_ok=True)
        logger.info("orchard engine PID %s stopped and readiness cleared.", pid)

    def _send_client_lifecycle_command(
        self, command_type: str, timeout_s: float = 5.0
    ) -> dict:
        socket = pynng.Req0()
        try:
            socket.recv_timeout = max(1, int(timeout_s * 1000))
            socket.send_timeout = max(1, int(timeout_s * 1000))
            socket.dial(ipc_endpoints.MANAGEMENT_URL, block=True)
            payload = json.dumps(
                {"type": command_type, "client_pid": os.getpid()}
            ).encode("utf-8")
            socket.send(payload)
            reply_bytes = socket.recv()
        finally:
            socket.close()

        try:
            response = json.loads(reply_bytes.decode("utf-8"))
        except Exception as exc:
            raise RuntimeError(
                f"Engine returned malformed {command_type} response."
            ) from exc

        status = response.get("status")
        if status not in {"ok", "accepted"}:
            message = response.get("message", "unknown error")
            raise RuntimeError(
                f"Engine rejected {command_type} for PID {os.getpid()}: {message}"
            )

        return response

    def _setup_logging(
        self, client_log_file: Path | None = None, engine_log_file: Path | None = None
    ) -> None:
        self.engine_log_path = (
            Path(engine_log_file) if engine_log_file else self._paths.engine_log_file
        )
        self.engine_log_path.parent.mkdir(parents=True, exist_ok=True)

        global _log_handler
        if _log_handler is not None:
            return

        resolved_client_log = (
            client_log_file if client_log_file else self._paths.client_log_file
        )
        resolved_client_log.parent.mkdir(parents=True, exist_ok=True)
        log_level = os.getenv("LOG_LEVEL", "INFO")
        handler = logging.FileHandler(resolved_client_log, mode="w", encoding="utf-8")
        formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
        handler.setFormatter(formatter)
        handler.setLevel(log_level)
        root_logger = logging.getLogger()
        root_logger.addHandler(handler)
        root_logger.setLevel(log_level)
        _log_handler = handler
        logger.info(
            "InferenceEngine initialized with client log file: %s",
            resolved_client_log,
        )

    @staticmethod
    def shutdown(timeout: float = 15.0) -> bool:
        """
        Forcefully stops the shared orchard engine process, bypassing reference counts.

        This is an administrative action that will terminate the engine even if
        other clients are connected.

        Returns:
            True if the engine was stopped gracefully, False otherwise.
        """
        if update := get_available_update():
            logger.info("Orchard upgrade available: %s", update)
            print(
                f"Orchard upgrade available. Run `orchard upgrade` to install: {update}"
            )

        paths = get_engine_file_paths(None, None)
        lock = FileLock(str(paths.lock_file), timeout=_LOCK_TIMEOUT_S)

        with lock:
            pid = read_pid_file(paths.pid_file)
            if pid is None or not pid_is_alive(pid):
                logger.info("Engine is not running. Cleaning up any stale files.")
                paths.pid_file.unlink(missing_ok=True)
                paths.ready_file.unlink(missing_ok=True)
                return True

            if not _pid_is_engine(pid):
                logger.warning(
                    "PID %d from stale pid file is not a proxy_inference_engine "
                    "process; cleaning up without signaling it.",
                    pid,
                )
                paths.pid_file.unlink(missing_ok=True)
                paths.ready_file.unlink(missing_ok=True)
                return True

            logger.info("Sending shutdown signal (SIGINT) to engine process %d.", pid)

            # Use a private helper to contain the actual signaling logic
            shutdown_successful = stop_engine_process(pid, timeout)

            if shutdown_successful:
                paths.pid_file.unlink(missing_ok=True)
                paths.ready_file.unlink(missing_ok=True)
                reap_engine_process(pid)
                logger.info("Engine process %d terminated gracefully.", pid)
                return True

            logger.critical(
                "Engine process %d failed to stop. State files preserved for manual intervention.",
                pid,
            )
            raise RuntimeError(
                f"Force shutdown failed for engine process {pid}. Manual cleanup required."
            )

    @staticmethod
    def generate_response_channel_id() -> int:
        pid_component = os.getpid() & 0xFFFFFFFF
        random_component = random.getrandbits(32)
        channel_id = (pid_component << 32) | random_component
        if channel_id == 0:
            channel_id = 1
        return channel_id

    @staticmethod
    def _request_dispatcher_shutdown(ctx: GlobalContext) -> None:
        if ctx.ipc_state:
            ctx.ipc_state.shutdown_requested = True
            # Every shutdown path starts here, and not every one reaches the
            # socket close that would remove the file.
            remove_response_endpoint(ctx.ipc_state)

    @staticmethod
    def _join_dispatcher_thread(ctx: GlobalContext, timeout_s: float = 3.0) -> bool:
        if ctx.dispatcher_thread and ctx.dispatcher_thread.is_alive():
            ctx.dispatcher_thread.join(timeout=timeout_s)
        return not (ctx.dispatcher_thread and ctx.dispatcher_thread.is_alive())

    @staticmethod
    def _close_sockets_if_dispatcher_stopped(ctx: GlobalContext) -> None:
        if ctx.dispatcher_thread and ctx.dispatcher_thread.is_alive():
            logger.warning(
                "Skipping socket close because dispatcher thread did not stop in time."
            )
            return
        # shutdown_requested is already set, so no new socket operations can
        # start; wait for in-flight ones to drain. Closing NNG sockets under a
        # pending asend/arecv frees aio structures still in use and aborts the
        # process, so leak the sockets instead when the drain times out.
        if ctx.ipc_state and not ctx.ipc_state.wait_for_inflight_drain(timeout_s=5.0):
            logger.warning(
                "Skipping socket close because in-flight IPC operations did not drain in time."
            )
            return
        close_sockets(ctx.ipc_state)

    @staticmethod
    def initialize_global_context(ctx: GlobalContext, paths: EnginePaths) -> bool:
        """Initializes the singleton app state components in a thread-safe way."""
        with ctx.lock:
            ctx.ref_count += 1
            if ctx.initialized:
                return False

            logger.info("Initializing global Python application state for PIE.")
            response_channel_id = InferenceEngine.generate_response_channel_id()

            try:
                # Initialize IPC State container
                ctx.ipc_state = IPCState(ctx)
                ctx.ipc_state.response_channel_id = response_channel_id
                ctx.ipc_state.engine_pid_file = paths.pid_file

                # Create Model Registry
                ctx.model_registry = ModelRegistry(ctx.ipc_state)

                # Connect sockets (Engine is guaranteed ready by this point)
                initialize_sockets(ctx.ipc_state, response_channel_id)

                # Start the dispatcher thread
                def _dispatcher_thread_target(ipc_state: IPCState):
                    loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(loop)
                    try:
                        loop.run_until_complete(IPCState.run_ipc_listener(ipc_state))
                    finally:
                        loop.close()

                ctx.dispatcher_thread = threading.Thread(
                    target=_dispatcher_thread_target,
                    args=(ctx.ipc_state,),
                    name="pie-async-dispatcher",
                    daemon=True,
                )
                ctx.dispatcher_thread.start()

                # Ensure sockets close and dispatcher joins on abrupt process exit (e.g., Ctrl-C)
                def _cleanup_dispatcher():
                    global _in_atexit
                    _in_atexit = True
                    InferenceEngine._request_dispatcher_shutdown(ctx)
                    InferenceEngine._join_dispatcher_thread(ctx, timeout_s=3.0)
                    # Avoid nng_close during interpreter finalization: this can
                    # deadlock in CFFI/NNG on process shutdown.
                    # Normal close() calls still perform explicit socket cleanup.

                global _dispatcher_cleanup_registered
                if not _dispatcher_cleanup_registered:
                    atexit.register(_cleanup_dispatcher)
                    _dispatcher_cleanup_registered = True

                ctx.initialized = True
                logger.info("Global Python application state initialized.")
                return True

            except Exception:
                ctx.ref_count -= 1
                logger.exception("Failed to initialize Python application state.")

                InferenceEngine._request_dispatcher_shutdown(ctx)
                InferenceEngine._join_dispatcher_thread(ctx, timeout_s=3.0)
                InferenceEngine._close_sockets_if_dispatcher_stopped(ctx)
                ctx.dispatcher_thread = None
                ctx.ipc_state = None
                ctx.model_registry = None
                raise

    @staticmethod
    def shutdown_global_context(ctx: GlobalContext, decrement_ref: bool = True) -> None:
        with ctx.lock:
            if decrement_ref and ctx.ref_count > 0:
                ctx.ref_count -= 1

            # Only shut down if ref_count hits zero
            if not ctx.initialized or ctx.ref_count > 0:
                return

            logger.info("Shutting down global Python application state.")

            InferenceEngine._request_dispatcher_shutdown(ctx)
            InferenceEngine._join_dispatcher_thread(ctx, timeout_s=3.0)

            is_finalizing = _in_atexit or sys.is_finalizing()
            if is_finalizing:
                logger.warning(
                    "Interpreter finalizing; skipping explicit socket close to avoid NNG deadlock."
                )
            else:
                InferenceEngine._close_sockets_if_dispatcher_stopped(ctx)

            ctx.dispatcher_thread = None
            if not is_finalizing:
                ctx.ipc_state = None
                ctx.model_registry = None
            ctx.initialized = False

            logger.info("Global Python application state shut down.")

            global _log_handler

            if _log_handler is not None:
                root_logger = logging.getLogger()
                root_logger.removeHandler(_log_handler)
                _log_handler.close()
                _log_handler = None


__all__ = ["InferenceEngine"]
