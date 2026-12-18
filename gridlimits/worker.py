"""Serialize DLL calls, including import, on a persistent thread."""
from concurrent.futures import Future
from queue import Queue
import threading
from typing import Any, Callable, TypeVar

_T = TypeVar("_T")

# The OpenDSS DLL binds thread-local state to the thread that imports it.
# Keep import and API calls on one worker. A daemon leaves that worker alive
# through Python shutdown, avoiding Windows access violations when a pool joins it.
_DSS_JOBS: Queue[Callable[[], None]] = Queue()
_DSS_START_LOCK = threading.Lock()
_DSS_MODULE: Any = None


def _process_dss_jobs() -> None:
    while True:
        _DSS_JOBS.get()()


_DSS_WORKER = threading.Thread(
    target=_process_dss_jobs, name="gridlimits-opendss", daemon=True
)


def _get_dss_on_worker() -> Any:
    """Import `dss` lazily on the dedicated OpenDSS worker thread only."""
    global _DSS_MODULE
    if _DSS_MODULE is None:
        import dss as dss_mod  # noqa: PLC0415

        _DSS_MODULE = dss_mod
    return _DSS_MODULE


def _run_on_dss_thread(fn: Callable[[], _T]) -> _T:
    """Execute a callable exclusively on the single persistent OpenDSS thread."""
    if threading.current_thread() is _DSS_WORKER:
        return fn()
    with _DSS_START_LOCK:
        if not _DSS_WORKER.is_alive():
            _DSS_WORKER.start()

    result: Future[_T] = Future()

    def execute() -> None:
        try:
            result.set_result(fn())
        except BaseException as error:
            result.set_exception(error)

    _DSS_JOBS.put(execute)
    return result.result()


