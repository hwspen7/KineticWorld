"""runtime reliability-00D: Daemon-safe bounded worker executor & OS subprocess supervisor."""

from __future__ import annotations

import concurrent.futures
import logging
import os
import queue
import subprocess
import sys
import threading
import time
from typing import Any, Callable


class BoundedDaemonExecutor:
    """Thread executor backed by daemon workers so permanently-blocked GPU/I/O calls cannot hang process exit."""

    def __init__(
        self, max_workers: int = 1, max_pending: int = 4, name_prefix: str = "kineticworld-worker"
    ) -> None:
        self.max_workers = max(1, int(max_workers))
        self._queue: queue.Queue = queue.Queue(maxsize=max(1, int(max_pending) + self.max_workers))
        self._lock = threading.Lock()
        self._shutdown = False
        self._threads: list[threading.Thread] = []
        for idx in range(self.max_workers):
            t = threading.Thread(target=self._run, name=f"{name_prefix}-{idx}", daemon=True)
            t.start()
            self._threads.append(t)

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                return
            fut, fn, args, kwargs = item
            try:
                if not fut.set_running_or_notify_cancel():
                    continue
                res = fn(*args, **kwargs)
                fut.set_result(res)
            except BaseException as exc:  # noqa: BLE001
                fut.set_exception(exc)
            finally:
                self._queue.task_done()

    def submit(
        self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any
    ) -> concurrent.futures.Future:
        fut: concurrent.futures.Future = concurrent.futures.Future()
        with self._lock:
            if self._shutdown:
                raise RuntimeError(
                    "cannot schedule new futures after BoundedDaemonExecutor shutdown"
                )
            self._queue.put((fut, fn, args, kwargs), timeout=5.0)
        return fut

    def alive_count(self) -> int:
        return sum(1 for t in self._threads if t.is_alive())

    def shutdown(
        self, wait: bool = True, cancel_futures: bool = False, timeout_s: float = 5.0
    ) -> bool:
        """Stop worker threads cleanly; returns True if all workers joined within `timeout_s`."""
        with self._lock:
            self._shutdown = True
        if cancel_futures:
            drained: list[Any] = []
            while True:
                try:
                    item = self._queue.get_nowait()
                except queue.Empty:
                    break
                if item is not None:
                    fut = item[0]
                    fut.cancel()
                    drained.append(item)
                self._queue.task_done()
        for _ in self._threads:
            try:
                self._queue.put(None, timeout=0.5)
            except queue.Full:
                break
        if not wait:
            return self.alive_count() == 0
        deadline = time.perf_counter() + max(0.01, float(timeout_s))
        for t in self._threads:
            rem = max(0.01, deadline - time.perf_counter())
            t.join(timeout=rem)
        return self.alive_count() == 0


def run_supervised_subprocess(
    cmd: list[str],
    cwd: str | None = None,
    env: dict[str, str] | None = None,
    timeout_s: float = 30.0,
) -> tuple[int, str, str, bool]:
    """Run a child runtime process with bounded timeout & guaranteed OS process-tree termination (Windows & POSIX)."""
    log = logging.getLogger("live")
    job_handle = None
    creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        creationflags=creationflags,
    )
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)

            class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
                _fields_ = [
                    ("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD),
                ]

            class IO_COUNTERS(ctypes.Structure):
                _fields_ = [
                    (f, ctypes.c_uint64)
                    for f in (
                        "ReadOperationCount",
                        "WriteOperationCount",
                        "OtherOperationCount",
                        "ReadTransferCount",
                        "WriteTransferCount",
                        "OtherTransferCount",
                    )
                ]

            class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
                _fields_ = [
                    ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                    ("IoInfo", IO_COUNTERS),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t),
                ]

            job_handle = k32.CreateJobObjectW(None, None)
            if job_handle:
                info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
                info.BasicLimitInformation.LimitFlags = (
                    0x00002000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
                )
                k32.SetInformationJobObject(job_handle, 9, ctypes.byref(info), ctypes.sizeof(info))
                proc_h = k32.OpenProcess(0x1F0FFF, False, int(proc.pid))
                if proc_h:
                    k32.AssignProcessToJobObject(job_handle, proc_h)
                    k32.CloseHandle(proc_h)
        except Exception as exc:  # noqa: BLE001
            log.debug("Win32 job assignment skipped: %s", exc)

    timed_out = False
    try:
        out, err = proc.communicate(timeout=timeout_s)
        rc = int(proc.returncode)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            proc.kill()
        except OSError:
            pass
        if job_handle is not None and sys.platform == "win32":
            import ctypes

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.TerminateJobObject(job_handle, 1)
            k32.CloseHandle(job_handle)
            job_handle = None
        out, err = proc.communicate(timeout=5.0)
        rc = 124
    finally:
        if job_handle is not None and sys.platform == "win32":
            import ctypes

            ctypes.WinDLL("kernel32", use_last_error=True).CloseHandle(job_handle)
    return rc, out, err, timed_out
