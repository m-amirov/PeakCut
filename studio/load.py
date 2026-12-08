"""How busy the server really is, measured every second: processor, memory and disk.

Nothing here counts people. New heavy work (another video, another recording) starts only while the machine has
room, waits in line for a moment when it is nearly full, and is let through the second it frees up again. That is
what keeps a rush from slowing everyone down or crashing the server."""
import os
import shutil
import sys
import threading
import time
from contextlib import contextmanager

from . import config

BUSY_CPU = float(config.env("PEAKCUT_BUSY_CPU", "82"))          # percent: above this, no extra videos are started
MIN_FREE_RAM_GB = float(config.env("PEAKCUT_MIN_FREE_RAM_GB", "1.5"))
MIN_FREE_DISK_GB = max(1.0, float(config.env("PEAKCUT_MIN_FREE_DISK_GB", str(config.STORAGE_FREE_RESERVE_GB))))

_state = {"cpu": 0.0, "ram_free": 99.0, "disk_free": 99.0, "at": 0.0}
_force = None            # tests only: pretend the server is busy (True) or free (False)
_started = False
_lock = threading.Lock()
_mach = None             # macOS: libSystem and this machine's Mach host port, looked up once
_resource_slots = threading.BoundedSemaphore(max(1, int(config.JOB_WORKERS)))
_active_resource_slots = 0


def _mach_numbers(flavor: int, words: int, call: str):
    """macOS: one of the kernel's statistics records, as `words` 32-bit numbers.

    macOS has no /proc, so the numbers come from the Mach kernel instead. It checks the length it is handed and
    refuses anything short, so `words` has to be the record's full width even when only the first few are wanted.
    Raises OSError if the kernel will not answer."""
    global _mach
    if _mach is None:
        import ctypes
        lib = ctypes.CDLL("/usr/lib/libSystem.dylib")
        lib.mach_host_self.restype = ctypes.c_uint
        _mach = (ctypes, lib, lib.mach_host_self())
    ctypes, lib, host = _mach
    got = (ctypes.c_uint * words)()
    n = ctypes.c_uint(words)
    if getattr(lib, call)(host, flavor, ctypes.byref(got), ctypes.byref(n)) != 0:    # 0 is KERN_SUCCESS
        raise OSError(f"the Mach kernel refused {call}, flavor {flavor}")
    return got


def _cpu_times():
    """(busy, total) processor time so far, in any unit."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        idle, kernel, user = wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME()
        ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user))
        n = lambda f: (f.dwHighDateTime << 32) | f.dwLowDateTime          # noqa: E731
        total = n(kernel) + n(user)                                        # kernel time includes idle time
        return total - n(idle), total
    if sys.platform == "darwin":
        # HOST_CPU_LOAD_INFO: four running tick counts, in the order user, system, idle, nice
        c = _mach_numbers(3, 4, "host_statistics")
        total = c[0] + c[1] + c[2] + c[3]
        return total - c[2], total
    with open("/proc/stat", encoding="ascii") as f:
        v = [int(x) for x in f.readline().split()[1:9]]
    return sum(v) - v[3] - v[4], sum(v)                                    # everything except idle and waiting on disk


def _ram_free_gb() -> float:
    if os.name == "nt":
        import ctypes

        class M(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
                (n, ctypes.c_ulonglong) for n in ("total", "avail", "tpf", "apf", "tv", "av", "aev")]
        m = M()
        m.dwLength = ctypes.sizeof(M)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.avail / 1e9
    if sys.platform == "darwin":
        # HOST_VM_INFO64 is 38 numbers wide; the 1st is pages free and the 3rd pages inactive. Inactive pages
        # hold cached file data the kernel takes back the moment something needs the room, so free + inactive is
        # what can be handed out without swapping: the same thing Linux means by MemAvailable.
        v = _mach_numbers(4, 38, "host_statistics64")
        return (v[0] + v[2]) * os.sysconf("SC_PAGESIZE") / 1e9
    with open("/proc/meminfo", encoding="ascii") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1e6
    return 99.0


def _ram_snapshot_bytes() -> tuple[int | None, int | None]:
    """Return (available, total) physical memory without a new dependency.

    ``_ram_free_gb`` is intentionally a small telemetry helper.  Planning
    admission needs the unrounded values and the total size as well, so it can
    reserve an OS margin and divide the remaining headroom between the heavy
    jobs that are actually running.  A missing value is unknown, never zero.
    """
    try:
        if os.name == "nt":
            import ctypes

            class M(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

            value = M()
            value.dwLength = ctypes.sizeof(M)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(value)):
                return int(value.ullAvailPhys), int(value.ullTotalPhys)
            return None, None
        if sys.platform == "darwin":
            page = int(os.sysconf("SC_PAGESIZE"))
            total = int(os.sysconf("SC_PHYS_PAGES")) * page
            # Keep the same reclaimable-memory definition as _ram_free_gb.
            values = _mach_numbers(4, 38, "host_statistics64")
            return int(values[0] + values[2]) * page, total
        available = total = None
        with open("/proc/meminfo", encoding="ascii") as handle:
            for line in handle:
                name, _, raw = line.partition(":")
                if name not in {"MemAvailable", "MemTotal"}:
                    continue
                value = int(raw.strip().split()[0]) * 1024
                if name == "MemAvailable":
                    available = value
                else:
                    total = value
        return available, total
    except (AttributeError, OSError, ValueError, TypeError):
        return None, None


def memory_snapshot() -> dict:
    """Return physical-memory telemetry used by bounded planners.

    The values describe the machine, not a fictional per-process allowance.
    In particular, resident ASR/VAD/model allocations remain part of the
    process baseline and are not charged to a planner's additional budget.
    """
    available, total = _ram_snapshot_bytes()
    with _lock:
        active = max(0, int(_active_resource_slots))
    reserve = max(0, int(MIN_FREE_RAM_GB * 1_000_000_000))
    if total:
        reserve = max(reserve, int(total * 0.05))
    return {"available_bytes": available, "total_bytes": total,
            "safe_reserve_bytes": reserve, "active_heavy_jobs": active,
            "concurrency_provenance": "load.resource_scope.active_slots"}


def planner_memory_limits(baseline_private_bytes: int | None, requested_bytes: int) -> dict:
    """Calculate an additional planner budget from current machine headroom.

    ``baseline_private_bytes`` is deliberately added back to the process
    guard.  This prevents a model-loaded worker from failing before planning
    starts merely because its normal resident footprint exceeds the old fixed
    1.5 GiB process limit.  The additional limit is still bounded by the
    configured solver ceiling, the OS reserve, and the number of active heavy
    jobs, so this does not disable OOM protection.
    """
    snapshot = memory_snapshot()
    requested = max(1, int(requested_bytes or 1))
    available = snapshot.get("available_bytes")
    reserve = int(snapshot.get("safe_reserve_bytes") or 0)
    active = max(1, int(snapshot.get("active_heavy_jobs") or 0))
    if available is None:
        extra = requested
        status = "NOT_MEASURED"
    else:
        free_for_planner = max(0, int(available) - reserve)
        extra = min(requested, free_for_planner // active)
        status = "MEASURED"
    baseline = int(baseline_private_bytes) if baseline_private_bytes is not None else None
    absolute = (baseline + extra) if baseline is not None else None
    return {**snapshot, "status": status, "requested_bytes": requested,
            "planner_additional_memory_budget_bytes": int(extra),
            "absolute_process_memory_limit_bytes": absolute,
            "baseline_private_bytes": baseline}


def _watch():
    try:
        last = _cpu_times()
    except Exception:  # noqa: BLE001 - a system whose processor we cannot measure (a Mac): leave that out, keep the rest
        last = None
    while True:
        time.sleep(1)
        if last is not None:
            try:
                now = _cpu_times()
                used, total = now[0] - last[0], now[1] - last[1]
                last = now
                if total > 0:
                    # smoothed over a few seconds, so one short spike neither holds people up nor lets too much in
                    _state["cpu"] = 0.55 * _state["cpu"] + 0.45 * (100.0 * used / total)
            except Exception:  # noqa: BLE001
                pass
        try:
            _state["ram_free"] = _ram_free_gb()
        except Exception:  # noqa: BLE001
            pass
        try:
            if time.time() - _state["at"] > 15:
                _state["disk_free"] = shutil.disk_usage(config.DATA_DIR).free / 1e9
                _state["at"] = time.time()
        except Exception:  # noqa: BLE001
            pass


def start():
    global _started
    with _lock:
        if not _started:
            _started = True
            threading.Thread(target=_watch, daemon=True, name="load").start()


def busy() -> bool:
    """True while the machine is close to full: nothing extra should start right now."""
    if _force is not None:
        return _force
    start()
    return _state["cpu"] >= BUSY_CPU or _state["ram_free"] < MIN_FREE_RAM_GB


def disk_full() -> bool:
    start()
    return _state["disk_free"] < MIN_FREE_DISK_GB


def state() -> dict:
    start()
    return {"cpu": round(_state["cpu"]), "ram_free_gb": round(_state["ram_free"], 1), "disk_free_gb": round(_state["disk_free"], 1),
            "busy": busy(), "busy_cpu": BUSY_CPU}


@contextmanager
def resource_scope(cancel=None, poll_seconds: float = 1.0):
    """Reserve one shared heavy-work slot after the machine has room.

    The ordinary video queue and Cinematic used to make independent admission
    decisions.  This scope is the single reservation point for both workers;
    ``load.busy`` remains the telemetry policy and ASR keeps its model-local
    pool.  A cancelled queued item leaves without loading a model or starting
    FFmpeg.
    """
    acquired = False
    global _active_resource_slots
    try:
        while busy():
            if cancel and cancel():
                yield False
                return
            time.sleep(max(0.05, float(poll_seconds)))
        while not _resource_slots.acquire(timeout=max(0.05, float(poll_seconds))):
            if cancel and cancel():
                yield False
                return
        acquired = True
        with _lock:
            _active_resource_slots += 1
        yield True
    finally:
        if acquired:
            with _lock:
                _active_resource_slots = max(0, _active_resource_slots - 1)
            _resource_slots.release()
