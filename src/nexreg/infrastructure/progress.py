from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
import os
import sys
import threading
import time


def _enabled() -> bool:
    return os.environ.get("NEXREG_PROGRESS", "1").strip().lower() not in {"0", "false", "no", "off"}


def format_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def progress(message: str, *, tag: str = "NEX-REG") -> None:
    """Print one concise, timestamped progress line.

    Set NEXREG_PROGRESS=0 to suppress progress messages without changing the
    scientific configuration or the detailed files written under outputs/.
    """
    if not _enabled():
        return
    stamp = datetime.now().strftime("%H:%M:%S")
    line = f"[{stamp}] [{tag}] {message}"
    # Windows PowerShell often exposes cp1252 rather than UTF-8. Progress
    # output must never abort a scientific run because of a display glyph.
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    try:
        safe = line.encode(encoding, errors="replace").decode(encoding, errors="replace")
    except LookupError:
        safe = line.encode("ascii", errors="replace").decode("ascii")
    print(safe, flush=True)


@contextmanager
def heartbeat(label: str, *, every_seconds: float = 60.0, tag: str = "NEX-REG"):
    """Emit a low-frequency heartbeat while a long operation is running."""
    if not _enabled() or every_seconds <= 0:
        yield
        return

    started = time.perf_counter()
    stop = threading.Event()

    def _beat() -> None:
        # Do not print immediately: callers already emit a START line.
        while not stop.wait(every_seconds):
            elapsed = format_duration(time.perf_counter() - started)
            progress(f"{label} | still running | elapsed {elapsed}", tag=tag)

    thread = threading.Thread(target=_beat, name="nexreg-progress", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=0.2)
