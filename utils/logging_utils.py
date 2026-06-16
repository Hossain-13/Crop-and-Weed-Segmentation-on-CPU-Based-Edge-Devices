"""History logging helpers used by all benchmark scripts."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
HISTORY_FILE = PROJECT_ROOT / "history.txt"


def append_history(message: str) -> None:
    """Append a timestamped message to history.txt."""
    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().isoformat(timespec="seconds")
    with HISTORY_FILE.open("a", encoding="utf-8") as f:
        f.write(f"[{timestamp}] {message.rstrip()}\n")


def log_script_start(script_name: str, args) -> None:
    append_history(f"{script_name} started with arguments: {vars(args)}")


def log_script_error(script_name: str, error: Exception) -> None:
    append_history(f"{script_name} error: {type(error).__name__}: {error}")

