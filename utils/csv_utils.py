"""Small CSV helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable

import pandas as pd


def append_row_csv(path: str | Path, row: Dict) -> None:
    """Append one row to a CSV, creating parent folders and headers as needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    row_df = pd.DataFrame([row])
    if not path.exists() or path.stat().st_size == 0:
        row_df.to_csv(path, index=False)
        return

    try:
        existing = pd.read_csv(path)
    except Exception:
        # Preserve the broken file for auditability and start a clean CSV.
        backup = path.with_suffix(path.suffix + ".bak")
        counter = 1
        while backup.exists():
            backup = path.with_suffix(path.suffix + f".bak{counter}")
            counter += 1
        path.rename(backup)
        row_df.to_csv(path, index=False)
        return

    if list(existing.columns) == list(row_df.columns):
        row_df.to_csv(path, mode="a", header=False, index=False)
        return

    combined = pd.concat([existing, row_df], ignore_index=True, sort=False)
    combined.to_csv(path, index=False)


def write_rows_csv(path: str | Path, rows: Iterable[Dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(list(rows)).to_csv(path, index=False)
