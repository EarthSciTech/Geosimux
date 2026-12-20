"""Per-step solver diagnostics as JSON Lines (one object per accepted or rejected step)."""

from __future__ import annotations

import json
from pathlib import Path
from types import TracebackType
from typing import Any


class DiagnosticsWriter:
    """Append-only JSONL writer; use as a context manager."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._handle = open(self.path, "w", encoding="utf-8")  # noqa: SIM115 - closed in close()

    def write(self, **record: Any) -> None:
        self._handle.write(json.dumps(record, default=float, sort_keys=True) + "\n")

    def close(self) -> None:
        self._handle.close()

    def __enter__(self) -> DiagnosticsWriter:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


def read_diagnostics(path: str | Path) -> list[dict[str, Any]]:
    """Read a diagnostics file back into a list of records."""
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
