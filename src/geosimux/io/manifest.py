"""Run manifest: everything needed to reproduce a run, written as ``manifest.json``."""

from __future__ import annotations

import datetime as _dt
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from geosimux.core.provenance import (
    collect_versions,
    git_commit,
    platform_summary,
    sha256_of_file,
    sha256_of_mapping,
)


def build_manifest(
    *,
    case_path: str | Path | None,
    config: Mapping[str, Any],
    material_paths: Mapping[str, str | Path] | None = None,
    extra: Mapping[str, Any] | None = None,
    include_fenicsx: bool = False,
) -> dict[str, Any]:
    """Assemble the manifest dictionary (no I/O)."""
    now = _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    config_hash = sha256_of_mapping(config)
    manifest: dict[str, Any] = {
        "manifest_version": 1,
        "created_utc": now,
        "run_id": f"{now.replace(':', '').replace('-', '')}_{config_hash[:10]}",
        "case_path": str(case_path) if case_path else None,
        "case_file_sha256": sha256_of_file(case_path) if case_path else None,
        "config_sha256": config_hash,
        "materials": {
            region: {"path": str(p), "sha256": sha256_of_file(p)}
            for region, p in (material_paths or {}).items()
        },
        "git_commit": git_commit(Path(case_path).parent if case_path else "."),
        "versions": collect_versions(include_fenicsx=include_fenicsx),
        "platform": platform_summary(),
    }
    if extra:
        manifest["extra"] = dict(extra)
    return manifest


def write_manifest(path: str | Path, manifest: Mapping[str, Any]) -> None:
    Path(path).write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=str), encoding="utf-8"
    )
