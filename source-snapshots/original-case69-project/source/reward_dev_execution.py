"""Frozen code-identity checks for the Reward development workflow."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Mapping

from runtime_guard import revision_source_identity


EXECUTION_FILES = (
    "runners/reward_dev_matrix.py",
    "runners/calibrate_reward_dev.py",
    "runners/evaluate_reward_dev.py",
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def reward_execution_identity(root: str | Path) -> dict[str, Any]:
    root = Path(root).resolve()
    rows = []
    digest = hashlib.sha256()
    for relative in EXECUTION_FILES:
        path = root / relative
        file_digest = _sha256_file(path)
        rows.append({
            "path": relative,
            "bytes": path.stat().st_size,
            "sha256": file_digest,
        })
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_digest.encode("ascii"))
        digest.update(b"\n")
    return {
        "schema_version": 1,
        "files": rows,
        "sha256": digest.hexdigest(),
    }


def assert_reward_manifest_identity(
    root: str | Path, manifest: Mapping[str, Any]
) -> None:
    source = revision_source_identity(root)
    if source["code_sha256"] != manifest.get("code_sha256"):
        raise RuntimeError("current source identity differs from the prepared manifest")
    execution = reward_execution_identity(root)
    expected = manifest.get("execution_identity")
    if not isinstance(expected, Mapping) or execution["sha256"] != expected.get("sha256"):
        raise RuntimeError("current Reward execution scripts differ from the prepared manifest")
