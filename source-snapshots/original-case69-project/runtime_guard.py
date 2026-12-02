from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Iterable, Mapping


FORBIDDEN_OLD_ROOTS = (
    Path(r"E:\Codex\q1_v3_5_case69_personalized_debug_20260716"),
    Path(r"E:\Codex\q1_v3_5_case69_dynamic_actor_code_20260731"),
    Path(r"E:\Codex\q1_v3_5_case69_dynamic_actor_runs_20260731"),
)


def _resolved(path: str | Path) -> Path:
    return Path(path).expanduser().resolve(strict=False)


def _within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def assert_no_reparse_points(root: str | Path) -> None:
    selected = _resolved(root)
    for path in [selected, *selected.rglob("*")]:
        if path.is_symlink():
            raise RuntimeError(f"symlink is forbidden: {path}")
        try:
            if os.path.isjunction(path):
                raise RuntimeError(f"junction is forbidden: {path}")
        except AttributeError:
            pass


def assert_runtime_paths(
    *,
    revision_root: str | Path,
    source_root: str | Path,
    entry_script: str | Path,
    pythonpath: Iterable[str | Path],
    module_files: Mapping[str, str | Path] | None = None,
) -> dict[str, object]:
    revision = _resolved(revision_root)
    source = _resolved(source_root)
    forbidden_roots = [_resolved(path) for path in FORBIDDEN_OLD_ROOTS]
    paths = {
        "revision_root": revision,
        "source_root": source,
        "entry_script": _resolved(entry_script),
    }
    for index, value in enumerate(pythonpath):
        paths[f"pythonpath[{index}]"] = _resolved(value)
    for name, value in (module_files or {}).items():
        paths[f"module:{name}"] = _resolved(value)

    for label, path in paths.items():
        if any(_within(path, root) for root in forbidden_roots):
            raise RuntimeError(
                f"{label} resolves under forbidden old root: {path}"
            )
        if not _within(path, revision):
            raise RuntimeError(f"{label} resolves outside revision: {path}")
    assert_no_reparse_points(revision)
    return {
        "status": "ok",
        "revision_root": str(revision),
        "source_root": str(source),
        "entry_script": str(paths["entry_script"]),
        "pythonpath": [
            str(paths[f"pythonpath[{index}]"])
            for index, _ in enumerate(pythonpath)
        ],
        "module_files": {
            name: str(paths[f"module:{name}"])
            for name in (module_files or {})
        },
    }


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def revision_source_identity(revision_root: str | Path) -> dict[str, object]:
    revision = _resolved(revision_root)
    included_roots = [
        revision / "source",
        revision / "protocols",
    ]
    included_files = [
        revision / "dynamic_actor_federation.py",
        revision / "dynamic_actor_optimizer.py",
        revision / "dynamic_actor_runtime.py",
        revision / "dynamic_actor_window.py",
        revision / "runtime_guard.py",
    ]
    rows = []
    for root in included_roots:
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            if "__pycache__" in path.parts or path.suffix == ".pyc":
                continue
            if path.name.endswith(".sha256"):
                continue
            rows.append(
                {
                    "path": path.relative_to(revision).as_posix(),
                    "bytes": path.stat().st_size,
                    "sha256": file_sha256(path),
                }
            )
    for path in included_files:
        rows.append(
            {
                "path": path.relative_to(revision).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": file_sha256(path),
            }
        )
    rows.sort(key=lambda row: row["path"])
    digest = hashlib.sha256()
    for row in rows:
        digest.update(row["path"].encode("utf-8"))
        digest.update(b"\0")
        digest.update(row["sha256"].encode("ascii"))
        digest.update(b"\n")
    return {
        "schema_version": 1,
        "revision_root": str(revision),
        "file_count": len(rows),
        "files": rows,
        "code_sha256": digest.hexdigest(),
    }
