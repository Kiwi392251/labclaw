"""Shared execution data structures, artifact collection, and failure classification."""

from __future__ import annotations

import hashlib
import json
import math
import mimetypes
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from labclaw.db.repository import Repository

FIGURE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".svg"}
TABLE_EXTENSIONS = {".csv", ".tsv"}


@dataclass
class ExecutionResult:
    """Normalized outcome from local or remote SSH experiment execution."""

    exp_id: str
    status: str  # completed | failed | timeout
    exit_code: int
    workdir: str
    stdout: str = ""
    stderr: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)
    artifact_ids: list[str] = field(default_factory=list)
    figure_paths: list[str] = field(default_factory=list)
    failure_id: str | None = None
    failure_category: str | None = None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_metrics_json(exp_dir: Path) -> dict[str, Any]:
    metrics_file = exp_dir / "metrics.json"
    if not metrics_file.is_file():
        return {}
    try:
        data = json.loads(metrics_file.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {"value": data}
    except Exception:
        return {}


def has_nan_or_inf(obj: Any) -> bool:
    if isinstance(obj, float):
        return math.isnan(obj) or math.isinf(obj)
    if isinstance(obj, str):
        return obj.strip().lower() in {"nan", "inf", "-inf", "infinity"}
    if isinstance(obj, dict):
        return any(has_nan_or_inf(v) for v in obj.values())
    if isinstance(obj, list):
        return any(has_nan_or_inf(v) for v in obj)
    return False


def classify_failure(
    *,
    exit_code: int,
    stderr: str,
    stdout: str = "",
    timed_out: bool = False,
    metrics: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Classify an experiment failure into a structured category + root cause hint."""
    combined = f"{stderr}\n{stdout}"
    lower = combined.lower()
    if timed_out or exit_code == 124:
        return "timeout", "Experiment exceeded configured timeout limit."
    if exit_code == 137 or "out of memory" in lower or "cuda out of memory" in lower or "oom" in lower:
        return "oom", "Process terminated due to memory/VRAM exhaustion (OOM / SIGKILL)."
    if "modulenotfounderror" in lower or "importerror" in lower or "command not found" in lower:
        return "env_error", "Missing Python dependency or command in execution environment."
    if metrics and has_nan_or_inf(metrics):
        return "diverged", "Experiment metrics contain NaN or Inf (training/numerical divergence)."
    return "code_error", f"Process exited with non-zero status {exit_code}."


def collect_and_register_artifacts(
    *,
    repo: Repository,
    workspace_root: Path,
    exp_dir: Path,
    run_id: str,
    exp_id: str,
    title: str,
) -> tuple[list[str], list[str]]:
    """Scan an experiment directory for figures, tables, scripts, and logs and register in SQLite."""
    artifact_ids: list[str] = []
    figure_paths: list[str] = []
    seen_paths: set[str] = set()

    candidates: list[Path] = []
    for p in sorted(exp_dir.rglob("*")):
        if not p.is_file():
            continue
        if p.name.startswith("_labclaw"):
            continue
        candidates.append(p)

    for path in candidates:
        rel = str(path.resolve().relative_to(workspace_root.resolve()))
        if rel in seen_paths:
            continue
        seen_paths.add(rel)

        suffix = path.suffix.lower()
        if suffix in FIGURE_EXTENSIONS:
            kind = "figure"
            caption = f"{title} — {path.stem.replace('_', ' ')}"
            figure_paths.append(rel)
        elif suffix in TABLE_EXTENSIONS:
            kind = "table"
            caption = f"{title} — {path.name}"
        elif path.name == "script.py":
            kind = "script"
            caption = f"Experiment script for {title}"
        elif path.name in {"stdout.log", "stderr.log"}:
            kind = "log"
            caption = f"{path.name} for {exp_id}"
        else:
            continue

        mime, _ = mimetypes.guess_type(str(path))
        art = repo.add_artifact(
            run_id=run_id,
            exp_id=exp_id,
            kind=kind,
            path=rel,
            sha256=sha256_file(path),
            caption=caption,
            mime_type=mime or "application/octet-stream",
        )
        artifact_ids.append(art["artifact_id"])

    return artifact_ids, figure_paths
