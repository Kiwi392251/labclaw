"""Shared execution data structures, artifact collection, and failure classification."""

from __future__ import annotations

import hashlib
import json
import math
import mimetypes
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from labclaw.db.repository import Repository

FIGURE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".svg"}
TABLE_EXTENSIONS = {".csv", ".tsv"}

_IMPORT_TO_PYPI: dict[str, str] = {
    "PIL": "pillow",
    "sklearn": "scikit-learn",
    "cv2": "opencv-python",
    "yaml": "pyyaml",
    "bs4": "beautifulsoup4",
    "dateutil": "python-dateutil",
}

_EXCEPTION_LINE_RE = re.compile(
    r"^(?:[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Warning|Exit|Interrupt)|SyntaxError|IndentationError|TabError|AssertionError|SystemExit)\b.*$"
)
_SCRIPT_LINE_RE = re.compile(r'File\s+"([^"]*script\.py)",\s+line\s+(\d+)')
_ANY_FILE_LINE_RE = re.compile(r'File\s+"([^"]+)",\s+line\s+(\d+)')
_MISSING_MODULE_RE = re.compile(r"No module named ['\"]([^'\"]+)['\"]")


@dataclass
class ErrorDiagnostic:
    """Structured diagnostic extracted deterministically from experiment stderr/stdout and script."""

    headline: str | None = None
    failing_line: int | None = None
    code_context: str = ""
    missing_module: str | None = None
    suggested_package: str | None = None
    traceback_excerpt: str = ""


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
    error_headline: str | None = None
    failing_line: int | None = None
    code_context: str = ""
    missing_module: str | None = None
    suggested_package: str | None = None


def _render_source_context(script_path: Path | None, line_no: int | None, *, radius: int = 4) -> str:
    if script_path is None or line_no is None or line_no < 1 or not script_path.is_file():
        return ""
    try:
        lines = script_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    if not lines:
        return ""
    start = max(1, line_no - radius)
    end = min(len(lines), line_no + radius)
    out: list[str] = []
    for idx in range(start, end + 1):
        marker = ">>>" if idx == line_no else "   "
        out.append(f"{marker} {idx:4d}: {lines[idx - 1]}")
    return "\n".join(out)


def extract_error_diagnostic(
    *,
    stderr: str,
    stdout: str = "",
    script_path: Path | None = None,
    repo_root: Path | None = None,
) -> ErrorDiagnostic:
    """Parse Python tracebacks/syntax errors and surrounding script lines without LLM calls."""
    err_text = stderr.strip()
    out_text = stdout.strip()
    primary = err_text if err_text else out_text
    if not primary:
        return ErrorDiagnostic()

    # Locate the most relevant traceback / SyntaxError block
    tb_excerpt = ""
    tb_idx = primary.rfind("Traceback (most recent call last):")
    if tb_idx != -1:
        tb_excerpt = primary[tb_idx:].strip()
    else:
        # Handle SyntaxError / IndentationError which omit the "Traceback" header
        file_matches = list(_SCRIPT_LINE_RE.finditer(primary)) or list(_ANY_FILE_LINE_RE.finditer(primary))
        tb_excerpt = primary[file_matches[-1].start() :].strip() if file_matches else primary[-4000:]
    if len(tb_excerpt) > 4000:
        tb_excerpt = tb_excerpt[-4000:]

    # Extract final meaningful exception headline (ignoring caret/tilde decoration lines)
    headline: str | None = None
    non_empty = [
        ln.strip()
        for ln in tb_excerpt.splitlines()
        if ln.strip() and not set(ln.strip()).issubset({"^", "~", "-", "="})
    ]
    for ln in reversed(non_empty):
        if _EXCEPTION_LINE_RE.match(ln):
            headline = ln
            break
    if headline is None and non_empty:
        # Fallback: scan full combined output for an exception line before settling on last line
        combined_lines = [
            ln.strip()
            for ln in f"{err_text}\n{out_text}".splitlines()
            if ln.strip() and not set(ln.strip()).issubset({"^", "~"})
        ]
        for ln in reversed(combined_lines):
            if _EXCEPTION_LINE_RE.match(ln):
                headline = ln
                break
        if headline is None:
            headline = non_empty[-1]

    # Prefer the deepest frame inside `script.py` or inside `repo_root`
    script_matches = list(_SCRIPT_LINE_RE.finditer(primary))
    failing_line: int | None = None
    resolved_source: Path | None = script_path
    if script_matches:
        failing_line = int(script_matches[-1].group(2))
    else:
        any_matches = list(_ANY_FILE_LINE_RE.finditer(primary))
        for m in reversed(any_matches):
            raw_fpath = m.group(1)
            line_num = int(m.group(2))
            if script_path is not None and Path(raw_fpath).name == script_path.name:
                failing_line = line_num
                resolved_source = script_path
                break
            if repo_root is not None:
                cand_path = Path(raw_fpath)
                if not cand_path.is_absolute():
                    cand_path = (repo_root / cand_path).resolve()
                else:
                    cand_path = cand_path.resolve()
                try:
                    cand_path.relative_to(repo_root.resolve())
                    if cand_path.is_file():
                        failing_line = line_num
                        resolved_source = cand_path
                        break
                except ValueError:
                    continue

    # Detect missing Python module & map common import names to PyPI package names
    missing_module: str | None = None
    suggested_package: str | None = None
    mod_match = _MISSING_MODULE_RE.search(f"{err_text}\n{out_text}")
    if mod_match:
        missing_module = mod_match.group(1)
        top_mod = missing_module.split(".", 1)[0]
        suggested_package = _IMPORT_TO_PYPI.get(top_mod, top_mod)

    code_context = _render_source_context(resolved_source, failing_line)
    return ErrorDiagnostic(
        headline=headline[:300] if headline else None,
        failing_line=failing_line,
        code_context=code_context,
        missing_module=missing_module,
        suggested_package=suggested_package,
        traceback_excerpt=tb_excerpt,
    )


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
    diagnostic: ErrorDiagnostic | None = None,
) -> tuple[str, str]:
    """Classify an experiment failure into a structured category + specific root cause hint."""
    diag = diagnostic or extract_error_diagnostic(stderr=stderr, stdout=stdout)
    combined = f"{stderr}\n{stdout}"
    lower = combined.lower()
    loc = f" at script.py:{diag.failing_line}" if diag.failing_line is not None else ""

    if timed_out or exit_code == 124 or any(kw in lower for kw in ("timed out", "timeout", "超时")):
        return "timeout", "Experiment exceeded configured timeout limit."
    if exit_code == 137 or any(
        kw in lower
        for kw in (
            "out of memory",
            "cuda out of memory",
            "oom",
            "显存不足",
            "显存爆炸",
            "显存溢出",
            "内存溢出",
        )
    ):
        detail = f": {diag.headline}{loc}" if diag.headline else ""
        return "oom", f"Memory/VRAM exhaustion (OOM / SIGKILL){detail}."
    if "modulenotfounderror" in lower or "importerror" in lower or "command not found" in lower:
        if diag.missing_module:
            pkg_hint = (
                f"; install '{diag.suggested_package}'"
                if diag.suggested_package and diag.suggested_package != diag.missing_module
                else ""
            )
            return (
                "env_error",
                f"Missing Python module '{diag.missing_module}'{loc} ({diag.headline or 'ImportError'}{pkg_hint}).",
            )
        detail = f": {diag.headline}{loc}" if diag.headline else ""
        return "env_error", f"Missing Python dependency or command in execution environment{detail}."
    if (metrics and has_nan_or_inf(metrics)) or any(
        kw in lower
        for kw in ("loss=nan", "loss: nan", "loss is nan", "diverged", "loss exploded", "梯度爆炸", "不收敛")
    ):
        return "diverged", "Experiment metrics contain NaN or Inf (training/numerical divergence)."
    if diag.headline:
        return "code_error", f"{diag.headline} ({f'script.py:{diag.failing_line}, ' if diag.failing_line else ''}exit_code={exit_code})"
    return "code_error", f"Process exited with non-zero status {exit_code} (no stderr/stdout captured)."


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
