"""Evidence-first read-only scanner for arbitrary existing research directories (zero init required)."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from PIL import Image
from pypdf import PdfReader

from labclaw.config import WorkspacePaths, load_config
from labclaw.db import Database, Repository
from labclaw.executors.base import classify_failure, extract_error_diagnostic, has_nan_or_inf
from labclaw.literature.arxiv import ArxivClient
from labclaw.literature.citation_guard import parse_bibtex_entries
from labclaw.literature.models import (
    VERIFIED_STATUSES,
    PaperCandidate,
    make_paper_id,
    normalize_arxiv_id,
    normalize_doi,
)
from labclaw.literature.openalex import OpenAlexClient
from labclaw.literature.verifier import PaperVerifier
from labclaw.ppt.aggregator import (
    SUPPORTED_PPTX_IMAGE_EXTS,
    CodeChangeEvidence,
    ExperimentEvidence,
    FailureEvidence,
    FigureEvidence,
    PaperEvidence,
    WeeklyEvidenceBundle,
    aggregate_weekly_evidence,
)

_SKIP_DIRS = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "env",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".labclaw",
    "site-packages",
    "dist",
    "build",
    ".tox",
    ".idea",
    ".vscode",
}

_METRIC_JSON_NAMES = {
    "metrics.json",
    "results.json",
    "summary.json",
    "eval_results.json",
    "eval.json",
    "wandb-summary.json",
    "scores.json",
}

_METRIC_NAME_HINTS = (
    "metric",
    "result",
    "eval",
    "bench",
    "ablation",
    "score",
    "summary",
    "loss",
    "history",
)

_IGNORE_IMAGE_HINTS = ("favicon", "icon", "logo", "badge", "avatar", "sprite", "banner")
_PREFERRED_IMAGE_DIRS = ("artifact", "figure", "fig", "plot", "chart", "run", "exp", "result", "output", "eval")

_LOG_ERROR_RE = re.compile(
    r"(Traceback \(most recent call last\):|CUDA out of memory|OutOfMemoryError|"
    r"ModuleNotFoundError:|ImportError:|SyntaxError:|IndentationError:|"
    r"RuntimeError:|ValueError:|KeyError:|ZeroDivisionError:|AssertionError:|"
    r"TypeError:|IndexError:|SIGKILL|SIGSEGV|OOM killer|"
    r"\b(?:out of memory|oom|cuda error|nccl error|segmentation fault|bus error|"
    r"loss\s*[:=]\s*(?:nan|inf)|grad(?:_norm|ient)?\s*[:=]\s*(?:nan|inf)|"
    r"diverged|loss exploded|exit(?:ed)?(?:\s+with)?\s+code\s+[1-9]\d*|"
    r"timed?\s*out|failed to (?:converge|allocate|load|connect|run|train))\b|"
    r"显存不足|显存爆炸|显存溢出|梯度爆炸|不收敛|跑崩|训练崩溃|运行失败|报错[：:])",
    re.IGNORECASE,
)

_NOTE_FILE_HINTS = (
    "note",
    "log",
    "fail",
    "err",
    "debug",
    "issue",
    "exp",
    "run",
    "retro",
    "diary",
    "journal",
    "record",
    "report",
    "实验",
    "记录",
    "复盘",
    "日志",
    "失败",
    "踩坑",
)
_EXCLUDED_NOTE_NAMES = {
    "readme.md",
    "changelog.md",
    "license",
    "license.md",
    "license.txt",
    "notice",
    "skill.md",
    "digest.md",
    "contributing.md",
    "code_of_conduct.md",
}
_FREE_TEXT_FAILURE_RE = re.compile(
    r"(?:实验失败|跑崩了?|训练崩溃|显存(?:不足|爆炸|溢出)|内存溢出|梯度爆炸|不收敛|"
    r"踩坑[：:]?|失败原因[：:]?|报错[：:]|运行失败|"
    r"\b(?:oom|cuda out of memory|out of memory|nan\s+loss|loss\s*[:=]\s*nan|"
    r"diverged|crashed|crash(?:ed)?|failed(?:\s+to|\s+with|\s*:)|"
    r"timed?\s*out|segmentation fault|root cause\s*:)\b)",
    re.IGNORECASE,
)

_PDF_DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s\],;)\"'<>]+)", re.IGNORECASE)
_PDF_ARXIV_RE = re.compile(r"\barXiv:\s*(\d{4}\.\d{4,5}(?:v\d+)?)\b", re.IGNORECASE)


def _short_id(prefix: str, seed: str) -> str:
    return f"{prefix}_{hashlib.sha1(seed.encode('utf-8')).hexdigest()[:8]}"


def _iso_from_mtime(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _try_parse_number(raw: Any) -> int | float | str | bool | None:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)):
        return raw
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return None
        if s.lower() in {"nan", "inf", "-inf", "infinity"}:
            return s
        try:
            if "." in s or "e" in s.lower():
                return float(s)
            return int(s)
        except ValueError:
            return s[:48]
    return None


def _flatten_metrics(data: Any, *, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    if isinstance(data, dict):
        for k, v in data.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, (int, float, bool)):
                out[key] = v
            elif isinstance(v, str) and len(v.strip()) <= 48:
                parsed = _try_parse_number(v)
                if parsed is not None:
                    out[key] = parsed
            elif isinstance(v, dict) and not prefix:
                nested = _flatten_metrics(v, prefix=key)
                out.update(nested)
    return dict(list(out.items())[:12])


def _read_csv_metrics(path: Path) -> dict[str, Any]:
    """Extract scalar metrics from the final row (plus best numeric values) of a small CSV/TSV."""
    delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
    try:
        with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh, delimiter=delimiter)
            rows = [r for _, r in zip(range(500), reader, strict=False) if r]
    except (OSError, csv.Error):
        return {}
    if not rows:
        return {}
    last_row = rows[-1]
    out: dict[str, Any] = {}
    for col, val in last_row.items():
        if not col:
            continue
        parsed = _try_parse_number(val)
        if parsed is not None:
            out[col.strip()] = parsed
    return dict(list(out.items())[:8])


def _scan_git_activity(project_dir: Path, *, days: int) -> tuple[list[CodeChangeEvidence], str]:
    """Inspect recent git commits and changed files in a strictly read-only manner."""
    try:
        head_proc = subprocess.run(
            ["git", "-C", str(project_dir), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if head_proc.returncode != 0:
            return [], ""
        head_commit = head_proc.stdout.strip()
        log_proc = subprocess.run(
            [
                "git",
                "-C",
                str(project_dir),
                "log",
                f"--since={max(1, days)} days ago",
                "--no-merges",
                "-n",
                "18",
                "--date=short",
                "--pretty=format:===LABCLAW_COMMIT===%n%h%x1f%ad%x1f%an%x1f%s",
                "--numstat",
            ],
            capture_output=True,
            text=True,
            timeout=8,
        )
    except (OSError, subprocess.SubprocessError):
        return [], ""

    if log_proc.returncode != 0 or not log_proc.stdout.strip():
        return [], head_commit

    changes: list[CodeChangeEvidence] = []
    blocks = log_proc.stdout.split("===LABCLAW_COMMIT===")
    for block in blocks:
        lines = [ln for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        parts = lines[0].split("\x1f")
        if len(parts) < 4:
            continue
        commit_hash, dt, author, msg = parts[0].strip(), parts[1].strip(), parts[2].strip(), parts[3].strip()
        files: list[str] = []
        ins_total = 0
        del_total = 0
        for stat_line in lines[1:]:
            cols = stat_line.split("\t")
            if len(cols) >= 3:
                if cols[0].isdigit():
                    ins_total += int(cols[0])
                if cols[1].isdigit():
                    del_total += int(cols[1])
                files.append(cols[2].strip())
        changes.append(
            CodeChangeEvidence(
                commit_hash=commit_hash,
                date=dt,
                author=author,
                message=msg,
                files_changed=files[:12],
                insertions=ins_total,
                deletions=del_total,
            )
        )
    return changes, head_commit


def _iter_project_files(project_dir: Path, *, max_files: int = 4000) -> list[Path]:
    collected: list[Path] = []
    for root, dirs, files in os.walk(project_dir):
        dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS and not d.startswith(".git"))
        for fname in sorted(files):
            collected.append(Path(root) / fname)
            if len(collected) >= max_files:
                return collected
    return collected


def _is_valid_figure(path: Path, rel_path: str) -> bool:
    if path.suffix.lower() not in SUPPORTED_PPTX_IMAGE_EXTS:
        return False
    lower_name = path.stem.lower()
    lower_rel = rel_path.lower()
    in_preferred = any(h in lower_rel for h in _PREFERRED_IMAGE_DIRS)
    if not in_preferred and any(h in lower_name for h in _IGNORE_IMAGE_HINTS):
        return False
    try:
        with Image.open(path) as img:
            w, h = img.size
        return w >= 160 and h >= 120
    except Exception:
        return False


def _extract_pdf_identifiers(pdf_path: Path) -> tuple[str, str | None, str | None]:
    """Extract (title_guess, doi, arxiv_id) from first two pages of a local PDF."""
    try:
        reader = PdfReader(str(pdf_path))
        meta_title = ""
        if reader.metadata and reader.metadata.title:
            meta_title = str(reader.metadata.title).strip()
        pages_text = "\n".join(
            (page.extract_text() or "") for page in reader.pages[:2]
        )
    except Exception:
        return pdf_path.stem.replace("_", " ").replace("-", " "), None, None

    doi_m = _PDF_DOI_RE.search(pages_text)
    ax_m = _PDF_ARXIV_RE.search(pages_text)
    doi = normalize_doi(doi_m.group(1)) if doi_m else None
    arxiv_id = normalize_arxiv_id(ax_m.group(1)) if ax_m else None
    title = meta_title or pdf_path.stem.replace("_", " ").replace("-", " ")
    return title, doi, arxiv_id


def _scan_local_literature(
    project_dir: Path,
    files: list[Path],
    *,
    verify_online: bool = True,
    verifier: PaperVerifier | None = None,
) -> tuple[list[PaperEvidence], list[PaperEvidence], list[FailureEvidence]]:
    """Scan local .bib and papers/*.pdf files, optionally verifying DOIs & retraction status live."""
    candidates: list[tuple[str, str, PaperCandidate, bool]] = []
    seen_keys: set[str] = set()

    bib_files = [f for f in files if f.suffix.lower() == ".bib"][:10]
    for bf in bib_files:
        rel = str(bf.relative_to(project_dir))
        raw = bf.read_text(encoding="utf-8", errors="replace")
        for entry in parse_bibtex_entries(raw):
            pid = str(entry["paper_id"])
            if pid in seen_keys:
                continue
            seen_keys.add(pid)
            hint_retracted = "retract" in (
                str(entry.get("venue") or "") + " " + str(entry.get("abstract") or "")
            ).lower()
            candidates.append(
                (
                    pid,
                    rel,
                    PaperCandidate(
                        title=str(entry.get("title") or pid),
                        authors=list(entry.get("authors") or []),
                        year=entry.get("year"),
                        venue=entry.get("venue"),
                        abstract=entry.get("abstract"),
                        doi=entry.get("doi"),
                        arxiv_id=entry.get("arxiv_id"),
                        is_retracted=hint_retracted,
                    ),
                    hint_retracted,
                )
            )

    pdf_files = [
        f
        for f in files
        if f.suffix.lower() == ".pdf"
        and any(seg in str(f.relative_to(project_dir)).lower() for seg in ("paper", "ref", "lit", "doc"))
    ][:12]
    for pf in pdf_files:
        rel = str(pf.relative_to(project_dir))
        title, doi, arxiv_id = _extract_pdf_identifiers(pf)
        if not doi and not arxiv_id:
            continue
        pid = make_paper_id([], None, title)
        if pid in seen_keys:
            pid = f"{pid}_{len(seen_keys)}"
        seen_keys.add(pid)
        candidates.append(
            (
                pid,
                rel,
                PaperCandidate(title=title, doi=doi, arxiv_id=arxiv_id),
                False,
            )
        )

    if not candidates:
        return [], [], []

    owned_verifier = False
    active_verifier = verifier
    oa_client: OpenAlexClient | None = None
    ax_client: ArxivClient | None = None
    if verify_online and active_verifier is None:
        oa_client = OpenAlexClient(retry_delay=0.5)
        ax_client = ArxivClient(retry_delay=1.0)
        active_verifier = PaperVerifier(openalex=oa_client, arxiv=ax_client)
        owned_verifier = True

    papers: list[PaperEvidence] = []
    retracted: list[PaperEvidence] = []
    cit_failures: list[FailureEvidence] = []

    try:
        for pid, rel, cand, hint_retracted in candidates[:25]:
            if verify_online and active_verifier is not None:
                ver = active_verifier.verify(cand)
                status = ver.status
                final_doi = ver.canonical_doi or cand.doi
                final_ax = ver.canonical_arxiv_id or cand.arxiv_id
                final_title = cand.title or ver.matched_title or pid
                detail = ver.detail
            else:
                status = "retracted" if hint_retracted else "local_unverified"
                final_doi = cand.doi
                final_ax = cand.arxiv_id
                final_title = cand.title
                detail = (
                    "Flagged as retracted in local bibliography."
                    if hint_retracted
                    else f"Loaded from local file {rel} (offline mode)."
                )

            ev = PaperEvidence(
                paper_id=pid,
                title=final_title,
                authors=cand.authors,
                year=cand.year,
                venue=cand.venue,
                doi=final_doi,
                arxiv_id=final_ax,
                verification_status=status,
                full_text_source="local_pdf" if rel.endswith(".pdf") else None,
                abstract_excerpt=str(cand.abstract or "")[:260],
                source_file=rel,
            )

            if status == "retracted":
                retracted.append(ev)
                cit_failures.append(
                    FailureEvidence(
                        failure_id=_short_id("fail", f"retracted:{pid}:{rel}"),
                        category="citation_error",
                        summary=f"RETRACTED paper blocked from citations: [{pid}] {final_title[:65]}",
                        root_cause=detail,
                        lesson_learned="Remove retracted citation from bibliography and replace with valid evidence.",
                        source_file=rel,
                    )
                )
            elif status in VERIFIED_STATUSES or (not verify_online and status == "local_unverified"):
                papers.append(ev)
            else:
                cit_failures.append(
                    FailureEvidence(
                        failure_id=_short_id("fail", f"unverified:{pid}:{rel}"),
                        category="citation_error",
                        summary=f"Unverified/mismatched citation in {rel}: [{pid}]",
                        root_cause=detail,
                        lesson_learned="Verify DOI/arXiv ID before citing in group meeting or manuscript.",
                        source_file=rel,
                    )
                )
    finally:
        if owned_verifier and active_verifier is not None:
            active_verifier.close()
        if oa_client is not None:
            oa_client.close()
        if ax_client is not None:
            ax_client.close()

    return papers, retracted, cit_failures


def scan_project_directory(
    project_dir: Path,
    *,
    days: int = 7,
    verify_online: bool = True,
    cite_style: Literal["apa7", "gbt7714", "ieee"] = "ieee",
    author: str = "",
    lab_name: str = "",
    project_name: str | None = None,
    verifier: PaperVerifier | None = None,
    now: datetime | None = None,
) -> WeeklyEvidenceBundle:
    """Scan any existing research project directory (git, metrics, figures, crash logs, .bib/PDFs)
    into a unified WeeklyEvidenceBundle. Automatically merges `.labclaw/state.db` if present.
    """
    root = project_dir.resolve()
    ref_now = now or datetime.now(UTC)
    since_dt = ref_now - timedelta(days=max(1, days))
    since_iso = since_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    until_iso = ref_now.strftime("%Y-%m-%dT%H:%M:%SZ")
    date_range = f"{since_dt.strftime('%Y-%m-%d')} ~ {ref_now.strftime('%Y-%m-%d')}"
    cutoff_ts = since_dt.timestamp()

    # 1) Start from existing SQLite workspace bundle if `.labclaw/state.db` exists
    base_bundle: WeeklyEvidenceBundle | None = None
    ws_paths = WorkspacePaths(root)
    if ws_paths.db_path.is_file() and ws_paths.config_path.is_file():
        cfg = load_config(root)
        with Database(ws_paths.db_path) as db:
            repo = Repository(db)
            base_bundle = aggregate_weekly_evidence(repo, ws_paths, cfg, days=days, now=ref_now)

    code_changes, head_commit = _scan_git_activity(root, days=days)
    all_files = _iter_project_files(root)

    # 2) Scan recent metric JSON / CSV files
    experiments: list[ExperimentEvidence] = list(base_bundle.experiments) if base_bundle else []
    known_exp_dirs = {
        str((root / e.source_file).parent) for e in experiments if e.source_file
    }
    known_exp_ids = {e.exp_id for e in experiments}
    exp_dir_to_id: dict[Path, str] = {}
    scanned_failures: list[FailureEvidence] = list(base_bundle.failures) if base_bundle else []

    for fpath in all_files:
        try:
            mtime = fpath.stat().st_mtime
            fsize = fpath.stat().st_size
        except OSError:
            continue
        if mtime < cutoff_ts or fsize == 0 or fsize > 2_000_000:
            continue
        rel = str(fpath.relative_to(root))
        fname_l = fpath.name.lower()
        is_metric_json = (
            fpath.suffix.lower() == ".json"
            and (fname_l in _METRIC_JSON_NAMES or any(h in fname_l for h in ("metric", "result", "eval", "score")))
            and fname_l not in {"package.json", "package-lock.json", "tsconfig.json"}
        )
        is_metric_csv = fpath.suffix.lower() in {".csv", ".tsv"} and any(
            h in fname_l for h in _METRIC_NAME_HINTS
        )
        if not (is_metric_json or is_metric_csv):
            continue

        metrics: dict[str, Any] = {}
        if is_metric_json:
            try:
                raw_json = json.loads(fpath.read_text(encoding="utf-8", errors="replace"))
                metrics = _flatten_metrics(raw_json)
            except (OSError, json.JSONDecodeError):
                continue
        else:
            metrics = _read_csv_metrics(fpath)

        if not metrics:
            continue
        if str(fpath.parent) in known_exp_dirs:
            continue

        eid = _short_id("exp", rel)
        if eid in known_exp_ids:
            continue
        known_exp_ids.add(eid)
        known_exp_dirs.add(str(fpath.parent))
        exp_dir_to_id[fpath.parent] = eid

        diverged = has_nan_or_inf(metrics)
        exp_title = fpath.parent.name if fpath.parent != root else fpath.stem
        exp_title = exp_title.replace("_", " ").replace("-", " ").strip() or fpath.stem
        experiments.append(
            ExperimentEvidence(
                exp_id=eid,
                title=exp_title,
                execution_target="local-scan",
                status="failed" if diverged else "completed",
                metrics=metrics,
                summary=f"Loaded from {rel}",
                started_at=_iso_from_mtime(fpath),
                source_file=rel,
                git_commit=head_commit,
            )
        )
        if diverged:
            scanned_failures.append(
                FailureEvidence(
                    failure_id=_short_id("fail", f"nan:{rel}"),
                    exp_id=eid,
                    category="diverged",
                    summary=f"Numerical divergence (NaN/Inf) detected in {rel}",
                    root_cause=f"Metrics file {rel} contains NaN or Inf values.",
                    lesson_learned="Inspect learning rate, gradient clipping, or precision scaling.",
                    source_file=rel,
                    created_at=_iso_from_mtime(fpath),
                )
            )

    # 3) Scan recent high-resolution experiment figures
    figures: list[FigureEvidence] = list(base_bundle.figures) if base_bundle else []
    known_fig_paths = {f.path for f in figures}
    fig_candidates: list[tuple[float, Path, str]] = []
    for fpath in all_files:
        try:
            mtime = fpath.stat().st_mtime
        except OSError:
            continue
        if mtime < cutoff_ts:
            continue
        rel = str(fpath.relative_to(root))
        if rel in known_fig_paths:
            continue
        if _is_valid_figure(fpath, rel):
            fig_candidates.append((mtime, fpath, rel))

    fig_candidates.sort(key=lambda item: item[0], reverse=True)
    for _, fpath, rel in fig_candidates[:10]:
        linked_exp = exp_dir_to_id.get(fpath.parent) or exp_dir_to_id.get(fpath.parent.parent)
        figures.append(
            FigureEvidence(
                artifact_id=_short_id("art", rel),
                exp_id=linked_exp,
                path=rel,
                abs_path=str(fpath.resolve()),
                caption=fpath.stem.replace("_", " ").replace("-", " ").strip(),
                created_at=_iso_from_mtime(fpath),
                git_commit=head_commit,
            )
        )

    # 4) Mine failure / crash logs & free-text lab failure notes (OOM, NaN, tracebacks, Slurm, notes)
    seen_fail_sigs: set[tuple[str, str]] = {
        (f.category, f.root_cause[:100]) for f in scanned_failures
    }
    free_text_added = 0
    for fpath in all_files:
        try:
            mtime = fpath.stat().st_mtime
            fsize = fpath.stat().st_size
        except OSError:
            continue
        if mtime < cutoff_ts or fsize == 0:
            continue
        fname_l = fpath.name.lower()
        rel = str(fpath.relative_to(root))
        rel_l = rel.lower()
        is_log = (
            fname_l == "stderr.log"
            or fpath.suffix.lower() in {".err", ".log"}
            or (fname_l.startswith("slurm-") and fpath.suffix.lower() == ".out")
            or (fpath.suffix.lower() == ".txt" and any(k in fname_l for k in ("log", "err", "fail", "crash")))
        )
        is_note = (
            not is_log
            and fpath.suffix.lower() in {".md", ".txt"}
            and fname_l not in _EXCLUDED_NOTE_NAMES
            and fsize <= 512_000
            and any(h in rel_l for h in _NOTE_FILE_HINTS)
        )
        if not (is_log or is_note):
            continue
        try:
            with fpath.open("rb") as fh:
                if fsize > 65536:
                    fh.seek(fsize - 65536)
                tail_text = fh.read().decode("utf-8", errors="replace")
        except OSError:
            continue

        if is_log:
            if not _LOG_ERROR_RE.search(tail_text):
                continue

            sibling_script = fpath.parent / "script.py"
            diag = extract_error_diagnostic(
                stderr=tail_text,
                script_path=sibling_script if sibling_script.is_file() else None,
            )
            # Pick a crisp matching line if there is no structured Python exception headline
            matched_line = ""
            if not diag.headline:
                for raw_ln in reversed(tail_text.splitlines()):
                    s_ln = raw_ln.strip()
                    if s_ln and _LOG_ERROR_RE.search(s_ln):
                        matched_line = s_ln[:140]
                        break
            category, cause = classify_failure(
                exit_code=1,
                stderr=tail_text,
                diagnostic=diag,
            )
            if matched_line and "no stderr/stdout captured" in cause:
                cause = matched_line
            sig = (category, cause[:100])
            if sig in seen_fail_sigs:
                continue
            seen_fail_sigs.add(sig)

            lesson = (
                f"Install missing package '{diag.suggested_package}' or switch to stdlib fallback."
                if diag.suggested_package
                else (
                    "Reduce batch size / sequence length or enable gradient checkpointing."
                    if category == "oom"
                    else (
                        "Check learning rate, gradient clipping, or numerical precision."
                        if category == "diverged"
                        else f"Inspect {rel} around the failure log to patch root cause."
                    )
                )
            )
            linked_exp = exp_dir_to_id.get(fpath.parent)
            scanned_failures.append(
                FailureEvidence(
                    failure_id=_short_id("fail", f"{rel}:{cause}"),
                    exp_id=linked_exp,
                    category=category,
                    summary=f"{diag.headline or matched_line or cause} ({rel})"[:120],
                    root_cause=cause,
                    lesson_learned=lesson,
                    source_file=rel,
                    created_at=_iso_from_mtime(fpath),
                )
            )
        elif is_note and free_text_added < 6:
            for raw_ln in tail_text.splitlines():
                if free_text_added >= 6:
                    break
                s_ln = re.sub(r"^\s*(?:[-*+•]|\d+[.)]|#+\s*)\s*", "", raw_ln).strip()
                if len(s_ln) < 8 or s_ln.startswith("|") or s_ln.startswith("http"):
                    continue
                if not _FREE_TEXT_FAILURE_RE.search(s_ln):
                    continue
                category, _ = classify_failure(exit_code=1, stderr=s_ln)
                clean_cause = s_ln[:180]
                sig = (category, clean_cause[:100])
                if sig in seen_fail_sigs:
                    continue
                seen_fail_sigs.add(sig)
                free_text_added += 1
                lesson = (
                    "Reduce batch size / sequence length or enable gradient checkpointing."
                    if category == "oom"
                    else (
                        "Check learning rate, gradient clipping, or numerical precision."
                        if category == "diverged"
                        else f"Review lab note {rel} and add a regression check."
                    )
                )
                linked_exp = exp_dir_to_id.get(fpath.parent)
                scanned_failures.append(
                    FailureEvidence(
                        failure_id=_short_id("fail", f"note:{rel}:{clean_cause}"),
                        exp_id=linked_exp,
                        category=category,
                        summary=f"{clean_cause[:88]} ({rel})"[:120],
                        root_cause=clean_cause,
                        lesson_learned=lesson,
                        source_file=rel,
                        created_at=_iso_from_mtime(fpath),
                    )
                )

    # 5) Scan local .bib and papers/*.pdf files
    local_papers, retracted_papers, cit_failures = _scan_local_literature(
        root,
        all_files,
        verify_online=verify_online,
        verifier=verifier,
    )
    papers: list[PaperEvidence] = list(base_bundle.papers) if base_bundle else []
    known_pids = {p.paper_id for p in papers}
    known_dois = {normalize_doi(p.doi) for p in papers if p.doi}
    for lp in local_papers:
        norm_d = normalize_doi(lp.doi)
        if lp.paper_id in known_pids or (norm_d and norm_d in known_dois):
            continue
        known_pids.add(lp.paper_id)
        if norm_d:
            known_dois.add(norm_d)
        papers.append(lp)

    for cf in cit_failures:
        sig = (cf.category, cf.summary[:100])
        if sig not in seen_fail_sigs:
            seen_fail_sigs.add(sig)
            scanned_failures.append(cf)

    resolved_name = project_name or (base_bundle.project_name if base_bundle else root.name)
    resolved_author = author or (base_bundle.author if base_bundle else "")
    resolved_lab = lab_name or (base_bundle.lab_name if base_bundle else "")

    verified_count = sum(1 for p in papers if p.verification_status in VERIFIED_STATUSES)
    kpis = {
        "verified_papers": verified_count,
        "local_papers": len(papers),
        "verified_claims": sum(len(p.verified_claims) for p in papers),
        "code_commits": len(code_changes),
        "experiments_total": len(experiments),
        "experiments_completed": sum(1 for e in experiments if e.status == "completed"),
        "figures": len(figures),
        "failures": len(scanned_failures),
        "retracted_blocked": len(retracted_papers),
    }

    return WeeklyEvidenceBundle(
        project_name=resolved_name,
        author=resolved_author,
        lab_name=resolved_lab,
        days=days,
        since_iso=since_iso,
        until_iso=until_iso,
        date_range_label=date_range,
        source_root=str(root),
        cite_style=cite_style,
        papers=papers,
        retracted_papers=retracted_papers,
        code_changes=code_changes,
        experiments=experiments,
        figures=figures,
        failures=scanned_failures,
        kpis=kpis,
    )
