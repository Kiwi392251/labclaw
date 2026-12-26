"""SQLite 7-day evidence aggregator for weekly academic group-meeting PPTX generation."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from labclaw.config import ProjectConfig, WorkspacePaths
from labclaw.db.repository import Repository

SUPPORTED_PPTX_IMAGE_EXTS = {".png", ".jpg", ".jpeg"}


class PaperEvidence(BaseModel):
    paper_id: str
    title: str
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    venue: str | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    verification_status: str
    full_text_source: str | None = None
    abstract_excerpt: str = ""
    note_summary: str = ""
    key_findings: list[str] = Field(default_factory=list)
    verified_claims: list[dict[str, str]] = Field(default_factory=list)

    def citation_footnote(self) -> str:
        first_author = self.authors[0].split()[-1] if self.authors else "Unknown"
        if len(self.authors) > 1:
            first_author += " et al."
        yr = str(self.year) if self.year else "n.d."
        ident = f"DOI: {self.doi}" if self.doi else f"arXiv:{self.arxiv_id}"
        return f"[{self.paper_id}] {first_author} ({yr}) | {ident}"


class ExperimentEvidence(BaseModel):
    exp_id: str
    title: str
    hypothesis: str = ""
    execution_target: str
    status: str
    exit_code: int | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)
    summary: str = ""
    started_at: str = ""


class FigureEvidence(BaseModel):
    artifact_id: str
    exp_id: str | None = None
    path: str  # relative to workspace root
    abs_path: str
    caption: str = ""
    created_at: str = ""


class FailureEvidence(BaseModel):
    failure_id: str
    exp_id: str | None = None
    category: str
    summary: str
    root_cause: str = ""
    lesson_learned: str = ""
    created_at: str = ""


class WeeklyEvidenceBundle(BaseModel):
    """Grounded snapshot of the past N days of research activity from SQLite."""

    project_name: str
    author: str = ""
    lab_name: str = ""
    days: int = 7
    since_iso: str
    until_iso: str
    date_range_label: str
    papers: list[PaperEvidence] = Field(default_factory=list)
    experiments: list[ExperimentEvidence] = Field(default_factory=list)
    figures: list[FigureEvidence] = Field(default_factory=list)
    failures: list[FailureEvidence] = Field(default_factory=list)
    kpis: dict[str, int] = Field(default_factory=dict)

    def paper_map(self) -> dict[str, PaperEvidence]:
        return {p.paper_id: p for p in self.papers}

    def figure_map(self) -> dict[str, FigureEvidence]:
        return {f.artifact_id: f for f in self.figures}


def aggregate_weekly_evidence(
    repo: Repository,
    paths: WorkspacePaths,
    config: ProjectConfig,
    *,
    days: int = 7,
    now: datetime | None = None,
) -> WeeklyEvidenceBundle:
    """Aggregate verified papers, claims, experiments, existing figures, and failures over [now-days, now]."""
    ref_now = now or datetime.now(UTC)
    since_dt = ref_now - timedelta(days=max(1, days))
    since_iso = since_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    until_iso = ref_now.strftime("%Y-%m-%dT%H:%M:%SZ")
    date_range = f"{since_dt.strftime('%Y-%m-%d')} ~ {ref_now.strftime('%Y-%m-%d')}"

    raw_papers = repo.list_papers(verified_only=True, since_iso=since_iso, limit=50)
    raw_notes = repo.list_paper_notes(since_iso=since_iso)
    raw_claims = repo.list_citation_claims(verified_only=True, since_iso=since_iso)

    notes_by_paper: dict[str, list[dict]] = {}
    for n in raw_notes:
        notes_by_paper.setdefault(n["paper_id"], []).append(n)

    claims_by_paper: dict[str, list[dict]] = {}
    for c in raw_claims:
        claims_by_paper.setdefault(c["paper_id"], []).append(c)

    papers: list[PaperEvidence] = []
    for p in raw_papers:
        pid = str(p["paper_id"])
        p_notes = notes_by_paper.get(pid, [])
        p_claims = claims_by_paper.get(pid, [])
        note_summary = str(p_notes[0]["summary"]) if p_notes else ""
        key_findings = list(p_notes[0].get("key_findings") or []) if p_notes else []
        papers.append(
            PaperEvidence(
                paper_id=pid,
                title=str(p["title"]),
                authors=list(p.get("authors") or []),
                year=p.get("year"),
                venue=p.get("venue"),
                doi=p.get("doi"),
                arxiv_id=p.get("arxiv_id"),
                verification_status=str(p["verification_status"]),
                full_text_source=p.get("full_text_source"),
                abstract_excerpt=str(p.get("abstract") or "")[:280],
                note_summary=note_summary,
                key_findings=key_findings[:4],
                verified_claims=[
                    {
                        "claim": str(c["claim_text"]),
                        "snippet": str(c["evidence_snippet"])[:180],
                        "section": str(c.get("section") or c["source_tier"]),
                    }
                    for c in p_claims[:3]
                ],
            )
        )

    raw_exps = repo.list_experiments(since_iso=since_iso)
    experiments = [
        ExperimentEvidence(
            exp_id=str(e["exp_id"]),
            title=str(e["title"]),
            hypothesis=str(e.get("hypothesis") or ""),
            execution_target=str(e["execution_target"]),
            status=str(e["status"]),
            exit_code=e.get("exit_code"),
            metrics=dict(e.get("metrics") or {}),
            summary=str(e.get("summary") or ""),
            started_at=str(e.get("started_at") or ""),
        )
        for e in raw_exps
    ]

    raw_figs = repo.list_artifacts(kind="figure", since_iso=since_iso)
    figures: list[FigureEvidence] = []
    for a in raw_figs:
        rel_path = str(a["path"])
        abs_file = (paths.root / rel_path).resolve()
        if abs_file.is_file() and abs_file.suffix.lower() in SUPPORTED_PPTX_IMAGE_EXTS:
            figures.append(
                FigureEvidence(
                    artifact_id=str(a["artifact_id"]),
                    exp_id=a.get("exp_id"),
                    path=rel_path,
                    abs_path=str(abs_file),
                    caption=str(a.get("caption") or Path(rel_path).stem),
                    created_at=str(a.get("created_at") or ""),
                )
            )

    raw_fails = repo.list_failures(since_iso=since_iso)
    failures = [
        FailureEvidence(
            failure_id=str(f["failure_id"]),
            exp_id=f.get("exp_id"),
            category=str(f["category"]),
            summary=str(f["summary"]),
            root_cause=str(f.get("root_cause") or ""),
            lesson_learned=str(f.get("lesson_learned") or ""),
            created_at=str(f.get("created_at") or ""),
        )
        for f in raw_fails
    ]

    kpis = {
        "verified_papers": len(papers),
        "verified_claims": sum(len(p.verified_claims) for p in papers),
        "experiments_total": len(experiments),
        "experiments_completed": sum(1 for e in experiments if e.status == "completed"),
        "figures": len(figures),
        "failures": len(failures),
    }

    return WeeklyEvidenceBundle(
        project_name=config.project_name,
        author=config.ppt.author,
        lab_name=config.ppt.lab_name,
        days=days,
        since_iso=since_iso,
        until_iso=until_iso,
        date_range_label=date_range,
        papers=papers,
        experiments=experiments,
        figures=figures,
        failures=failures,
        kpis=kpis,
    )
