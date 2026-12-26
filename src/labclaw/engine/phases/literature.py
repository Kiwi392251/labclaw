"""Literature phase handler: OpenAlex/arXiv search, DOI verification, HTML/PDF full-text & grounded claims."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from labclaw.config import ProjectConfig, WorkspacePaths
from labclaw.db.repository import Repository
from labclaw.engine.agent_loop import ResumableAgentLoop
from labclaw.engine.state_machine import PhaseHandler
from labclaw.engine.tools import ToolRegistry
from labclaw.literature.citation_guard import (
    audit_text_citations,
    export_literature_digest,
    export_verified_bibtex,
)
from labclaw.literature.service import LiteratureService
from labclaw.llm.base import LLMClient
from labclaw.llm.budget import BudgetGuard


def build_literature_phase(
    *,
    repo: Repository,
    paths: WorkspacePaths,
    config: ProjectConfig,
    llm: LLMClient,
    lit_service: LiteratureService,
    top_k: int | None = None,
    on_event: Callable[[str, dict], None] | None = None,
) -> PhaseHandler:
    k = top_k or config.literature.default_top_k

    def _handle(run_id: str, run_state: dict[str, Any]) -> dict[str, Any]:
        registry = ToolRegistry()

        def _tool_search(args: dict[str, Any]) -> dict[str, Any]:
            query = str(args.get("query") or run_state["goal"])
            limit = int(args.get("limit") or k)
            raw_sources = str(args.get("sources") or "both").strip().lower()
            sources = raw_sources if raw_sources in {"both", "openalex", "arxiv"} else "both"
            saved = lit_service.search_and_verify(
                query,
                limit_per_source=max(limit, 5),
                verify_limit=max(limit * 2, 8),
                sources=sources,
            )
            verified = [
                {
                    "paper_id": p["paper_id"],
                    "title": p["title"],
                    "year": p.get("year"),
                    "doi": p.get("doi"),
                    "arxiv_id": p.get("arxiv_id"),
                    "verification_status": p["verification_status"],
                    "abstract": (p.get("abstract") or "")[:400],
                }
                for p in saved
                if p["verification_status"] in {"verified_doi", "verified_arxiv"}
            ]
            rejected = [
                {"title": p["title"], "status": p["verification_status"], "detail": p.get("verification_detail")}
                for p in saved
                if p["verification_status"] not in {"verified_doi", "verified_arxiv"}
            ]
            return {"verified_papers": verified, "rejected_count": len(rejected), "rejected": rejected[:5]}

        def _tool_read_fulltext(args: dict[str, Any]) -> dict[str, Any]:
            pid = str(args.get("paper_id") or "")
            res = lit_service.read_fulltext(pid)
            if res is None:
                return {"ok": False, "error": f"Full text unavailable for '{pid}'."}
            return {
                "ok": True,
                "paper_id": pid,
                "source": res.source,
                "text": res.text[:12000],
            }

        def _tool_record_claim(args: dict[str, Any]) -> dict[str, Any]:
            return lit_service.record_grounded_claim(
                paper_id=str(args.get("paper_id") or ""),
                claim_text=str(args.get("claim_text") or ""),
                evidence_snippet=str(args.get("evidence_snippet") or ""),
                section=args.get("section"),
                run_id=run_id,
            )

        def _tool_save_note(args: dict[str, Any]) -> dict[str, Any]:
            pid = str(args.get("paper_id") or "")
            paper = repo.get_paper(pid)
            if not paper or paper["verification_status"] not in {"verified_doi", "verified_arxiv"}:
                return {"ok": False, "error": f"Cannot save note for unverified paper '{pid}'."}
            tier = (
                "full_html"
                if paper.get("full_text_source") == "html"
                else ("full_pdf" if paper.get("full_text_source") == "pdf" else "abstract")
            )
            note = repo.add_paper_note(
                paper_id=pid,
                run_id=run_id,
                relevance_score=args.get("relevance_score"),
                summary=str(args.get("summary") or ""),
                key_findings=list(args.get("key_findings") or []),
                limitations=args.get("limitations"),
                read_tier=tier,
            )
            return {"ok": True, "note_id": note["note_id"]}

        registry.register(
            name="search_papers",
            description=(
                "Search OpenAlex and/or arXiv, filter off-topic hits by domain relevance, "
                "and live-verify DOIs/arXiv IDs. Use sources='openalex' for non-CS/non-physics "
                "fields (sports science, medicine, biology, economics, psychology); use 'both' for CS/AI/math/physics."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Concise English academic search query with domain keywords"},
                    "limit": {"type": "integer", "description": "Max verified papers to target"},
                    "sources": {
                        "type": "string",
                        "enum": ["both", "openalex", "arxiv"],
                        "description": "Literature sources to query (default 'both'; prefer 'openalex' for non-CS/physics fields)",
                    },
                },
                "required": ["query"],
            },
            handler=_tool_search,
        )
        registry.register(
            name="read_fulltext",
            description="Fetch full text for a verified paper_id (prefers arXiv official HTML with LaTeX & tables, falls back to pypdf).",
            parameters={
                "type": "object",
                "properties": {"paper_id": {"type": "string"}},
                "required": ["paper_id"],
            },
            handler=_tool_read_fulltext,
        )
        registry.register(
            name="record_claim",
            description="Record a quantitative or qualitative claim from a verified paper along with an exact verbatim evidence_snippet.",
            parameters={
                "type": "object",
                "properties": {
                    "paper_id": {"type": "string"},
                    "claim_text": {"type": "string"},
                    "evidence_snippet": {"type": "string", "description": "Verbatim quote from cached abstract or full text"},
                    "section": {"type": "string"},
                },
                "required": ["paper_id", "claim_text", "evidence_snippet"],
            },
            handler=_tool_record_claim,
        )
        registry.register(
            name="save_paper_note",
            description="Save structured reading notes for a verified paper_id.",
            parameters={
                "type": "object",
                "properties": {
                    "paper_id": {"type": "string"},
                    "summary": {"type": "string"},
                    "key_findings": {"type": "array", "items": {"type": "string"}},
                    "limitations": {"type": "string"},
                    "relevance_score": {"type": "number"},
                },
                "required": ["paper_id", "summary", "key_findings"],
            },
            handler=_tool_save_note,
        )

        system_prompt = (
            "You are a rigorous AI scientific literature researcher.\n"
            "Workflow:\n"
            "1. Call `search_papers` with concise English domain-specific queries to discover and live-verify papers. "
            "For non-CS/non-physics topics (sports science, medicine, biology, social sciences, economics), pass `sources='openalex'` "
            "to avoid off-topic physics/CS noise from arXiv; for CS/AI/math/physics, pass `sources='both'`.\n"
            f"2. For up to {k} most relevant verified papers, call `read_fulltext` (arXiv HTML / PDF) to inspect tables & formulas.\n"
            "3. Call `record_claim` with exact verbatim `evidence_snippet` quotes for every concrete metric or claim you rely on.\n"
            "4. Call `save_paper_note` for key papers, then output a concise synthesis citing ONLY verified [@paper_id] keys.\n"
            "NEVER cite unverified papers or invent numbers."
        )
        user_prompt = f"Research goal: {run_state['goal']}\nPlease conduct a grounded literature survey."

        loop = ResumableAgentLoop(
            repo=repo,
            run_id=run_id,
            phase="literature",
            llm=llm,
            budget=BudgetGuard(repo, run_id, config.pricing_overrides),
            tools=registry,
            max_turns=12,
            on_event=on_event,
        )
        final_text = loop.run(system_prompt=system_prompt, user_prompt=user_prompt)

        audit = audit_text_citations(repo, final_text)
        if not audit.ok:
            repo.add_failure(
                run_id=run_id,
                category="citation_error",
                summary="Unverified citations detected in literature synthesis.",
                root_cause="; ".join(audit.violations),
                lesson_learned="Only cite verified [@paper_id] keys returned by search_papers.",
            )
            final_text = audit.annotated_text

        export_verified_bibtex(repo, paths.bibtex_path)
        export_literature_digest(repo, paths.digest_path)
        return {
            "synthesis": final_text,
            "verified_paper_ids": audit.verified_paper_ids,
            "citation_ok": audit.ok,
            "violations": audit.violations,
        }

    return _handle
