"""Zero-dependency JSON-RPC 2.0 MCP Server over stdio for Claude Code, Cursor, Codex & Antigravity."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Literal, TextIO

from labclaw import __version__
from labclaw.config import (
    ExecutionConfig,
    LiteratureConfig,
    WorkspacePaths,
    find_workspace_root,
    load_config,
)
from labclaw.db import Database, Repository
from labclaw.executors.local import LocalVenvExecutor
from labclaw.executors.repo import RepoWorkspaceExecutor
from labclaw.literature.arxiv import ArxivClient
from labclaw.literature.citation_guard import verify_external_file
from labclaw.literature.models import CiteStyle, format_citation
from labclaw.literature.openalex import OpenAlexClient
from labclaw.literature.service import LiteratureService
from labclaw.literature.verifier import PaperVerifier
from labclaw.ppt.package import apply_slide_edit, render_deck_package, save_deck_package
from labclaw.ppt.planner import plan_deck_spec
from labclaw.ppt.renderer import render_deck_to_pptx
from labclaw.ppt.scanner import scan_project_directory

MCP_PROTOCOL_VERSION = "2024-11-05"

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "labclaw_scan_project_evidence",
        "description": (
            "Read-only scan of any existing research project directory for the past N days: "
            "extracts Git commits/diffs, metrics.json/CSV tables, high-res experiment figures, "
            "OOM/NaN/traceback crash logs, and local .bib/PDF citations (with optional live DOI/retraction verification)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_dir": {"type": "string", "description": "Path to research project directory (default '.')."},
                "days": {"type": "integer", "description": "Lookback window in days (default 7)."},
                "offline": {"type": "boolean", "description": "Skip live Crossref/OpenAlex verification (default false)."},
            },
        },
    },
    {
        "name": "labclaw_weekly_ppt",
        "description": (
            "Generate a tutor-ready, natively editable 16:9 academic group-meeting .pptx from any research "
            "directory (no prior init required). Embeds real experiment figures, Git diff table, OOM/NaN "
            "failure post-mortem, verified DOI/retraction-checked footnotes, and full provenance in Speaker Notes."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_dir": {"type": "string", "description": "Path to research project directory (default '.')."},
                "days": {"type": "integer", "description": "Lookback window in days (default 7)."},
                "lang": {"type": "string", "enum": ["zh", "en"], "description": "Slide language (default 'zh')."},
                "cite_style": {
                    "type": "string",
                    "enum": ["ieee", "apa7", "gbt7714"],
                    "description": "Academic citation footnote format (default 'ieee').",
                },
                "theme": {
                    "type": "string",
                    "enum": ["academic_blue", "academic_green", "academic_purple", "academic_crimson"],
                    "description": "University academic color theme (default 'academic_blue').",
                },
                "output_path": {"type": "string", "description": "Optional output .pptx file path."},
                "template_path": {"type": "string", "description": "Optional custom lab .pptx master template."},
                "logo_path": {"type": "string", "description": "Optional university/lab PNG logo for cover & top nav."},
                "author": {"type": "string"},
                "lab_name": {"type": "string"},
                "offline": {"type": "boolean", "description": "Skip online DOI verification (default false)."},
            },
        },
    },
    {
        "name": "labclaw_edit_slide",
        "description": (
            "Conversational surgical PPT editor: update, insert, delete, reorder, or retheme slides in an "
            "existing `*.spec.json` deck package, re-run Citation/Retraction/Asset/Metric guards, and "
            "re-render the 16:9 `.pptx` in <0.2s without breaking academic layout."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "spec_path": {"type": "string", "description": "Path to the `*.spec.json` file returned by labclaw_weekly_ppt."},
                "action": {
                    "type": "string",
                    "enum": ["update", "insert", "delete", "move", "retheme"],
                    "description": "Surgical edit operation to apply.",
                },
                "slide_index": {
                    "type": "integer",
                    "description": "1-based slide index (required for update, delete, move; optional position for insert).",
                },
                "target_index": {
                    "type": "integer",
                    "description": "1-based destination index (required for action='move').",
                },
                "updates": {
                    "type": "object",
                    "description": (
                        "Partial slide fields for 'update' or full slide dict for 'insert' "
                        "(e.g. title, subtitle, bullets, takeaway, table_headers, table_rows, paper_ids, speaker_notes, layout)."
                    ),
                },
                "deck_updates": {
                    "type": "object",
                    "description": "Optional deck-level metadata overrides (title, subtitle, author, lab_name, date_range, lang).",
                },
                "theme": {
                    "type": "string",
                    "enum": ["academic_blue", "academic_green", "academic_purple", "academic_crimson"],
                },
                "cite_style": {"type": "string", "enum": ["ieee", "apa7", "gbt7714"]},
                "logo_path": {"type": "string"},
                "template_path": {"type": "string"},
                "output_path": {"type": "string"},
            },
            "required": ["spec_path", "action"],
        },
    },
    {
        "name": "labclaw_render_deck_spec",
        "description": (
            "Re-validate (Citation/Retraction/Asset/Metric guards) and re-render a directly edited `*.spec.json` "
            "into a deterministic 16:9 `.pptx`."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "spec_path": {"type": "string", "description": "Path to `*.spec.json`."},
                "output_path": {"type": "string"},
                "theme": {
                    "type": "string",
                    "enum": ["academic_blue", "academic_green", "academic_purple", "academic_crimson"],
                },
                "cite_style": {"type": "string", "enum": ["ieee", "apa7", "gbt7714"]},
                "logo_path": {"type": "string"},
                "template_path": {"type": "string"},
            },
            "required": ["spec_path"],
        },
    },
    {
        "name": "labclaw_verify_file_citations",
        "description": (
            "Audit every DOI, arXiv ID, or BibTeX entry in a .bib, .tex, or .md file against live "
            "Crossref, OpenAlex, and arXiv registries — catching fabricated citations, title mismatches, and retractions."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "Path to .bib, .tex, or .md file to audit."},
                "offline": {"type": "boolean", "description": "Parse locally without network verification."},
            },
            "required": ["file_path"],
        },
    },
    {
        "name": "labclaw_search_verify_papers",
        "description": (
            "Search free OpenAlex and/or arXiv literature, filter domain relevance, live-verify DOIs/arXiv IDs, "
            "block retracted papers, and format verified citations (GB/T 7714, APA 7th, IEEE, or BibTeX)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Academic search query."},
                "limit": {"type": "integer", "description": "Max verified papers to return (default 5)."},
                "source": {"type": "string", "enum": ["both", "openalex", "arxiv"]},
                "cite_style": {"type": "string", "enum": ["apa7", "gbt7714", "ieee", "bibtex"]},
                "workspace_dir": {"type": "string", "description": "Optional labclaw workspace directory."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "labclaw_read_paper_fulltext",
        "description": (
            "Fetch and parse full text for a verified paper_id in the workspace (arXiv official HTML first "
            "to preserve LaTeX equations and tables, falling back to PDF)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "paper_id": {"type": "string"},
                "workspace_dir": {"type": "string"},
                "max_chars": {"type": "integer", "description": "Max characters to return (default 8000)."},
            },
            "required": ["paper_id"],
        },
    },
    {
        "name": "labclaw_run_experiment",
        "description": (
            "Run a guarded local Python experiment script OR run a command inside an isolated Git worktree "
            "of an existing multi-file repository (`repo_path` + `command`), capturing metrics.json, "
            "figures, changes.patch, and structured traceback + failing-line diagnostics into SQLite."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "script_content": {"type": "string", "description": "Standalone Python script (omit if using repo_path + command)."},
                "repo_path": {"type": "string", "description": "Optional existing Git/Python repository for isolated worktree execution."},
                "command": {"type": "string", "description": "Command to execute inside repo_path (e.g. 'python train.py' or 'pytest -q')."},
                "hypothesis": {"type": "string"},
                "workspace_dir": {"type": "string"},
            },
            "required": ["title"],
        },
    },
]


class LabClawMCPServer:
    """Minimal, deterministic JSON-RPC 2.0 MCP server wrapping labclaw's verified tools."""

    def __init__(self, *, default_cwd: Path | None = None) -> None:
        self.default_cwd = (default_cwd or Path.cwd()).resolve()

    def _resolve_dir(self, raw: str | None) -> Path:
        if not raw:
            return self.default_cwd
        p = Path(raw).expanduser()
        return p.resolve() if p.is_absolute() else (self.default_cwd / p).resolve()

    def _dispatch_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "labclaw_scan_project_evidence":
            pdir = self._resolve_dir(args.get("project_dir"))
            if not pdir.is_dir():
                raise FileNotFoundError(f"Project directory not found: {pdir}")
            days = max(1, int(args.get("days") or 7))
            offline = bool(args.get("offline", False))
            bundle = scan_project_directory(pdir, days=days, verify_online=not offline)
            return bundle.model_dump(mode="json")

        if name == "labclaw_weekly_ppt":
            pdir = self._resolve_dir(args.get("project_dir"))
            if not pdir.is_dir():
                raise FileNotFoundError(f"Project directory not found: {pdir}")
            days = max(1, int(args.get("days") or 7))
            lang: Literal["zh", "en"] = "en" if str(args.get("lang") or "zh").lower().startswith("en") else "zh"
            raw_style = str(args.get("cite_style") or "ieee").lower()
            cite_style: Literal["apa7", "gbt7714", "ieee"] = (
                raw_style if raw_style in {"apa7", "gbt7714", "ieee"} else "ieee"  # type: ignore[assignment]
            )
            offline = bool(args.get("offline", False))
            bundle = scan_project_directory(
                pdir,
                days=days,
                verify_online=not offline,
                cite_style=cite_style,
                author=str(args.get("author") or ""),
                lab_name=str(args.get("lab_name") or ""),
            )
            deck, warnings = plan_deck_spec(bundle, repo=None, lang=lang, use_llm=False)
            out_raw = args.get("output_path")
            out_path = self._resolve_dir(out_raw) if out_raw else (pdir / f"group_meeting_{days}d.pptx")
            tpl_raw = args.get("template_path")
            tpl_path = self._resolve_dir(tpl_raw) if tpl_raw else None
            logo_raw = args.get("logo_path")
            logo_path = self._resolve_dir(logo_raw) if logo_raw else None
            theme_name = str(args.get("theme") or "academic_blue")
            render_deck_to_pptx(
                deck,
                bundle,
                repo=None,
                output_path=out_path,
                template_path=tpl_path,
                theme=theme_name,
                logo_path=logo_path,
            )
            spec_path = save_deck_package(
                deck,
                bundle,
                pptx_path=out_path,
                theme=theme_name,
                template_path=tpl_path,
                logo_path=logo_path,
            )
            return {
                "ok": True,
                "pptx_path": str(out_path),
                "spec_path": str(spec_path),
                "slide_count": len(deck.slides),
                "theme": theme_name,
                "kpis": bundle.kpis,
                "warnings": warnings,
                "slides": [
                    {"index": i, "title": s.title, "layout": s.layout, "section": s.section}
                    for i, s in enumerate(deck.slides, start=1)
                ],
            }

        if name == "labclaw_edit_slide":
            spec_p = self._resolve_dir(str(args.get("spec_path") or ""))
            action_raw = str(args.get("action") or "").strip().lower()
            if action_raw not in {"update", "insert", "delete", "move", "retheme"}:
                raise ValueError(f"Invalid action '{action_raw}'. Must be update|insert|delete|move|retheme.")
            raw_cs = args.get("cite_style")
            cs_val: Literal["apa7", "gbt7714", "ieee"] | None = None
            if raw_cs is not None:
                cs_str = str(raw_cs).lower()
                if cs_str in {"apa7", "gbt7714", "ieee"}:
                    cs_val = cs_str  # type: ignore[assignment]
            return apply_slide_edit(
                spec_p,
                action=action_raw,  # type: ignore[arg-type]
                slide_index=int(args["slide_index"]) if args.get("slide_index") is not None else None,
                target_index=int(args["target_index"]) if args.get("target_index") is not None else None,
                updates=args.get("updates"),
                deck_updates=args.get("deck_updates"),
                theme=str(args["theme"]) if args.get("theme") else None,
                logo_path=self._resolve_dir(args["logo_path"]) if args.get("logo_path") else None,
                template_path=self._resolve_dir(args["template_path"]) if args.get("template_path") else None,
                cite_style=cs_val,
                output_path=self._resolve_dir(args["output_path"]) if args.get("output_path") else None,
            )

        if name == "labclaw_render_deck_spec":
            spec_p = self._resolve_dir(str(args.get("spec_path") or ""))
            raw_cs = args.get("cite_style")
            cs_val2: Literal["apa7", "gbt7714", "ieee"] | None = None
            if raw_cs is not None:
                cs_str = str(raw_cs).lower()
                if cs_str in {"apa7", "gbt7714", "ieee"}:
                    cs_val2 = cs_str  # type: ignore[assignment]
            return render_deck_package(
                spec_p,
                output_path=self._resolve_dir(args["output_path"]) if args.get("output_path") else None,
                theme=str(args["theme"]) if args.get("theme") else None,
                template_path=self._resolve_dir(args["template_path"]) if args.get("template_path") else None,
                logo_path=self._resolve_dir(args["logo_path"]) if args.get("logo_path") else None,
                cite_style=cs_val2,
                save_updated_spec=True,
            )

        if name == "labclaw_verify_file_citations":
            fpath = self._resolve_dir(str(args.get("file_path") or ""))
            if not fpath.is_file():
                raise FileNotFoundError(f"File not found: {fpath}")
            offline = bool(args.get("offline", False))
            oa = OpenAlexClient(retry_delay=0.5)
            ax = ArxivClient(retry_delay=1.0)
            verifier = PaperVerifier(openalex=oa, arxiv=ax)
            try:
                return verify_external_file(fpath, verifier=verifier, verify_online=not offline)
            finally:
                verifier.close()
                oa.close()
                ax.close()

        if name == "labclaw_search_verify_papers":
            query = str(args.get("query") or "").strip()
            if not query:
                raise ValueError("query is required.")
            limit = max(1, min(15, int(args.get("limit") or 5)))
            source_raw = str(args.get("source") or "both").lower()
            source: Literal["both", "openalex", "arxiv"] = (
                source_raw if source_raw in {"both", "openalex", "arxiv"} else "both"  # type: ignore[assignment]
            )
            style_raw = str(args.get("cite_style") or "apa7").lower()
            cite_style: CiteStyle = (
                style_raw if style_raw in {"apa7", "gbt7714", "ieee", "bibtex"} else "apa7"  # type: ignore[assignment]
            )
            ws_dir = self._resolve_dir(args.get("workspace_dir"))
            try:
                ws_root = find_workspace_root(ws_dir)
                paths = WorkspacePaths(ws_root)
                lit_cfg = load_config(ws_root).literature
            except Exception:
                paths = WorkspacePaths(ws_dir)
                paths.ensure_dirs()
                lit_cfg = LiteratureConfig()
            with Database(paths.db_path) as db:
                repo = Repository(db)
                svc = LiteratureService(repo=repo, paths=paths, config=lit_cfg)
                try:
                    papers = svc.search_and_verify(
                        query,
                        limit_per_source=max(limit, 5),
                        verify_limit=max(limit * 2, 6),
                        sources=source,
                    )
                finally:
                    svc.close()
            return {
                "count": len(papers),
                "papers": [
                    {
                        "paper_id": p["paper_id"],
                        "title": p["title"],
                        "year": p.get("year"),
                        "doi": p.get("doi"),
                        "arxiv_id": p.get("arxiv_id"),
                        "verification_status": p["verification_status"],
                        "citation": format_citation(p, style=cite_style),
                    }
                    for p in papers[:limit]
                ],
            }

        if name == "labclaw_read_paper_fulltext":
            paper_id = str(args.get("paper_id") or "").strip()
            if not paper_id:
                raise ValueError("paper_id is required.")
            max_chars = max(500, min(24000, int(args.get("max_chars") or 8000)))
            ws_root = find_workspace_root(self._resolve_dir(args.get("workspace_dir")))
            paths = WorkspacePaths(ws_root)
            lit_cfg = load_config(ws_root).literature
            with Database(paths.db_path) as db:
                repo = Repository(db)
                svc = LiteratureService(repo=repo, paths=paths, config=lit_cfg)
                try:
                    ft = svc.read_fulltext(paper_id)
                finally:
                    svc.close()
            if ft is None:
                return {"ok": False, "error": f"Full text unavailable for '{paper_id}'."}
            return {
                "ok": True,
                "paper_id": paper_id,
                "source": ft.source,
                "total_chars": len(ft.text),
                "excerpt": ft.text[:max_chars],
            }

        if name == "labclaw_run_experiment":
            title = str(args.get("title") or "MCP Experiment").strip()
            script_content = str(args.get("script_content") or "")
            repo_raw = str(args.get("repo_path") or "").strip()
            command = str(args.get("command") or "").strip()
            if not script_content.strip() and not (repo_raw and command):
                raise ValueError("Provide either `script_content`, or both `repo_path` and `command`.")
            ws_dir = self._resolve_dir(args.get("workspace_dir"))
            try:
                ws_root = find_workspace_root(ws_dir)
                cfg_exec = load_config(ws_root).execution
            except Exception:
                ws_root = ws_dir
                cfg_exec = ExecutionConfig()
            paths = WorkspacePaths(ws_root)
            paths.ensure_dirs()
            patch_rel: str | None = None
            with Database(paths.db_path) as db:
                repo = Repository(db)
                run = repo.create_run(goal=title, target_phases=["experiment"])
                executor = LocalVenvExecutor(repo=repo, paths=paths, config=cfg_exec, auto_approve=False)
                if repo_raw and command:
                    repo_exec = RepoWorkspaceExecutor(
                        repo=repo, paths=paths, config=cfg_exec, local_executor=executor
                    )
                    wt = repo_exec.prepare_worktree(run["run_id"], self._resolve_dir(repo_raw))
                    res, patch_rel, _ = repo_exec.run_repo_command(
                        run_id=run["run_id"],
                        wt_dir=wt.worktree_dir,
                        title=title,
                        command=command,
                        hypothesis=args.get("hypothesis"),
                    )
                else:
                    res = executor.run_script(
                        run_id=run["run_id"],
                        title=title,
                        hypothesis=args.get("hypothesis"),
                        script_content=script_content,
                    )
            return {
                "exp_id": res.exp_id,
                "status": res.status,
                "exit_code": res.exit_code,
                "metrics": res.metrics,
                "figure_paths": res.figure_paths,
                "patch_path": patch_rel,
                "error_headline": res.error_headline,
                "failing_line": res.failing_line,
                "code_context": res.code_context,
                "stderr_tail": res.stderr[-2500:],
            }

        raise ValueError(f"Unknown tool: {name}")

    def handle_request(self, req: dict[str, Any]) -> dict[str, Any] | None:
        """Process a single JSON-RPC 2.0 request dict; returns response dict or None for notifications."""
        req_id = req.get("id")
        method = str(req.get("method") or "")
        params = req.get("params") or {}

        # Notifications carry no id and expect no reply
        if req_id is None and method.startswith("notifications/"):
            return None

        try:
            if method == "initialize":
                result: Any = {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "labclaw", "version": __version__},
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": TOOL_DEFINITIONS}
            elif method == "tools/call":
                tool_name = str(params.get("name") or "")
                tool_args = params.get("arguments") or {}
                try:
                    payload = self._dispatch_tool(tool_name, tool_args)
                    result = {
                        "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False, indent=2)}],
                        "isError": False,
                    }
                except Exception as exc:
                    result = {
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False),
                            }
                        ],
                        "isError": True,
                    }
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }

            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32603, "message": f"Internal error: {exc}"},
            }

    def serve_stdio(
        self,
        in_stream: TextIO | None = None,
        out_stream: TextIO | None = None,
    ) -> None:
        """Run line-delimited JSON-RPC 2.0 loop over stdin/stdout (MCP stdio transport)."""
        reader = in_stream or sys.stdin
        writer = out_stream or sys.stdout
        for raw_line in reader:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError as exc:
                err_resp = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
                writer.write(json.dumps(err_resp, ensure_ascii=False) + "\n")
                writer.flush()
                continue
            if not isinstance(req, dict):
                continue
            resp = self.handle_request(req)
            if resp is not None:
                writer.write(json.dumps(resp, ensure_ascii=False) + "\n")
                writer.flush()
