---
name: labclaw
description: >
  Evidence-first academic weekly group-meeting PPTX generator, DOI/retraction citation auditor,
  and guarded local/SSH experiment runner. Use when a researcher wants to turn a week of messy
  papers, git commits, experiment metrics/figures, and crash/OOM logs into a natively editable
  16:9 academic .pptx with full provenance in Speaker Notes, audit citations in a .bib/.tex/.md
  file for hallucinations or retractions, or run resumable experiments without Docker.
---

# LabClaw — Evidence-First Weekly Group Meeting PPT & Experiment Post-Mortem Skill

> **Prerequisite:** Python 3.11+ and `pip install labclaw` (or run zero-install via `uvx labclaw ...`).
> **Open-Source Repository (AGPL-3.0):** https://github.com/Kiwi392251/labclaw | **PyPI:** https://pypi.org/project/labclaw/

Use `labclaw` as a **deterministic verification, evidence ingestion, and native `.pptx` rendering backend** inside Claude Code, Cursor, Codex, or Antigravity — zero second LLM API key required.

## Quick Setup Check

Before invoking any command, verify `labclaw` is installed (`labclaw --version`). If missing, instruct the user to install it with `pip install labclaw` or invoke via `uvx labclaw <subcommand>`.

## Intent Router

| User Request | Exact Command / MCP Tool |
|---|---|
| "Turn my past week of research / repo / experiments into a group meeting PPT" | `labclaw weekly <project_dir> --days 7 --lang zh\|en --theme academic_blue\|academic_green\|academic_purple\|academic_crimson --cite-style ieee\|apa7\|gbt7714 --no-llm` (or MCP `labclaw_weekly_ppt`) |
| "Edit slide N, change theme/logo, delete or insert a slide on the generated PPT" | MCP `labclaw_edit_slide` (`action: update\|insert\|delete\|move\|retheme` on `<deck>.spec.json`) or edit `<deck>.spec.json` + `labclaw render <deck>.spec.json` |
| "Show me what labclaw produces right now (no setup)" | `labclaw demo --lang zh` |
| "Check if the citations / DOIs in my paper or BibTeX are real or retracted" | `labclaw verify <file.bib\|.tex\|.md>` (or MCP `labclaw_verify_file_citations`) |
| "Search real papers and format citations in GB/T 7714 / APA 7th / BibTeX" | `labclaw lit "<query>" --no-llm --format gbt7714\|apa7\|bibtex` (or MCP `labclaw_search_verify_papers`) |
| "Run a guarded local, multi-file repo worktree, or detached SSH experiment" | `labclaw exp "<title>" [--script <file.py> \| --repo <dir> --cmd "<cmd>"] [--ssh <host>]` (or MCP `labclaw_run_experiment`) |

## Core Rules (Anti-Hallucination & Provenance)

1. **Never fabricate metrics, figures, or citations**: Let `labclaw weekly` scan the real project directory (`git log`, `metrics.json`, CSVs, PNG figures, `stderr.log` / `slurm-*.err`, `.bib`, `papers/*.pdf`) so every number and figure is anchored to a real file on disk.
2. **Retraction & DOI Gate**: Always verify citations live unless the user explicitly asks for `--offline`. Any paper flagged `retracted` or `mismatch` must be surfaced to the user, never silently cited.
3. **Preserve Speaker Notes Provenance**: Every generated slide includes exact file paths, Git commits, DOI/arXiv links, and log diagnostics in Speaker Notes so the researcher can answer advisor questions on the spot.
4. **Custom Lab Master Templates & Optional Logo**: If the user has an official lab/department `.pptx` template or transparent PNG logo, pass `--template /path/to/lab_template.pptx` and/or `--logo /path/to/logo.png`.
5. **Iterative Multi-Turn Editing**: Every generated `.pptx` writes an editable `<name>.spec.json` sidecar containing both the slides and the grounded evidence bundle. When the user asks to revise a slide, delete a page, reorder sections, or switch theme/logo, use `labclaw_edit_slide` (or edit `*.spec.json` + `labclaw render`) — never regenerate slides from scratch with ad-hoc `python-pptx` scripts, so Citation/Metric guards and academic geometry remain enforced.

## MCP Server Registration (Claude Code / Cursor / Antigravity)

```json
{
  "mcpServers": {
    "labclaw": {
      "command": "labclaw",
      "args": ["mcp"]
    }
  }
}
```
