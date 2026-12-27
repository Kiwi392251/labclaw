<div align="center">

# `labclaw`

**Turn a Messy Week of Papers, Git Diffs, Experiment Figures & OOM Crashes into a Tutor-Ready 16:9 Group-Meeting `.pptx` in 10 Seconds.**<br>
*Evidence-First Academic Group-Meeting PPTX & Experiment Post-Mortem Engine — Standalone CLI, Zero-Key Offline Mode, or MCP & Skill for Claude Code / Cursor / Codex / Antigravity.*

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![Version](https://img.shields.io/badge/version-0.3.0-10B981.svg)](pyproject.toml)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](LICENSE)
[![Zero Docker](https://img.shields.io/badge/Docker-Not%20Required-1B365D.svg)](#no-docker-local--detached-ssh)
[![Dependencies: 7](https://img.shields.io/badge/runtime%20deps-7%20lightweight%20pkgs-2B6CB0.svg)](pyproject.toml)

**Zero Hallucinated DOIs or Metrics · Retraction Blocker · Speaker-Notes Provenance · Custom Lab `.pptx` Masters · MCP + Skill + BYOK CLI**

</div>

---

### Try It in 3 Seconds — Zero API Keys, Zero Network, Real 16:9 `.pptx` Output

```bash
# Install via PyPI (once v0.3.0 release is published):
pip install labclaw          # or: uvx labclaw demo --lang zh

# Or install directly from GitHub without cloning:
uv tool install git+https://github.com/Kiwi392251/labclaw.git

# Or run from source:
git clone https://github.com/Kiwi392251/labclaw.git && cd labclaw && uv sync
uv run labclaw demo --lang zh        # or --lang en
```

`labclaw demo` spins up a realistic miniature research repo (3 Git commits, real metrics, a high-res PNG curve, a CUDA OOM traceback, NaN divergence, and a deliberately retracted BibTeX entry), runs the deterministic evidence scanner + guards, and renders `group_meeting_demo.pptx` in ~2 seconds.

<p align="center">
  <img src="docs/assets/pptx_showcase.png" alt="labclaw auto-generated academic group meeting PPTX showcase" width="100%" />
</p>

<p align="center">
  <img src="docs/assets/terminal_proof.svg" alt="labclaw live terminal run showing $0.0299 cost, verified papers, and blocked ungrounded claims" width="100%" />
</p>

---

## Why `labclaw` Instead of Generic AI Slide Generators?

Generic slide tools (Gamma, Kimi PPT, or prompting an agent to write slides from scratch) turn a hand-written prompt into pretty marketing slides — and fail miserably in real lab meetings:

| What Goes Wrong on Thursday Night | How `labclaw` v0.2 Solves It |
| --- | --- |
| **80% of the work is digging up files across 4 places** | **Evidence-First Directory Scanner (`labclaw weekly ./your-repo`)**: Point `labclaw` at *any* existing ML/science directory (no `init` required). It automatically mines the past 7 days of **`git log`/`diff`**, **`metrics.json`/CSV tables**, **real high-res PNG/JPG charts**, **OOM/NaN/traceback crash logs**, and **local `.bib`/PDFs**. |
| **AI fabricates metrics, DOIs, or fake charts in front of your advisor** | **Dual Anti-Hallucination & Full Provenance**: Every citation passes **Crossref + OpenAlex + arXiv** live identity, title-similarity (`>= 0.75`), and **Retraction Guard** checks; every experimental number passes deterministic **Metric Grounding (`metric_guard`)**; every slide's **Speaker Notes** embeds exact file paths, Git commit hashes, DOI links, and verbatim snippets so you can answer advisor follow-ups on the spot. |
| **Generic AI hides negative results & crashes** | **Honest Failure Post-Mortem Slides**: Automatically parses `stderr.log` / `slurm-*.err` tracebacks, `CUDA out of memory`, and `NaN` divergence into a dedicated burgundy **Failure Retrospective** slide with exact failing file/line numbers. |
| **Web PPT tools break lab templates or export uneditable images** | **Native Editable `python-pptx`**: Real editable PowerPoint/WPS tables, native text frames with East Asian `<a:ea>` font slots, aspect-ratio-preserved figures, **GB/T 7714-2015 / APA 7th / IEEE** footnotes, and `--template your_lab_master.pptx`. |
| **Already using Claude Code / Cursor / Antigravity?** | **Zero-Dependency MCP Server (`labclaw mcp`) + `SKILL.md`**: Plug `labclaw` directly into your existing coding agent (no second API key!) as your deterministic verification & weekly PPTX backend — or run standalone BYOK with cheap models (~`$0.02`/run). |

---

## Usage Mode 1 — Point at Any Existing Research Repo (Zero Setup, `$0.00`)

Works on any Git/Python/ML project folder right now — no `labclaw init`, no API key required:

```bash
# Scan the past 7 days of your current project and build a 16:9 weekly group-meeting deck
labclaw weekly ./my-ml-project --days 7 --lang zh --cite-style gbt7714

# Use your lab's official PowerPoint master template, English slides, APA 7th footnotes
labclaw weekly ./my-ml-project --days 7 --lang en --cite-style apa7 --template lab_master.pptx

# Fully offline mode (skip live Crossref/OpenAlex checks)
labclaw weekly ./my-ml-project --offline

# Audit any existing .bib, .tex, or .md file for fake DOIs, title mismatches & retractions
labclaw verify paper/references.bib
labclaw verify draft.md --json
```

---

## Usage Mode 2 — Plug Into Claude Code / Cursor / Codex / Antigravity (MCP & Skill)

Already paying for Claude Code, Cursor, Codex, or Antigravity? Don't pay twice for LLM tokens — attach `labclaw` as a **zero-dependency stdio MCP Server** or installable **Agent Skill** ([skills/labclaw/SKILL.md](skills/labclaw/SKILL.md)):

### MCP Configuration (`.mcp.json` / Cursor / Claude Code / Antigravity)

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

Exposed deterministic MCP tools:
- `labclaw_weekly_ppt` — Scan any project folder → natively editable 16:9 `.pptx` with provenance notes
- `labclaw_scan_project_evidence` — Read-only extraction of Git diffs, metrics, PNG charts, crash logs & local citations
- `labclaw_verify_file_citations` — Audit `.bib` / `.tex` / `.md` for fabricated DOIs, title mismatches & retractions
- `labclaw_search_verify_papers` — Free OpenAlex/arXiv retrieval + retraction filter + GB/T 7714 / APA 7th / BibTeX export
- `labclaw_read_paper_fulltext` — arXiv official HTML first (preserving equations & tables), falling back to PDF
- `labclaw_run_experiment` — Guarded local Python execution with traceback & failing-line diagnostics

---

## Usage Mode 3 — Full BYOK Autonomous Research CLI, Multi-File `--repo` Mode & Detached SSH GPU Runner

Want an autonomous, lid-close-resumable research loop with a hard USD budget ceiling? Pick any BYOK preset (`glm` | `deepseek` | `gemini` | `qwen` | `openai` | `claude` | `openrouter` | `ollama`):

```bash
mkdir my-study && cd my-study
labclaw init --preset gemini --name "KV Cache Study" --author "Your Name" --lab "AI Lab"
export GEMINI_API_KEY="AIza..."   # or ZHIPU_API_KEY / DEEPSEEK_API_KEY / DASHSCOPE_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY
labclaw config doctor

# Free zero-token literature search & GB/T 7714 / APA 7th / BibTeX citation export
labclaw lit "kv cache compression" --top-k 3 --no-llm --format gbt7714

# Run inside an EXISTING multi-file Git/PyTorch repo via isolated Git Worktree (your main repo stays 100% untouched!)
# Archives unified diff to experiments/<exp_id>/changes.patch for one-line `git apply`
labclaw exp "Test 4-bit KV quant" --repo ./my-pytorch-repo --cmd "python eval.py"
labclaw run "Optimize KV quantization recall on LongBench" --repo ./my-pytorch-repo --max-budget 0.30 --auto-approve --ppt

# Or full 5-phase autonomous standalone workflow (literature -> plan -> experiment -> analyze -> ppt)
labclaw run "Compare KV cache retention ratios on synthetic recall & latency" \
  --max-budget 0.20 --auto-approve --ppt

# Closed your laptop, hit Wi-Fi drop, hit --max-budget, or hit step cap?
labclaw resume                       # zero wasted tokens
labclaw resume --max-budget 0.50     # lift PAUSED_BUDGET cap
labclaw resume --skip-phase          # skip a stuck phase cleanly to analyze/ppt
```

### No-Docker Local & Detached SSH

`labclaw` uses native system `ssh` (inheriting `~/.ssh/config`, `ProxyJump`, and `ssh-agent`) + bidirectional `rsync`/`scp` fallback (including pure-stdlib `tar.gz` + `scp` worktree upload on Windows / `rsync`-free clusters) with a POSIX `setsid`/`nohup` wrapper so **GPU jobs survive laptop lid-close** and silent OOM kills (`SIGKILL`) are detected automatically:

```bash
labclaw config ssh-test lab-gpu
labclaw run "Sweep sparse retention ratios on 32k context" --repo ./my-pytorch-repo --ssh lab-gpu --max-budget 1.0 --ppt
```

---

## CLI Reference

| Command | Description |
| --- | --- |
| `labclaw demo [--lang zh\|en]` | Zero-key offline 3-second showcase generating a real 16:9 weekly `.pptx` |
| `labclaw weekly [DIR] [--days 7 --cite-style ... --template ...]` | Scan any existing project repo (git, metrics, figures, crash logs, `.bib`/PDF) → `.pptx` |
| `labclaw verify <FILE> [--json]` | Live-audit DOIs, arXiv IDs & BibTeX entries for fabrications, mismatches & retractions |
| `labclaw mcp [--cwd DIR]` | Launch zero-dependency JSON-RPC 2.0 MCP Server over stdio |
| `labclaw init [--preset ...]` | Initialize a `.labclaw/` BYOK workspace (SQLite WAL + artifact dirs) |
| `labclaw lit "<query>" [--no-llm --format gbt7714\|apa7\|bibtex]` | Free OpenAlex/arXiv search, DOI/retraction verification & HTML/PDF reading |
| `labclaw exp "<title>" [--script ... \| --repo DIR --cmd ... \| --ssh ...]` | Run standalone script OR isolated Git worktree multi-file repo experiment (locally or SSH) |
| `labclaw run "<goal>" [--repo DIR --ssh ... --max-budget ... --ppt]` | Staged 5-phase autonomous research loop with budget, step & worktree isolation |
| `labclaw resume [run_id] [--max-budget ... --skip-phase]` | Zero-waste recovery from sleep, network drops, remote jobs, or budget/step pauses |
| `labclaw status [--run id] [--failures]` | Inspect run progress, checkpointed steps, token spend, remote jobs & failures |
| `labclaw ppt [--days 7 --cite-style ... --template ...]` | Generate weekly `.pptx` from `.labclaw/state.db` SQLite evidence |
| `labclaw config doctor` / `ssh-test <host>` | Verify BYOK env vars, local tools, and SSH `rsync`/`scp` readiness |

---

## Development & Tests

```bash
uv sync
uv run ruff check src tests
uv run pytest -v
uv build
```

## License

**GNU Affero General Public License v3.0 (AGPL-3.0-or-later)** — Copyright © 2026 Tony Hu ([Kiwi392251](https://github.com/Kiwi392251)). See [LICENSE](LICENSE) and [NOTICE](NOTICE).

- Free and open-source for researchers, students, labs, and open-source projects.
- Under AGPL-3.0 Section 13, anyone who modifies `labclaw` and offers it as a hosted/SaaS/wrapper service must disclose the full corresponding source code under AGPL-3.0 and preserve attribution.
- For closed-source commercial licensing inquiries, open a discussion or issue on [Kiwi392251/labclaw](https://github.com/Kiwi392251/labclaw).
