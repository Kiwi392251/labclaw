<div align="center">

# `labclaw`

**Turn a Messy Week of Papers, Git Diffs, Experiment Figures & OOM Crashes into a Tutor-Ready 16:9 Group-Meeting `.pptx` in 10 Seconds.**<br>
*Evidence-First Academic Group-Meeting PPTX & Experiment Post-Mortem Engine — Standalone CLI, Zero-Key Offline Mode, or MCP & Skill for Claude Code / Cursor / Codex / Antigravity.*<br>
<sub>把一周散落的论文、Git 代码改动、实验真图与 OOM 崩溃日志，10 秒变成经得起导师拷问的学术组会 `.pptx`（零幻觉引文/指标 + 隔离 `--repo` 实验 + SSH GPU 断线存活）。</sub>

[![PyPI](https://img.shields.io/pypi/v/labclaw.svg)](https://pypi.org/project/labclaw/)
[![CI](https://github.com/Kiwi392251/labclaw/actions/workflows/ci.yml/badge.svg)](https://github.com/Kiwi392251/labclaw/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](LICENSE)
[![Zero Docker](https://img.shields.io/badge/Docker-Not%20Required-1B365D.svg)](#no-docker-local--detached-ssh)
[![Dependencies: 7](https://img.shields.io/badge/runtime%20deps-7%20lightweight%20pkgs-2B6CB0.svg)](pyproject.toml)

**Zero Hallucinated DOIs or Metrics · Retraction Blocker · Speaker-Notes Provenance · Custom Lab `.pptx` Masters · MCP + Skill + BYOK CLI**

</div>

---

### Try It in 3 Seconds — Zero API Keys, Zero Network, Real 16:9 `.pptx` Output

```bash
# Run immediately with uvx (no clone, no API key):
uvx labclaw demo --lang zh           # or --lang en

# Or install globally from PyPI:
pip install labclaw
labclaw demo --lang zh

# Or install from source:
git clone https://github.com/Kiwi392251/labclaw.git && cd labclaw && uv sync
uv run labclaw demo --lang zh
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

| What Goes Wrong on Thursday Night | How `labclaw` Solves It |
| --- | --- |
| **80% of the work is digging up files across 4 places** | **Evidence-First Directory Scanner (`labclaw weekly ./your-repo`)**: Point `labclaw` at *any* existing ML/science directory (no `init` required). It automatically mines the past 7 days of **`git log`/`diff`**, **`metrics.json`/CSV tables**, **real high-res PNG/JPG charts**, **OOM/NaN/traceback crash logs**, and **local `.bib`/PDFs**. |
| **AI fabricates metrics, DOIs, or fake charts in front of your advisor** | **Dual Anti-Hallucination & Full Provenance**: Every citation passes **Crossref + OpenAlex + arXiv** live identity, title-similarity (`>= 0.75`), and **Retraction Guard** checks; every experimental number passes deterministic **Metric Grounding (`metric_guard`)**; every slide's **Speaker Notes** embeds exact file paths, Git commit hashes, DOI links, and verbatim snippets so you can answer advisor follow-ups on the spot. |
| **Generic AI hides negative results & crashes** | **Honest Failure Post-Mortem Slides**: Automatically parses `stderr.log` / `slurm-*.err` tracebacks, `CUDA out of memory`, and `NaN` divergence into a dedicated burgundy **Failure Retrospective** slide with exact failing file/line numbers. |
| **Web PPT tools break lab templates or export uneditable images** | **University-Grade Editable `python-pptx`**: Pure-white projector canvas with top section navigation bar, Booktabs academic tables, bottom key-takeaway banners, 4 built-in themes (`academic_blue`, `academic_green`, `academic_purple`, `academic_crimson`), East Asian `<a:ea>` font slots, **GB/T 7714-2015 / APA 7th / IEEE** footnotes, and `--template your_lab_master.pptx`. |
| **Already using Claude Code / Cursor / Antigravity?** | **Zero-Dependency MCP Server (`labclaw mcp`) + `SKILL.md`**: Plug `labclaw` directly into your existing coding agent (no second API key!) as your deterministic verification & weekly PPTX backend — or run standalone BYOK with cheap models (~`$0.02`/run). |

---

## Usage Mode 1 — Point at Any Existing Research Repo (Zero Setup, `$0.00`)

Works on any Git/Python/ML project folder right now — no `labclaw init`, no API key required:

```bash
# Scan the past 7 days of your current project and build a 16:9 weekly group-meeting deck
labclaw weekly ./my-ml-project --days 7 --lang zh --cite-style gbt7714

# Pick a built-in university color theme, optional school/lab PNG logo, or custom PowerPoint master
labclaw weekly ./my-ml-project --days 7 --lang en --theme academic_purple --logo ./lab_logo.png --cite-style apa7
labclaw weekly ./my-ml-project --days 7 --lang en --cite-style apa7 --template lab_master.pptx

# Iteratively edit `<deck>.spec.json` (or via MCP `labclaw_edit_slide`) and re-render cleanly in <0.2s
labclaw render ./my-ml-project/group_meeting.spec.json --theme academic_green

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
- `labclaw_weekly_ppt` — Scan any project folder → natively editable 16:9 `.pptx` + `<deck>.spec.json` sidecar with provenance notes
- `labclaw_edit_slide` — Conversational surgical PPT editor (`update` / `insert` / `delete` / `move` / `retheme`) with Citation/Metric guards & instant `<0.2s` re-render
- `labclaw_render_deck_spec` — Re-validate and re-render a directly edited `*.spec.json` into 16:9 `.pptx`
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
labclaw run "Optimize KV quantization recall on LongBench" \
  --repo ./my-pytorch-repo --max-budget 0.30 --auto-approve --ppt
```

<details>
<summary><strong>Verified live <code>--repo</code> multi-file edit trace (GLM-5.3-Flash, 1m 03s, $0.0066 total spend)</strong></summary>

```text
Baseline (`python eval.py` before agent):  recall_acc=0.1588 | output_mse=0.9595 | kv_memory_ratio=0.25
Agent actions inside isolated Git worktree:
  - Read 5 repo files (`src/config.py`, `src/eviction.py`, `src/benchmark.py`, `eval.py`, `tests/test_eviction.py`)
  - Patched BOTH `src/config.py` (KEEP_SINK_TOKENS=4, SCORING_MODE="attn_value") and `src/eviction.py` (attn * ||v||)
  - Executed `python eval.py` -> recall_acc=0.9448 (+0.786), output_mse=0.0031 (-99.7%), speedup=4.0x
  - Exported clean 2-file `changes.patch` (`git apply --check` PASSED; original repo `git diff` 100% clean)
  - Generated 6-slide 16:9 group-meeting `.pptx` + editable `.spec.json` | Total spend: $0.0066 / $0.30
```

</details>

```bash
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
labclaw run "Sweep sparse retention ratios on 32k context" \
  --repo ./my-pytorch-repo --ssh lab-gpu --max-budget 1.0 --ppt
```

---

## CLI Reference

| Command | Description |
| --- | --- |
| `labclaw demo` | Zero-key offline 3-second showcase generating a real 16:9 weekly `.pptx` (`--lang zh\|en`, `--theme`) |
| `labclaw weekly [DIR]` | Scan any project repo (git, metrics, figures, crash logs, `.bib`/PDF) → `.pptx` + `.spec.json` (`--days`, `--theme`, `--logo`, `--cite-style`, `--template`) |
| `labclaw render <SPEC>` | Re-validate (Citation/Metric guards) and re-render an edited `*.spec.json` into 16:9 `.pptx` in <0.2s (`--theme`, `--logo`, `--cite-style`) |
| `labclaw verify <FILE>` | Live-audit DOIs, arXiv IDs & BibTeX entries for fabrications, mismatches & retractions (`--json`) |
| `labclaw mcp` | Launch zero-dependency JSON-RPC 2.0 MCP Server over stdio (`--cwd`) |
| `labclaw init` | Initialize a `.labclaw/` BYOK workspace (`--preset glm\|deepseek\|gemini\|qwen\|openai\|claude\|openrouter\|ollama`) |
| `labclaw lit "<query>"` | Free OpenAlex/arXiv retrieval (+ automatic Crossref full-discipline fallback on 429), DOI/retraction verification & HTML/PDF reading (`--no-llm`, `--format`) |
| `labclaw exp "<title>"` | Run standalone script (`--script`) or isolated Git worktree repo experiment (`--repo`, `--cmd`, `--ssh`) |
| `labclaw run "<goal>"` | Staged 5-phase autonomous research loop (`--repo`, `--ssh`, `--max-budget`, `--dry-run`, `--ppt`) |
| `labclaw resume [run_id]` | Zero-waste recovery from sleep, network drops, remote jobs, or budget/step pauses (`--max-budget`, `--skip-phase`) |
| `labclaw status` | Inspect run progress, checkpointed steps, token spend, remote jobs & failures (`--run`, `--failures`) |
| `labclaw ppt` | Generate weekly `.pptx` from `.labclaw/state.db` SQLite evidence (`--days`, `--theme`, `--cite-style`, `--template`) |
| `labclaw config doctor` | Verify BYOK env vars, local tools, and SSH `rsync`/`scp` readiness (`config ssh-test <host>`) |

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
