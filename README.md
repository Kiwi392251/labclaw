<div align="center">

# `labclaw`

**Lightweight, Open-Source, BYOK AI Research Agent CLI**<br>
*An open-source, local-first alternative to ClawsGO Science — built for researchers with a laptop, a cheap API key, and a university GPU server.*

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Zero Docker](https://img.shields.io/badge/Docker-Not%20Required-1B365D.svg)](#no-docker-local--detached-ssh)
[![Dependencies: 7](https://img.shields.io/badge/runtime%20deps-7%20lightweight%20pkgs-2B6CB0.svg)](pyproject.toml)

**Zero Cloud Subscription · Two-Layer Anti-Hallucination · Lid-Close Zero-Waste Resume · One-Click Academic Group-Meeting `.pptx`**

</div>

---

### Real Run Output — 5 Autonomous Phases, 3 Blocked Hallucinations, 9-Slide PPTX, Total Cost: **`$0.0299` (≈ ¥0.21)**

<p align="center">
  <img src="docs/assets/pptx_showcase.png" alt="labclaw auto-generated 9-slide academic group meeting PPTX showcase" width="100%" />
</p>

<p align="center">
  <img src="docs/assets/terminal_proof.svg" alt="labclaw live terminal run showing $0.0299 cost, 39/40 verified papers, and 3 blocked ungrounded claims" width="100%" />
</p>

---

## Why `labclaw`?

Most commercial AI research platforms lock you into opaque cloud VMs and steep monthly plans; most open-source weekend scripts hallucinate DOIs, require root Docker on university clusters, and burn your API balance whenever Wi-Fi drops.

`labclaw` solves the exact daily pain points of graduate students and computational researchers:

| Pain Point | How `labclaw` v0.1 Solves It |
| --- | --- |
| **Fake Papers & Fabricated Numbers** | **Two-Layer Anti-Hallucination**: Layer 1 live-verifies every paper against **Crossref / OpenAlex / arXiv** (enforcing title similarity `>= 0.75`); Layer 2 requires verbatim `evidence_snippet` quotes checked against cached **arXiv official HTML** (preserving tables & original TeX equations via `lxml.html`, falling back to `pypdf`), blocking *"real paper, fake numbers"* before they ever reach your BibTeX or slides. |
| **Laptop Lid-Close / Wi-Fi Drops** | **SQLite WAL Step-Wise Checkpointing**: Every LLM turn, tool call, and message is persisted atomically in `.labclaw/state.db`. Network drops (`PAUSED_NETWORK`) or Ctrl+C (`PAUSED_USER`) pause cleanly; `labclaw resume` picks up at the exact next step with **zero wasted tokens**. |
| **Runaway API Bills** | **Hard Budget Circuit-Breaker**: Pre-flight & post-flight token accounting against built-in + custom model pricing tables. Hit `--max-budget 0.50`? `labclaw` checkpoints `PAUSED_BUDGET` instead of draining your card; raise the cap anytime and `resume`. |
| **No Root / No Docker on Lab GPUs** | **Docker-Free Local + Detached SSH**: Runs locally in isolated project `venv`s with tiered safety guardrails (`rm -rf`, path traversal, and `~/.ssh` reads are hard-blocked). On lab GPU servers, invokes native `ssh` (inheriting `~/.ssh/config`, `ProxyJump`, and `ssh-agent`) + bidirectional `rsync`/`scp` fallback (works on macOS, Linux, and native Windows OpenSSH) with a POSIX `nohup`/`setsid` wrapper so **GPU jobs keep running after you close your laptop**. |
| **Friday Night Group-Meeting Slides** | **One-Click Academic `.pptx`**: `labclaw ppt --days 7` aggregates the past week's verified papers, grounded claims, experiment figures, metrics, and **honest failure post-mortems** into a deterministic 16:9 academic deck with verified DOI footnotes and speaker notes (`--lang zh\|en`, `--template`, or zero-token `--no-llm`). |
| **Vendor Lock-In / Bloat** | **Pure-`httpx` BYOK (7 Runtime Deps)**: No LangChain, no LiteLLM, no Paramiko, no Docker SDK. Native presets for **OpenAI, DeepSeek, Zhipu GLM, Anthropic Claude, OpenRouter, and local Ollama/vLLM** with SSE streaming for reasoning models. API keys stay strictly in env vars. |

---

## 30-Second Quickstart

Requires **Python 3.11+**.

### Install

```bash
# Once published to PyPI:
pip install labclaw
# or run without installing:
uvx labclaw --version

# Or install from source right now:
git clone https://github.com/Kiwi392251/labclaw.git && cd labclaw
uv sync
```

### 1. Initialize a Research Workspace with One-Click Model Preset

Pick any BYOK preset: `glm` | `deepseek` | `openai` | `claude` | `openrouter` | `ollama`:

```bash
mkdir my-study && cd my-study

# Example A: DeepSeek
labclaw init --preset deepseek --name "KV Cache Study" --author "Your Name" --lab "AI Lab"
export DEEPSEEK_API_KEY="sk-..."

# Example B: Zhipu GLM-5.3-Flash (~¥0.2 per full 5-phase run, streaming + low reasoning pre-configured)
labclaw init --preset glm --name "KV Cache Study" --author "Your Name" --lab "AI Lab"
export ZHIPU_API_KEY="your-key.secret"

# Example C: OpenAI / Claude / Local Ollama
labclaw init --preset openai    # export OPENAI_API_KEY="sk-..."
labclaw init --preset claude    # export ANTHROPIC_API_KEY="sk-ant-..."
labclaw init --preset ollama    # local http://localhost:11434/v1, no key needed
```

Verify your environment:

```bash
labclaw config doctor
```

### 2. Run End-to-End (or Zero-Token Mode First!)

```bash
# Try zero-token mode first (costs $0.00 — free OpenAlex/arXiv + live DOI check + HTML/PDF download):
labclaw lit "kv cache compression" --top-k 3 --no-llm
labclaw ppt --days 7 --lang en --no-llm

# Or run the full 5-phase autonomous workflow with a strict USD cap:
labclaw run "Compare KV cache retention ratios on synthetic recall & latency" \
  --max-budget 0.20 \
  --ppt

# Closed your laptop, lost Wi-Fi, pressed Ctrl+C, or hit --max-budget?
labclaw resume                       # reconnect & continue with zero wasted spend
labclaw resume --max-budget 0.50     # lift PAUSED_BUDGET cap and continue
```

---

## No-Docker Local & Detached SSH Execution

`labclaw` uses your native system `ssh`, so `~/.ssh/config` aliases, `ProxyJump` university bastions, MFA/keys, and `ssh-agent` work out of the box:

```sshconfig
# ~/.ssh/config
Host lab-gpu
    HostName 10.0.12.88
    User student
    ProxyJump bastion.university.edu
    IdentityFile ~/.ssh/id_ed25519
    ControlMaster auto
    ControlPath ~/.ssh/cm-%r@%h:%p
    ControlPersist 10m
```

Verify connectivity and sync transport (`rsync` if available on both sides, automatic Windows-safe relative-path `scp` fallback otherwise):

```bash
labclaw config ssh-test lab-gpu
labclaw run "Sweep sparse retention ratios on 32k context" --ssh lab-gpu --max-budget 1.0 --ppt
```

When you close your laptop mid-training, the detached POSIX wrapper (`_labclaw_run.sh`) keeps the remote GPU process alive, writes `status`/`exit_code`/`metrics.json`/`artifacts/`, and detects silent OOM kills (`SIGKILL`). Running `labclaw resume` the next morning reconnects, syncs logs and figures back into `experiments/`, and resumes the state machine automatically.

---

## Git-Style Workspace Layout

Every research topic stays cleanly self-contained inside your project folder:

```text
my-study/
├── .labclaw/
│   ├── config.toml            # Model preset, budget, SSH host (never stores API keys)
│   └── state.db               # SQLite WAL checkpoints, citation ledger & budget ledger
├── papers/
│   ├── library.bib            # Strictly verified BibTeX entries only
│   ├── digest.md              # Grounded summaries & verbatim evidence snippets
│   └── pdfs/                  # Cached arXiv HTML markdown & fallback PDFs
├── experiments/
│   └── exp_<id>/
│       ├── script.py          # Experiment script
│       ├── metrics.json       # Structured quantitative results
│       ├── stdout.log / stderr.log
│       └── artifacts/         # Auto-registered .png figures & .csv tables
└── reports/
    ├── run_<id>.md            # Citation-audited research log
    └── group_meeting_*.pptx   # 16:9 academic group-meeting slides
```

---

## CLI Reference

| Command | Description |
| --- | --- |
| `labclaw init [--preset ...]` | Initialize a local `.labclaw/` research workspace with one-click model preset |
| `labclaw config doctor` | Check BYOK env vars and local `ssh` / `rsync` / `scp` / `uv` availability |
| `labclaw config ssh-test <host>` | Verify non-interactive SSH connectivity & `rsync`/`scp` transport |
| `labclaw lit "<query>" [--no-llm]` | Search OpenAlex & arXiv, live-verify DOIs/arXiv IDs, fetch Top-K HTML/PDF |
| `labclaw exp "<title>" [--script ... --ssh ...]` | Run an existing script or bounded experiment debug loop locally or over SSH |
| `labclaw run "<goal>" [--ssh ... --max-budget ... --ppt]` | Run staged state machine (`literature -> plan -> experiment -> analyze -> ppt`) |
| `labclaw resume [run_id] [--max-budget ...]` | Recover from sleep/network drop/SSH wait/budget pause with zero wasted spend |
| `labclaw status [--run id] [--failures]` | Inspect run progress, checkpointed steps, token spend, remote jobs & failures |
| `labclaw ppt [--days 7 --lang zh\|en --template ... --no-llm]` | Generate weekly academic group-meeting `.pptx` from SQLite evidence |

---

## v0.1 Scope & Roadmap

`labclaw` is intentionally lightweight and transparent about what v0.1 does well today vs. what comes next:

- **What v0.1 excels at today**: Free CS/AI/math/physics literature discovery & live DOI/arXiv verification, arXiv HTML full-text reading with verbatim `evidence_snippet` grounding, standalone local/SSH experiment scripts with lid-close recovery, hard USD budget protection, and weekly 16:9 academic `.pptx` slide generation.
- **Planned for v0.2+** *(PRs and Issues welcome!)*:
  - Running experiments directly inside existing multi-file Git/PyTorch repositories (diff-aware edits + W&B/TensorBoard ingestion)
  - Optional local browser workbench (`labclaw ui`) sharing the same `.labclaw/state.db`
  - Zotero library sync & PubMed/Semantic Scholar literature adapters
  - Slurm / PBS cluster job submission alongside plain SSH

---

## Development & Publishing to PyPI

```bash
uv sync
uv run ruff check src tests
uv run pytest -v
uv build   # builds dist/labclaw-0.1.0.tar.gz and dist/labclaw-0.1.0-py3-none-any.whl
```

To publish `v0.1.0` to PyPI:
1. Configure PyPI Trusted Publishing with [.github/workflows/release.yml](.github/workflows/release.yml) and publish a GitHub Release tagged `v0.1.0`, or run `uv publish` locally with a PyPI API token.

## License

MIT — see [LICENSE](LICENSE).
