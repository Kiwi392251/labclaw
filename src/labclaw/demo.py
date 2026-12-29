"""Zero-key, fully offline 3-second showcase demo for `labclaw demo`."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Literal

from PIL import Image, ImageDraw

from labclaw.ppt.package import save_deck_package
from labclaw.ppt.planner import plan_deck_spec
from labclaw.ppt.renderer import render_deck_to_pptx
from labclaw.ppt.scanner import scan_project_directory


def _render_demo_pareto_png(out_path: Path) -> None:
    """Render a crisp, academic-style retention-vs-recall & latency chart using Pillow only."""
    w, h = 960, 560
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    # Plot area box
    left, top, right, bottom = 100, 75, 890, 465
    draw.rectangle([left, top, right, bottom], outline=(200, 210, 224), width=2)

    # Horizontal grid lines
    for i in range(1, 5):
        y = top + int((bottom - top) * i / 5)
        draw.line([(left, y), (right, y)], fill=(235, 240, 246), width=1)

    # Title & axes captions
    draw.text((left, 24), "KV Cache Compression: Recall Accuracy vs Retention Ratio (INT4 + Sinks)", fill=(27, 54, 93))
    draw.text((left, 48), "Observed synthetic sweep (runs/exp_03_quant_4bit/metrics.json)", fill=(100, 116, 139))
    draw.text((415, 505), "KV Retention Ratio (0.1 -> 1.0)", fill=(51, 65, 85))
    draw.text((16, 255), "Recall / Speedup", fill=(51, 65, 85))

    # Data points: (retention, recall, norm_speedup)
    points = [
        (0.10, 0.78, 0.92),
        (0.20, 0.87, 0.84),
        (0.35, 0.915, 0.71),
        (0.50, 0.931, 0.58),
        (0.75, 0.939, 0.36),
        (1.00, 0.942, 0.18),
    ]

    def _xy(ret: float, val: float) -> tuple[int, int]:
        px = left + int((ret - 0.05) / 1.0 * (right - left))
        py = bottom - int((val - 0.10) / 0.95 * (bottom - top))
        return px, max(top + 8, min(bottom - 8, py))

    recall_pts = [_xy(r, acc) for r, acc, _ in points]
    speed_pts = [_xy(r, sp) for r, _, sp in points]

    # Draw recall curve (academic navy/blue)
    for a, b in zip(recall_pts, recall_pts[1:], strict=False):
        draw.line([a, b], fill=(27, 54, 93), width=4)
    for (px, py), (ret, acc, _) in zip(recall_pts, points, strict=True):
        draw.ellipse([px - 6, py - 6, px + 6, py + 6], fill=(43, 108, 176), outline=(255, 255, 255), width=2)
        draw.text((px - 18, py - 22), f"{acc:.3f}", fill=(27, 54, 93))
        draw.text((px - 12, bottom + 10), f"{ret:.2f}", fill=(71, 85, 105))

    # Draw speedup curve (warm amber)
    for a, b in zip(speed_pts, speed_pts[1:], strict=False):
        draw.line([a, b], fill=(192, 86, 33), width=3)
    for px, py in speed_pts:
        draw.rectangle([px - 5, py - 5, px + 5, py + 5], fill=(221, 107, 32), outline=(255, 255, 255), width=1)

    # Highlight sweet spot at retention=0.50 (place label cleanly in open space below the curve)
    sx, sy = recall_pts[3]
    draw.ellipse([sx - 12, sy - 12, sx + 12, sy + 12], outline=(155, 44, 44), width=2)
    draw.text((sx - 35, sy + 20), "Sweet Spot: 0.931 recall @ 2.22x speedup", fill=(155, 44, 44))

    # Legend box
    draw.rectangle([620, 92, 872, 152], fill=(248, 250, 252), outline=(203, 213, 225), width=1)
    draw.line([(635, 112), (668, 112)], fill=(27, 54, 93), width=4)
    draw.text((678, 104), "Recall Accuracy (INT4+Sinks)", fill=(27, 54, 93))
    draw.line([(635, 134), (668, 134)], fill=(192, 86, 33), width=3)
    draw.text((678, 126), "Normalized Latency Gain", fill=(192, 86, 33))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")


def _init_demo_git_history(demo_root: Path) -> None:
    if shutil.which("git") is None:
        return
    git_env = {
        "GIT_AUTHOR_NAME": "Demo Researcher",
        "GIT_AUTHOR_EMAIL": "researcher@labclaw.local",
        "GIT_COMMITTER_NAME": "Demo Researcher",
        "GIT_COMMITTER_EMAIL": "researcher@labclaw.local",
    }

    def _git(*args: str) -> None:
        subprocess.run(
            ["git", "-C", str(demo_root), *args],
            check=False,
            capture_output=True,
            text=True,
            env={**os.environ, **git_env},
        )

    _git("init", "-q")
    (demo_root / "src").mkdir(exist_ok=True)
    (demo_root / "configs").mkdir(exist_ok=True)

    (demo_root / "src" / "eval_kv.py").write_text(
        "def evaluate_kv(retention=1.0, bits=16):\n    return {'recall_acc': 0.942, 'latency_ms': 48.5}\n",
        encoding="utf-8",
    )
    (demo_root / "configs" / "base.yaml").write_text("retention: 1.0\nquant_bits: 16\nsink_tokens: 0\n", encoding="utf-8")
    _git("add", "src/eval_kv.py", "configs/base.yaml")
    _git("commit", "-q", "-m", "feat: add FP16 KV-cache baseline evaluation")

    (demo_root / "configs" / "evict_8x.yaml").write_text(
        "retention: 0.125\nquant_bits: 16\nsink_tokens: 0\nbatch_size: 64\n",
        encoding="utf-8",
    )
    _git("add", "configs/evict_8x.yaml")
    _git("commit", "-q", "-m", "exp: try aggressive 8x token eviction (triggered GPU OOM)")

    (demo_root / "src" / "eval_kv.py").write_text(
        "def evaluate_kv(retention=0.5, bits=4, sink_tokens=4):\n"
        "    return {'recall_acc': 0.931, 'latency_ms': 21.8, 'speedup': 2.22}\n",
        encoding="utf-8",
    )
    (demo_root / "configs" / "quant_4bit.yaml").write_text(
        "retention: 0.5\nquant_bits: 4\nsink_tokens: 4\nbatch_size: 16\n",
        encoding="utf-8",
    )
    _git("add", "src/eval_kv.py", "configs/quant_4bit.yaml")
    _git("commit", "-q", "-m", "fix: switch to INT4 group quantization + 4 attention sinks (2.22x speedup)")


def create_demo_project(target_dir: Path) -> Path:
    """Populate a realistic miniature research repo with git commits, metrics, figures, crashes & BibTeX."""
    demo_root = target_dir.resolve()
    if demo_root.exists():
        shutil.rmtree(demo_root)
    demo_root.mkdir(parents=True, exist_ok=True)

    _init_demo_git_history(demo_root)

    # 1) Completed baseline & improved experiments
    exp1 = demo_root / "runs" / "exp_01_fp16_baseline"
    exp1.mkdir(parents=True, exist_ok=True)
    (exp1 / "metrics.json").write_text(
        json.dumps({"recall_acc": 0.942, "latency_ms": 48.5, "kv_memory_gb": 14.2, "speedup": 1.0}, indent=2),
        encoding="utf-8",
    )

    exp3 = demo_root / "runs" / "exp_03_int4_sinks"
    exp3.mkdir(parents=True, exist_ok=True)
    (exp3 / "metrics.json").write_text(
        json.dumps({"recall_acc": 0.931, "latency_ms": 21.8, "kv_memory_gb": 3.9, "speedup": 2.22}, indent=2),
        encoding="utf-8",
    )
    _render_demo_pareto_png(exp3 / "pareto_retention_curve.png")

    # 2) Failed runs: OOM crash log + NaN numerical divergence
    exp2 = demo_root / "runs" / "exp_02_evict_8x_oom"
    exp2.mkdir(parents=True, exist_ok=True)
    (exp2 / "script.py").write_text(
        "import math\n# Simulated batch=64 KV cache stress script\nbatch_size = 64\n"
        "def run_decode(bs):\n    raise RuntimeError('CUDA out of memory')\nrun_decode(batch_size)\n",
        encoding="utf-8",
    )
    (exp2 / "stderr.log").write_text(
        "Traceback (most recent call last):\n"
        '  File "runs/exp_02_evict_8x_oom/script.py", line 6, in <module>\n'
        "    run_decode(batch_size)\n"
        '  File "runs/exp_02_evict_8x_oom/script.py", line 5, in run_decode\n'
        "    raise RuntimeError('CUDA out of memory')\n"
        "torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 4.50 GiB (GPU 0; 24.00 GiB total capacity)\n",
        encoding="utf-8",
    )

    exp4 = demo_root / "runs" / "exp_04_fp8_unscaled_nan"
    exp4.mkdir(parents=True, exist_ok=True)
    (exp4 / "metrics.json").write_text(
        json.dumps({"loss": "NaN", "recall_acc": 0.0}, indent=2),
        encoding="utf-8",
    )

    # 3) Local bibliography including 2 real papers + 1 deliberately retracted paper to showcase Retraction Guard
    papers_dir = demo_root / "papers"
    papers_dir.mkdir(exist_ok=True)
    (papers_dir / "references.bib").write_text(
        """@inproceedings{xiao2024_streamingllm,
  title = {Efficient Streaming Language Models with Attention Sinks},
  author = {Guangxuan Xiao and Yuandong Tian and Beidi Chen and Song Han and Mike Lewis},
  year = {2024},
  booktitle = {ICLR},
  eprint = {2309.17453},
  archivePrefix = {arXiv},
  abstract = {Preserving initial attention sink tokens enables infinite-length streaming generation without perplexity collapse.}
}

@inproceedings{zhang2023_h2o,
  title = {H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models},
  author = {Zhenyu Zhang and Ying Sheng and Tianyi Zhou and Tianlong Chen},
  year = {2023},
  booktitle = {NeurIPS},
  eprint = {2306.14048},
  archivePrefix = {arXiv},
  abstract = {Attention scores are >95% sparse during decoding; retaining a small set of heavy-hitter tokens preserves accuracy while reducing latency up to 1.9x.}
}

@article{demo2025_retracted_sample,
  title = {Claimed 100x Lossless Infinite KV Compression (Demo Retracted Notice)},
  author = {Anonymous Demo},
  year = {2025},
  journal = {Retracted Journal Notice},
  doi = {10.9999/retracted.demo.2025},
  abstract = {Retracted notice: synthetic demo entry showing labclaw blocking retracted papers from slide citations.}
}
""",
        encoding="utf-8",
    )

    return demo_root


def run_offline_demo(
    target_dir: Path,
    *,
    lang: Literal["zh", "en"] = "zh",
    cite_style: Literal["apa7", "gbt7714", "ieee"] = "ieee",
    theme: str = "academic_blue",
    logo_path: Path | None = None,
) -> dict[str, Any]:
    """Create a sample research repo and generate a complete 16:9 weekly group-meeting PPTX offline."""
    demo_root = create_demo_project(target_dir)
    bundle = scan_project_directory(
        demo_root,
        days=7,
        verify_online=False,
        cite_style=cite_style,
        project_name="KV Cache 量化压缩周报 Demo" if lang == "zh" else "KV Cache Quantization Weekly Demo",
        author="Demo Researcher",
        lab_name="Systems Research Group",
    )
    deck, warnings = plan_deck_spec(bundle, repo=None, lang=lang, use_llm=False)
    out_pptx = demo_root / "group_meeting_demo.pptx"
    render_deck_to_pptx(deck, bundle, repo=None, output_path=out_pptx, theme=theme, logo_path=logo_path)
    spec_path = save_deck_package(deck, bundle, pptx_path=out_pptx, theme=theme, logo_path=logo_path)
    return {
        "demo_dir": str(demo_root),
        "pptx_path": str(out_pptx),
        "spec_path": str(spec_path),
        "slide_count": len(deck.slides),
        "kpis": bundle.kpis,
        "warnings": warnings,
    }
