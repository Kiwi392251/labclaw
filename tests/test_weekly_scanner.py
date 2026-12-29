"""Tests for Evidence-First project directory scanner & `labclaw weekly` (zero-init PPTX)."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from typer.testing import CliRunner

from labclaw.cli import app
from labclaw.ppt.scanner import scan_project_directory

runner = CliRunner()


def _create_sample_research_repo(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    git_env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Alice",
        "GIT_AUTHOR_EMAIL": "alice@lab.edu",
        "GIT_COMMITTER_NAME": "Alice",
        "GIT_COMMITTER_EMAIL": "alice@lab.edu",
    }
    subprocess.run(["git", "-C", str(root), "init", "-q"], check=True, env=git_env)
    (root / "train.py").write_text("lr = 1e-3\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(root), "add", "train.py"], check=True, env=git_env)
    subprocess.run(["git", "-C", str(root), "commit", "-q", "-m", "feat: baseline model"], check=True, env=git_env)

    (root / "train.py").write_text("lr = 3e-4\nquant_bits = 4\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(root), "add", "train.py"], check=True, env=git_env)
    subprocess.run(["git", "-C", str(root), "commit", "-q", "-m", "exp: lower lr and enable 4-bit quant"], check=True, env=git_env)

    # Experiment 1: metrics.json + valid figure + tiny icon that MUST be filtered out
    run1 = root / "runs" / "exp_quant_4bit"
    run1.mkdir(parents=True)
    (run1 / "metrics.json").write_text(
        json.dumps({"recall_acc": 0.931, "speedup": 2.22, "latency_ms": 21.8}),
        encoding="utf-8",
    )
    Image.new("RGB", (640, 400), (27, 54, 93)).save(run1 / "recall_curve.png")
    Image.new("RGB", (32, 32), (255, 0, 0)).save(root / "favicon.png")

    # Experiment 2: CSV results
    run2 = root / "runs" / "exp_csv_ablation"
    run2.mkdir(parents=True)
    (run2 / "ablation_results.csv").write_text(
        "step,recall_acc,latency_ms\n1,0.85,18.2\n2,0.912,20.4\n",
        encoding="utf-8",
    )

    # Failure log: CUDA OOM crash
    fail_run = root / "runs" / "exp_oom_crash"
    fail_run.mkdir(parents=True)
    (fail_run / "stderr.log").write_text(
        "Traceback (most recent call last):\n"
        '  File "script.py", line 14, in <module>\n'
        "    allocate_cache()\n"
        "torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 4.00 GiB\n",
        encoding="utf-8",
    )

    # Local bibliography with 1 normal + 1 retracted demo paper
    (root / "papers").mkdir()
    (root / "papers" / "refs.bib").write_text(
        """@inproceedings{xiao2024_sinks,
  title = {Efficient Streaming Language Models with Attention Sinks},
  author = {Guangxuan Xiao and Yuandong Tian and Beidi Chen and Song Han},
  year = {2024},
  booktitle = {ICLR},
  eprint = {2309.17453}
}

@article{bad2025_retracted,
  title = {Fabricated Infinite Compression Study},
  author = {Bad Actor},
  year = {2025},
  journal = {Retracted Journal},
  doi = {10.9999/fake.retracted}
}
""",
        encoding="utf-8",
    )


def test_scan_project_directory_extracts_git_metrics_figures_oom_and_retraction(tmp_path: Path) -> None:
    repo_dir = tmp_path / "ml_repo"
    _create_sample_research_repo(repo_dir)

    bundle = scan_project_directory(repo_dir, days=7, verify_online=False, cite_style="gbt7714")
    assert len(bundle.code_changes) == 2
    assert bundle.code_changes[0].message == "exp: lower lr and enable 4-bit quant"
    assert len(bundle.experiments) == 2
    assert len(bundle.figures) == 1  # favicon.png (32x32) filtered out!
    assert bundle.figures[0].path.endswith("recall_curve.png")
    assert len(bundle.papers) == 1
    assert bundle.papers[0].paper_id == "xiao2024_sinks"
    assert len(bundle.retracted_papers) == 1
    assert bundle.retracted_papers[0].paper_id == "bad2025_retracted"

    fail_cats = {f.category for f in bundle.failures}
    assert "oom" in fail_cats
    assert "citation_error" in fail_cats


def test_cli_weekly_generates_editable_pptx_with_git_diff_and_provenance_notes(tmp_path: Path) -> None:
    repo_dir = tmp_path / "ml_repo_cli"
    _create_sample_research_repo(repo_dir)
    out_pptx = tmp_path / "weekly_report.pptx"

    res = runner.invoke(
        app,
        [
            "weekly",
            str(repo_dir),
            "--days",
            "7",
            "--lang",
            "zh",
            "--cite-style",
            "gbt7714",
            "--offline",
            "--output",
            str(out_pptx),
        ],
    )
    assert res.exit_code == 0, res.output
    assert out_pptx.is_file()

    prs = Presentation(str(out_pptx))
    assert len(prs.slides) >= 7  # Cover + Overview + Git Diff + Lit + Figure + Metrics + Failure + Next

    all_text: list[str] = []
    all_notes: list[str] = []
    pic_count = 0
    for slide in prs.slides:
        if slide.has_notes_slide:
            all_notes.append(slide.notes_slide.notes_text_frame.text)
        for shape in slide.shapes:
            if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                pic_count += 1
            if shape.has_text_frame:
                all_text.append(shape.text_frame.text)
            if shape.has_table:
                for row in shape.table.rows:
                    for cell in row.cells:
                        all_text.append(cell.text)

    joined_text = "\n".join(all_text)
    joined_notes = "\n".join(all_notes)
    assert pic_count == 1
    assert "exp: lower lr and enable 4-bit quant" in joined_text
    assert "CUDA out of memory" in joined_text
    assert "RETRACTED" in joined_text
    assert "[Provenance]" in joined_notes
    assert "recall_curve.png" in joined_notes


def test_scanner_mines_free_text_training_logs_and_lab_notes_without_readme_noise(tmp_path: Path) -> None:
    repo_dir = tmp_path / "free_text_failures"
    repo_dir.mkdir()

    # 1) Plain training log without Python traceback (loss=nan + diverged)
    (repo_dir / "train.log").write_text(
        "step 100: loss=1.42\nstep 200: loss=nan, training diverged at lr=1e-2\n",
        encoding="utf-8",
    )
    # 2) Free-text Chinese/English experiment notes
    (repo_dir / "exp_notes.md").write_text(
        "# 本周实验记录\n"
        "- 昨晚跑 batch=64 时显存爆炸，需要开启 gradient checkpointing\n"
        "- 实验失败：未加 warmup 导致梯度爆炸不收敛\n"
        "- 今天顺利完成了基线评测\n",
        encoding="utf-8",
    )
    # 3) README mentioning OOM should NOT be falsely mined as a failure!
    (repo_dir / "README.md").write_text(
        "# Project\nThis project handles CUDA out of memory gracefully.\n",
        encoding="utf-8",
    )

    bundle = scan_project_directory(repo_dir, days=7, verify_online=False)
    cats = {f.category for f in bundle.failures}
    sources = {f.source_file for f in bundle.failures}
    assert "diverged" in cats
    assert "oom" in cats
    assert "train.log" in sources
    assert "exp_notes.md" in sources
    assert "README.md" not in sources
