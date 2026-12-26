"""Offline sample experiment script for labclaw local/SSH verification.

Generates structured metrics (metrics.json) and a clean PNG chart (artifacts/ablation_curve.png)
using only Pillow + standard library (no heavy scientific deps required for smoke tests).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

from PIL import Image, ImageDraw


def main() -> None:
    exp_dir = Path(os.environ.get("LABCLAW_EXP_DIR", ".")).resolve()
    artifacts_dir = exp_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = Path(os.environ.get("LABCLAW_METRICS_PATH", exp_dir / "metrics.json"))

    # Synthetic ablation curve: sparsity ratio vs accuracy & latency
    ratios = [0.1, 0.25, 0.5, 0.75, 1.0]
    accuracies = [round(0.71 + 0.21 * (1 - math.exp(-3.2 * r)), 4) for r in ratios]
    latencies_ms = [round(18.0 + 95.0 * (r**1.4), 2) for r in ratios]

    metrics = {
        "best_accuracy": max(accuracies),
        "best_ratio": ratios[accuracies.index(max(accuracies))],
        "pareto_ratio_0.5_accuracy": accuracies[2],
        "pareto_ratio_0.5_latency_ms": latencies_ms[2],
        "speedup_at_0.5": round(latencies_ms[-1] / latencies_ms[2], 2),
        "sweep": [
            {"ratio": r, "accuracy": a, "latency_ms": lat}
            for r, a, lat in zip(ratios, accuracies, latencies_ms, strict=True)
        ],
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Render a clean academic-looking chart into artifacts/ablation_curve.png
    w, h = 900, 520
    img = Image.new("RGB", (w, h), (250, 251, 253))
    draw = ImageDraw.Draw(img)

    margin_l, margin_r, margin_t, margin_b = 90, 60, 60, 80
    plot_w = w - margin_l - margin_r
    plot_h = h - margin_t - margin_b

    # Axes
    draw.line([(margin_l, margin_t), (margin_l, h - margin_b)], fill=(27, 54, 93), width=3)
    draw.line([(margin_l, h - margin_b), (w - margin_r, h - margin_b)], fill=(27, 54, 93), width=3)

    # Grid lines
    for i in range(1, 5):
        y = margin_t + int(plot_h * i / 5)
        draw.line([(margin_l, y), (w - margin_r, y)], fill=(220, 226, 234), width=1)

    # Plot accuracy points
    points: list[tuple[int, int]] = []
    for r, acc in zip(ratios, accuracies, strict=True):
        x = margin_l + int(r * plot_w)
        norm_y = (acc - 0.65) / 0.35
        y = (h - margin_b) - int(max(0.0, min(1.0, norm_y)) * plot_h)
        points.append((x, y))

    draw.line(points, fill=(43, 108, 176), width=4)
    for x, y in points:
        draw.ellipse([(x - 6, y - 6), (x + 6, y + 6)], fill=(27, 54, 93))

    draw.text((margin_l, 20), "Sparsity Ratio vs Validation Accuracy (Synthetic Ablation)", fill=(27, 54, 93))
    draw.text((margin_l + plot_w // 2 - 40, h - 40), "Retention Ratio", fill=(74, 85, 104))
    draw.text((15, margin_t + plot_h // 2), "Acc", fill=(74, 85, 104))

    out_png = artifacts_dir / "ablation_curve.png"
    img.save(out_png)
    print(f"Completed ablation experiment. Best accuracy={metrics['best_accuracy']} saved to {out_png}")


if __name__ == "__main__":
    main()
