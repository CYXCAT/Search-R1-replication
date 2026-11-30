"""Plot training curves from one or more runs' metrics.jsonl.

    modal volume get search-r1-lora runs/grpo-main/metrics.jsonl runs/grpo-main/
    modal volume get search-r1-lora runs/ppo-main/metrics.jsonl runs/ppo-main/
    python scripts/plot_metrics.py runs/grpo-main runs/ppo-main -o curves.png
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

PANELS = ["reward/mean", "val/em", "rollout/n_search", "rollout/gen_len", "policy/entropy",
          "train/grad_norm", "grpo/zero_std_frac", "ppo/kl_penalty_mean", "train/kl_loss",
          "rollout/truncated_frac", "critic/explained_var", "gpu/peak_gib"]

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("-o", "--out", default="curves.png")
args = ap.parse_args()

runs = {Path(r).name: [json.loads(line) for line in open(Path(r) / "metrics.jsonl")] for r in args.runs}
keys = [k for k in PANELS if any(k in row for rows in runs.values() for row in rows)]
cols = 3
fig, axes = plt.subplots((len(keys) + cols - 1) // cols, cols, figsize=(5 * cols, 3 * ((len(keys) + cols - 1) // cols)))
for ax, key in zip(axes.flat, keys):
    for name, rows in runs.items():
        pts = [(r["step"], r[key]) for r in rows if key in r]
        if pts:
            ax.plot(*zip(*pts), marker="o" if key.startswith("val/") else None, ms=3, label=name)
    ax.set_title(key)
    ax.set_xlabel("step")
    ax.grid(alpha=0.3)
axes.flat[0].legend()
for ax in list(axes.flat)[len(keys):]:
    ax.axis("off")
fig.tight_layout()
fig.savefig(args.out, dpi=130)
print("wrote", args.out)
