"""Grouped bar chart of Study nDCG for each system.

Paragraph and paper scores are read from data/metrics/study_{level}.json.
The chart is written next to this file as ndcg.pdf and ndcg.png.

Run from the repository root:
    python -m src.figures.ndcg
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.utils import METRICS_DIR

OUT_DIR = Path(__file__).resolve().parent

# Display order follows paragraph nDCG, highest first.
SYSTEMS = (
    ("qwen", "Qwen"),
    ("bm25", "BM25"),
    ("rewrite", "Rewrite"),
    ("dominant", "Dominant\nintent"),
    ("multi", "Multi-\nintent"),
    ("likelihood", "Likelihood"),
    ("hyde", "Answer\ngeneration"),
)


def load_ndcg(level):
    path = METRICS_DIR / f"study_{level}.json"
    scores = json.loads(path.read_text())["relevance_passes"]["relevant_or_partial"]["metrics"]
    return {key: scores[key]["ndcg"] for key, _ in SYSTEMS}


def draw(paragraph, paper):
    labels = [label for _, label in SYSTEMS]
    x = np.arange(len(SYSTEMS))
    width = 0.36

    fig, ax = plt.subplots(figsize=(13.333, 7.5))
    paragraph_bars = ax.bar(
        x - width / 2,
        [paragraph[key] for key, _ in SYSTEMS],
        width,
        label="Paragraph",
        color="#1f4e79",
    )
    paper_bars = ax.bar(
        x + width / 2,
        [paper[key] for key, _ in SYSTEMS],
        width,
        label="Paper",
        color="#7fb3d5",
    )

    for bars in (paragraph_bars, paper_bars):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=11,
                color="#1a1a1a",
            )

    ax.set_ylabel("nDCG")
    ax.set_title("Study nDCG by system")
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 0.88)
    ax.legend(frameon=False, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="x", length=0)
    ax.yaxis.grid(True, linestyle=":", linewidth=0.6, color="#b0b0b0")
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def main():
    paragraph = load_ndcg("paragraph")
    paper = load_ndcg("paper")
    fig = draw(paragraph, paper)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("ndcg.pdf", "ndcg.png"):
        fig.savefig(OUT_DIR / name, dpi=200)
        print(f"Saved {OUT_DIR / name}")


if __name__ == "__main__":
    main()
