from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    root = Path(__file__).resolve().parent
    json_path = root / "three_dataset_results.json"
    out_dir = root / "assets"
    out_dir.mkdir(parents=True, exist_ok=True)

    obj = json.loads(json_path.read_text(encoding="utf-8-sig"))
    datasets = obj["datasets"]
    shot_levels = obj["shot_levels"]

    fig, ax = plt.subplots(figsize=(10, 5.4))
    palette = ["#0f766e", "#2563eb", "#c2410c"]
    for color, ds in zip(palette, datasets):
        shots = [r["shot"] for r in ds["shot_results"]]
        accs = [r["best_acc"] for r in ds["shot_results"]]
        ax.plot(
            shots,
            accs,
            marker="o",
            linewidth=2.4,
            color=color,
            label=ds["spec"]["display_name"],
        )
        for x, y in zip(shots, accs):
            ax.annotate(
                f"{y:.1f}%",
                (x, y),
                textcoords="offset points",
                xytext=(0, 7),
                ha="center",
                fontsize=8,
                color=color,
            )
    ax.set_xscale("log")
    ax.set_xticks(shot_levels)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_xlabel("Shots per Class")
    ax.set_ylabel("Best Accuracy (%)")
    ax.set_title("Few-shot Accuracy Across Three Datasets", fontweight="bold")
    ax.grid(True, alpha=0.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "three_dataset_accuracy_compare.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, len(datasets), figsize=(17.5, 5.4))
    if len(datasets) == 1:
        axes = [axes]
    last_im = None
    for ax, ds in zip(axes, datasets):
        best = max(ds["shot_results"], key=lambda r: r["best_acc"])
        cm = np.asarray(best["confusion_matrix"], dtype=np.float32)
        cm_norm = cm / np.clip(cm.sum(axis=1, keepdims=True), 1e-8, None)
        last_im = ax.imshow(cm_norm, vmin=0.0, vmax=1.0, cmap="Blues")
        classes = ds["spec"]["classes"]
        ax.set_xticks(range(len(classes)))
        ax.set_yticks(range(len(classes)))
        ax.set_xticklabels(classes, rotation=35, ha="right", fontsize=8)
        ax.set_yticklabels(classes, fontsize=8)
        ax.set_title(
            f"{ds['spec']['display_name']}\n{best['shot']}-shot, {best['best_acc']:.1f}%",
            fontsize=10,
            fontweight="bold",
        )
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                val = cm_norm[i, j]
                if val > 0.04:
                    ax.text(
                        j,
                        i,
                        f"{val * 100:.0f}%",
                        ha="center",
                        va="center",
                        fontsize=7,
                        color="black",
                    )
    fig.colorbar(last_im, ax=axes, fraction=0.02, pad=0.02)
    fig.suptitle("Confusion Matrices at the Best Shot Level", fontweight="bold")
    fig.subplots_adjust(top=0.82, bottom=0.16, wspace=0.25)
    fig.savefig(out_dir / "three_dataset_confusion_compare.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    print(f"saved {out_dir}")


if __name__ == "__main__":
    main()
