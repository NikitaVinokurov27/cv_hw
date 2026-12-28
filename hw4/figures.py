"""Графики обучения и выдача top-5 для тестовых запросов."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageOps


def learning_curves(run, output):
    with (run / "history.csv").open(newline="") as stream:
        history = list(csv.DictReader(stream))
    baseline = json.loads((run / "validation.json").read_text())["models"]["A"]["map"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
    for name, style in zip("BCD", ("o-", "x--", "+:")):
        rows = [row for row in history if row["name"] == name]
        epochs = [int(row["epoch"]) for row in rows]
        for ax, column in zip(axes, ("map", "active")):
            ax.plot(epochs, [float(row[column]) for row in rows], style, label=name)
    axes[0].axhline(baseline, color="0.4", linestyle="--", label="A")
    axes[1].set_ylim(0, 1.05)
    for ax, ylabel in zip(axes, ("mAP на val", "Доля активных триплетов")):
        ax.set(xlabel="Эпоха", ylabel=ylabel, xticks=epochs)
        ax.grid(alpha=0.25)
        ax.legend()
    fig.savefig(output / "learning_curves.png", dpi=150)
    plt.close(fig)


def example_grid(data, run, output):
    selected = json.loads((run / "test.json").read_text())["selected"]
    examples = json.loads((run / "examples.json").read_text())
    fig, axes = plt.subplots(len(examples) * 2, 6, figsize=(10, 2.8 * len(examples)),
                             layout="constrained")
    for i, example in enumerate(examples):
        for j, name in enumerate(("A", selected)):
            row = axes[2 * i + j]
            hits = [entry["relevant"] for entry in example[name]]
            for ax, entry in zip(row, [example["query"], *example[name]]):
                with Image.open(data / entry["path"]) as image:
                    ax.imshow(ImageOps.contain(image.convert("RGB"), (200, 125)))
                ax.axis("off")
            row[0].set_title(f"Запрос {i + 1} · {name}\n{example['query']['image_id']}",
                             fontsize=8)
            for k, (ax, entry, hit) in enumerate(zip(row[1:], example[name], hits), start=1):
                ax.set_title(f"{k}. {entry['image_id']}\n{entry['score']:.3f}",
                             color="#176b38" if hit else "#a82832", fontsize=7)
    fig.savefig(output / "test_queries.jpg", dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    learning_curves(args.run, args.output)
    example_grid(args.data, args.run, args.output)
