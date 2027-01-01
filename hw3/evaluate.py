"""Проверка сохранённых весов и примеры на валидационной части."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from model import SmallUNet
from train import batches, save_json
from voc import VOID, VOCPairs, normalized


def learning_curves(run, output):
    with (run / "history.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    specs = [("train_loss", "Лосс обучения"), ("val_bce", "BCE на val"), ("miou", "mIoU на val")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), layout="constrained")
    for name in "ABC":
        group = [row for row in rows if row["variant"] == name]
        epochs = [int(row["epoch"]) for row in group]
        for ax, (field, label) in zip(axes, specs, strict=True):
            ax.plot(epochs, [float(row[field]) for row in group], "o-", label=name)
            ax.set(xlabel="Эпоха", ylabel=label, xticks=epochs)
            ax.grid(alpha=0.25)
    for ax in axes:
        ax.legend()
    fig.savefig(output / "curves.png", dpi=150)
    plt.close(fig)


@torch.no_grad()
def predict(val, checkpoint, batch_size):
    model = SmallUNet().to(memory_format=torch.channels_last).eval()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    results = []
    for indices in batches(torch.arange(len(val)), batch_size):
        images, _ = val.batch(indices)
        results.append(model(normalized(images)) >= 0)
    return torch.cat(results)


def object_iou(prediction, truth, valid):
    intersection = (prediction & truth & valid).sum(dim=(-2, -1))
    union = ((prediction | truth) & valid).sum(dim=(-2, -1))
    return intersection / union.clamp(min=1)


def verify_and_draw(val, run, output, batch_size):
    scores = json.loads((run / "best.json").read_text())
    truth, valid = val.masks == 1, val.masks != VOID
    predictions = {name: predict(val, run / f"{name}.pt", batch_size) for name in "ABC"}
    by_image = {}
    verified = {}
    for name, mask in predictions.items():
        by_image[name] = object_iou(mask, truth, valid)
        total = {}
        for label, pred, target in (("foreground", mask, truth), ("background", ~mask, ~truth)):
            inter = int((pred & target & valid).sum())
            union = int(((pred | target) & valid).sum())
            total[f"iou_{label}"] = inter / union
        total["miou"] = (total["iou_foreground"] + total["iou_background"]) / 2
        for key in total:
            np.testing.assert_allclose(total[key], scores[name][key], rtol=0, atol=1e-12)
        verified[name] = {"epoch": scores[name]["epoch"], **total}
        print(f"{name}: веса эпохи {scores[name]['epoch']}, проверен mIoU {total['miou']:.4f}")
    save_json(output / "verified.json", verified)

    fraction = truth.sum(dim=(-2, -1)) / valid.sum(dim=(-2, -1))
    eligible = torch.nonzero((fraction > 0.06) & (fraction < 0.7)).flatten()
    ranked = eligible[torch.argsort(by_image["C"][eligible], stable=True)]
    examples = ranked[torch.linspace(0.02, 0.98, 5).mul(len(ranked) - 1).long()].tolist()

    fig, axes = plt.subplots(5, 5, figsize=(10, 10.1), layout="constrained")
    rows = []
    for i, index in enumerate(examples):
        axes[i, 0].imshow(val.images[index])
        axes[i, 0].set_title(val.ids[index], fontsize=9)
        axes[i, 1].imshow(torch.where(valid[index], truth[index].float(), 0.4),
                          cmap="gray", vmin=0, vmax=1)
        axes[i, 1].set_title("Разметка", fontsize=9)
        row = {"id": val.ids[index], "foreground_fraction": float(fraction[index]), "iou": {}}
        for column, name in enumerate("ABC", start=2):
            mask = torch.where(valid[index], predictions[name][index].float(), 0.4)
            score = float(by_image[name][index])
            axes[i, column].imshow(mask, cmap="gray", vmin=0, vmax=1)
            axes[i, column].set_title(f"{name} · IoU {score:.2f}", fontsize=9)
            row["iou"][name] = score
        rows.append(row)
        for ax in axes[i]:
            ax.axis("off")
    fig.savefig(output / "examples.jpg", dpi=145)
    plt.close(fig)
    save_json(output / "examples.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    config = json.loads((args.run / "config.json").read_text())
    val = VOCPairs(args.data, "val", config["size"])
    if val.split_sha256 != config["val_sha256"]:
        raise ValueError("Разбиение val отличается от использованного при обучении")
    args.output.mkdir(parents=True, exist_ok=True)
    verify_and_draw(val, args.run, args.output, config["batch_size"])
    learning_curves(args.run, args.output)
