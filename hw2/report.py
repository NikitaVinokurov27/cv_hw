import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image
from torchvision import tv_tensors
from torchvision.transforms import InterpolationMode
from torchvision.transforms.v2 import functional as F

from data import BallDataset, IMAGE_SIZE, split_annotations


LABELS = {"pretrained": "С весами COCO", "scratch": "С нуля"}
COLORS = {"pretrained": "#2166ac", "scratch": "#b45f06"}
SCORE_THRESHOLD = 0.30


def match_boxes(truth, predicted):
    matched = set()
    correct = []
    for box in predicted:
        intersection = np.maximum(0, np.minimum(truth[:, 2:], box[2:]) - np.maximum(truth[:, :2], box[:2]))
        intersection = intersection.prod(axis=1)
        union = (truth[:, 2:] - truth[:, :2]).prod(axis=1) + (box[2:] - box[:2]).prod() - intersection
        iou = intersection / np.maximum(union, 1e-10)
        if matched:
            iou[list(matched)] = 0
        index = int(np.argmax(iou)) if len(iou) else -1
        found = index >= 0 and iou[index] >= 0.5
        correct.append(bool(found))
        if found:
            matched.add(index)
    return correct, matched


def image_result(record, score_threshold=SCORE_THRESHOLD):
    order = sorted((i for i, score in enumerate(record["scores"]) if score >= score_threshold),
                   key=lambda i: record["scores"][i], reverse=True)
    truth = np.array(record["boxes"]).reshape(-1, 4)
    predicted = np.array([record["predictions"][i] for i in order]).reshape(-1, 4)
    scores = [record["scores"][i] for i in order]
    correct, matched = match_boxes(truth, predicted)
    small = np.flatnonzero(((truth[:, 2:] - truth[:, :2]) <= 0.05 * IMAGE_SIZE).all(axis=1))
    return {
        "name": record["name"], "truth": truth, "predicted": predicted, "scores": scores,
        "correct": correct, "tp": len(matched), "fp": len(predicted) - len(matched),
        "fn": len(truth) - len(matched), "small_count": len(small), "small_misses": len(set(small) - matched),
    }


def count_errors(records):
    return {key: sum(item[key] for item in records)
            for key in ("tp", "fp", "fn", "small_count", "small_misses")}


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def draw_curves(histories, output):
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.55), layout="constrained")
    for name in LABELS:
        history = histories[name]
        epochs = [int(row["epoch"]) for row in history]
        for ax, metric, title in zip(axes, ("train_loss", "ap", "ap50"),
                                    ("Loss на train", "mAP на dev", "AP50 на dev")):
            ax.plot(epochs, [float(row[metric]) for row in history],
                    "o-", color=COLORS[name], label=LABELS[name], linewidth=2)
            ax.set(title=title, xlabel="Эпоха", xticks=epochs)
    for ax in axes:
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
    for ax in axes[1:]:
        ax.set_ylim(bottom=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
    fig.savefig(output, dpi=150)
    plt.close(fig)


def pick_examples(records):
    remaining = list(records.values())
    choices = []
    for score in (
        lambda item: (item["tp"] > 0 and item["fp"] == item["fn"] == 0, item["tp"], -item["fp"] - item["fn"]),
        lambda item: (item["fn"] > 0, item["tp"] == 0, item["small_misses"] > 0, -item["fp"]),
        lambda item: (max((s for s, ok in zip(item["scores"], item["correct"]) if not ok), default=-1), item["tp"]),
    ):
        if not remaining:
            break
        selected = max(remaining, key=score)
        choices.append(selected["name"])
        remaining = [row for row in remaining if row["name"] != selected["name"]]
    return choices


def add_box(ax, box, color, label=None, dashed=False):
    x1, y1, x2, y2 = box
    ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, linewidth=1.6,
                           edgecolor=color, linestyle="--" if dashed else "-"))
    if label is not None:
        ax.text(x1, max(0, y1 - 3), label, fontsize=6.5, color="black",
                bbox={"facecolor": color, "edgecolor": "none", "alpha": 0.85, "pad": 1})


def draw_augmentations(data_root, seed, output):
    train, _, _ = split_annotations(data_root, seed)
    name = "oi5_ball/3193.jpg"
    if name not in train:
        name = next(iter(train))
    image, target = BallDataset(data_root, {name: train[name]})[0]
    image = F.to_image(image)
    boxes = tv_tensors.BoundingBoxes(target["boxes"], format="XYXY", canvas_size=(IMAGE_SIZE, IMAGE_SIZE))

    # Фиксированные значения из диапазонов обучающих аугментаций.
    changed_color = F.adjust_brightness(image, 1.22)
    changed_color = F.adjust_contrast(changed_color, 0.84)
    changed_color = F.adjust_saturation(changed_color, 1.18)
    affine = {"angle": -7, "translate": [10, -5], "scale": 0.94, "shear": [0, 0]}
    moved_image = F.affine(F.horizontal_flip(image), interpolation=InterpolationMode.BILINEAR, **affine)
    moved_boxes = F.clamp_bounding_boxes(F.affine(F.horizontal_flip(boxes), **affine))

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.10)
    for ax, title, frame, frame_boxes in zip(
        axes,
        (f"Исходный кадр · {Path(name).name}", "Яркость, контраст и насыщенность", "Отражение и аффинное преобразование"),
        (image, changed_color, moved_image),
        (boxes, boxes, moved_boxes),
    ):
        ax.imshow(frame.permute(1, 2, 0).numpy())
        for box in frame_boxes.tolist():
            add_box(ax, box, "#70ff64", dashed=True)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.savefig(output, dpi=135)
    plt.close(fig)


def draw_predictions(results, choices, data_root, output):
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 7.55), layout="constrained")
    for ax in axes.flat:
        ax.axis("off")
    for row, name in zip(axes, LABELS):
        for ax, filename in zip(row, choices):
            item = results[name][filename]
            with Image.open(data_root / filename) as source:
                image = source.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
            ax.imshow(image)
            for box in item["truth"]:
                add_box(ax, box, "#70ff64", dashed=True)
            for box, score, correct in zip(item["predicted"][:10], item["scores"][:10], item["correct"][:10]):
                add_box(ax, box, "#5ab8ff" if correct else "#ff9d26", label=f"{score:.2f}")
            ax.set_title(f"{LABELS[name]} · {Path(filename).name}", fontsize=9)
    legend = [
        Line2D([], [], color="#34a52c", linestyle="--", label="Разметка"),
        Line2D([], [], color="#328bd0", label="Совпало по IoU ≥ 0,5"),
        Line2D([], [], color="#cf7508", label="FP по исходной разметке"),
    ]
    fig.legend(handles=legend, loc="outside lower center", ncols=3, frameon=False, fontsize=9)
    fig.savefig(output, dpi=145)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Собрать таблицы и рисунки для ДЗ 2")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    histories, results = {}, {}
    test_rows, score_rows = [], []
    lower_threshold = 0.25
    for name in LABELS:
        run = args.runs / name
        with (run / "history.csv").open(encoding="utf-8") as file:
            histories[name] = list(csv.DictReader(file))
        metrics = json.loads((run / "test.json").read_text(encoding="utf-8"))
        predictions = json.loads((run / "predictions.json").read_text(encoding="utf-8"))
        records = [image_result(record) for record in predictions]
        results[name] = {item["name"]: item for item in records}
        counts = count_errors(records)
        test_rows.append({"experiment": name, **metrics, "score_threshold": SCORE_THRESHOLD, **counts})
        lower_counts = count_errors([image_result(record, lower_threshold) for record in predictions])
        score_rows.extend([
            {"experiment": name, "score_threshold": SCORE_THRESHOLD, **counts},
            {"experiment": name, "score_threshold": lower_threshold, **lower_counts},
        ])
    choices = pick_examples(results["pretrained"])
    save_csv(args.output / "history.csv", [{"experiment": name, **row}
             for name, history in histories.items() for row in history])
    save_csv(args.output / "test.csv", test_rows)
    save_csv(args.output / "score_thresholds.csv", score_rows)
    config = (args.runs / "config.json").read_bytes()
    (args.output / "config.json").write_bytes(config)
    diagnostics = {name: [{key: results[name][file][key] for key in ("name", "tp", "fp", "fn")}
                          for file in choices] for name in LABELS}
    (args.output / "examples.json").write_text(json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8")
    draw_augmentations(args.data, json.loads(config)["seed"], args.output / "augmentations.png")
    draw_curves(histories, args.output / "curves.png")
    draw_predictions(results, choices, args.data, args.output / "detections.png")
    for row in test_rows:
        print(row)


if __name__ == "__main__":
    main()
