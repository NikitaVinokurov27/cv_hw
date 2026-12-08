import argparse
import csv
import hashlib
import io
import json
import math
import os
import random
import time
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch
import torchvision
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.utils.data import DataLoader
from torchvision.models.detection import SSDLite320_MobileNet_V3_Large_Weights, ssdlite320_mobilenet_v3_large
from torchvision.ops import box_convert

from data import BallDataset, IMAGE_SIZE, collate_batch, split_annotations


EXPERIMENTS = ("pretrained", "scratch")


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_model(pretrained=False):
    model = ssdlite320_mobilenet_v3_large(
        weights=None,
        weights_backbone=None,
        num_classes=2,
        detections_per_img=100,
        topk_candidates=200,
    )
    if pretrained:
        weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
        state = weights.get_state_dict(progress=False, check_hash=True)
        categories = weights.meta["categories"]
        labels = [0, categories.index("sports ball")]
        # Отдельные выходы каждого якоря для фона и sports ball из COCO.
        for index in range(len(model.head.classification_head.module_list)):
            for kind in ("weight", "bias"):
                key = f"head.classification_head.module_list.{index}.1.{kind}"
                tensor = state[key]
                state[key] = tensor.reshape(-1, len(categories), *tensor.shape[1:])[:, labels].flatten(0, 1)
        model.load_state_dict(state)
    return model


def loader(data, args, device, training=False, epoch=0):
    return DataLoader(
        data, batch_size=args.batch_size, shuffle=training,
        drop_last=training and len(data) % args.batch_size == 1,
        collate_fn=collate_batch, num_workers=args.workers,
        pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(args.seed + epoch),
    )


def coco_metrics(images, annotations, predictions):
    with redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = {"info": {}, "images": images, "annotations": annotations,
                      "categories": [{"id": 1, "name": "Ball"}]}
        gt.createIndex()
        if predictions:
            detected = gt.loadRes(predictions)
        else:
            detected = COCO()
            detected.dataset = {**gt.dataset, "annotations": []}
            detected.createIndex()
        evaluation = COCOeval(gt, detected, "bbox")
        evaluation.evaluate()
        evaluation.accumulate()
        evaluation.summarize()
    return dict(zip(("ap", "ap50", "ap75", "ap_small", "ap_medium", "ap_large"),
                    map(float, evaluation.stats[:6])))


@torch.inference_mode()
def evaluate(model, dataloader, device):
    model.eval()
    images, annotations, predictions, examples = [], [], [], []
    for batch, targets in dataloader:
        output = model([image.to(device) for image in batch])
        for record, forecast in zip(targets, output):
            img_id = record["image_id"]
            h, w = record["original_size"]
            scale = torch.tensor([w, h, w, h]) / IMAGE_SIZE
            images.append({"id": img_id, "width": w, "height": h})
            gt = box_convert(record["boxes"] * scale, "xyxy", "xywh").tolist()
            for box in gt:
                annotations.append({"id": len(annotations) + 1, "image_id": img_id, "category_id": 1,
                                    "bbox": box, "area": box[2] * box[3], "iscrowd": 0})
            pred_boxes = forecast["boxes"].cpu()
            scores = forecast["scores"].cpu().tolist()
            for box, score in zip(box_convert(pred_boxes * scale, "xyxy", "xywh").tolist(), scores):
                predictions.append({"image_id": img_id, "category_id": 1, "bbox": box, "score": score})
            examples.append({"name": record["name"], "boxes": record["boxes"].tolist(),
                             "predictions": pred_boxes.tolist(), "scores": scores})
    return coco_metrics(images, annotations, predictions), examples


def lr_factor(step, batches, epochs):
    warmup = min(100, max(1, batches - 1))
    if step < warmup:
        return 0.1 + 0.9 * step / warmup
    fraction = (step - warmup) / max(1, batches * epochs - warmup)
    return 0.1 + 0.45 * (1 + math.cos(math.pi * min(fraction, 1)))


def train_epoch(model, dataloader, optimizer, scheduler, device):
    model.train()
    accumulated = 0.0
    count = 0
    for images, targets in dataloader:
        images = [image.to(device, non_blocking=True) for image in images]
        targets = [
            {key: record[key].to(device, non_blocking=True) for key in ("boxes", "labels")}
            for record in targets
        ]
        optimizer.zero_grad(set_to_none=True)
        parts = model(images, targets)
        loss = sum(parts.values())
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Нечисловой loss на шаге {scheduler.last_epoch}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        optimizer.step()
        scheduler.step()
        accumulated += float(loss.detach()) * len(images)
        count += len(images)
        if scheduler.last_epoch % 100 == 0:
            print(f"  batch {count}/{len(dataloader.dataset)} фото · loss {accumulated/count:.4f}", flush=True)
    return accumulated / count


def save_checkpoint(path, payload):
    temporary = path.with_suffix(".part")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def write_json(path, data):
    temporary = path.with_suffix(".part")
    temporary.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def write_csv(path, rows):
    temporary = path.with_suffix(".part")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def run_experiment(name, data, config, args, device):
    directory = args.output / name
    directory.mkdir(parents=True, exist_ok=True)
    check_path = directory / "last.pt"
    seed_all(args.seed)
    model = make_model(pretrained=name == "pretrained").to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    num_batches = len(loader(data["train"], args, device, training=True))
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: lr_factor(step, num_batches, args.epochs))
    dev = loader(data["dev"], args, device)
    history, best, best_weights = [], None, None
    if check_path.exists():
        state = torch.load(check_path, map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise ValueError(f"Параметры изменились. Для нового запуска укажите другую папку: {directory}")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        history, best, best_weights = state["history"], state["best"], state["best_weights"]
        print(f"{name}: продолжение с эпохи {len(history)+1}", flush=True)

    for epoch in range(len(history) + 1, args.epochs + 1):
        seed_all(args.seed + epoch)
        print(f"{name}: эпоха {epoch}/{args.epochs}", flush=True)
        start = time.monotonic()
        loss = train_epoch(model, loader(data["train"], args, device, training=True, epoch=epoch),
                           opt, scheduler, device)
        metrics, _ = evaluate(model, dev, device)
        row = {"epoch": epoch, "train_loss": loss, **metrics, "seconds": time.monotonic() - start}
        history.append(row)
        if best is None or row["ap"] > best["ap"]:
            best = row
            best_weights = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        save_checkpoint(check_path, {"config": config, "model": model.state_dict(),
                                      "optimizer": opt.state_dict(), "scheduler": scheduler.state_dict(),
                                      "history": history, "best": best, "best_weights": best_weights})
        write_csv(directory / "history.csv", history)
        print(f"{name} · {epoch}/{args.epochs} · loss {loss:.4f} · "
              f"dev mAP {metrics['ap']:.4f} · AP50 {metrics['ap50']:.4f} · {row['seconds']:.0f} c", flush=True)

    write_csv(directory / "history.csv", history)
    metrics_path, predictions_path = directory / "test.json", directory / "predictions.json"
    best_path = directory / "best.pt"
    if all(p.is_file() for p in (metrics_path, predictions_path, best_path)):
        return
    model.load_state_dict(best_weights)
    metrics, examples = evaluate(model, loader(data["test"], args, device), device)
    save_checkpoint(best_path, {"model": best_weights, "best_epoch": best["epoch"], "config": config})
    write_json(predictions_path, examples)
    write_json(metrics_path, {"best_epoch": best["epoch"], **metrics})
    print(f"{name} · test · эпоха {best['epoch']} · mAP {metrics['ap']:.4f} · AP50 {metrics['ap50']:.4f}",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description="ДЗ 2. Детекция мячей")
    parser.add_argument("--data", type=Path, required=True, help="Папка с oi5_ball и JSON")
    parser.add_argument("--output", type=Path, required=True, help="Папка результатов и весов")
    parser.add_argument("--experiment", choices=(*EXPERIMENTS, "both"), default="both")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--cpu-threads", type=int, default=3)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.batch_size < 2 or args.epochs < 1:
        parser.error("Нужны batch-size ≥ 2 и epochs ≥ 1")
    if args.workers < 0 or args.cpu_threads < 1 or args.lr <= 0:
        parser.error("Нужны workers ≥ 0, cpu-threads ≥ 1 и lr > 0")
    torch.set_num_threads(args.cpu_threads)
    torch.set_num_interop_threads(1)
    device = torch.device(args.device)
    train, dev, test = split_annotations(args.data, args.seed)
    data = {"train": BallDataset(args.data, train, training=True),
            "dev": BallDataset(args.data, dev), "test": BallDataset(args.data, test)}
    config = {"seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size,
              "workers": args.workers, "cpu_threads": args.cpu_threads, "learning_rate": args.lr,
              "device": str(device), "torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
              "split_sizes": {key: len(value) for key, value in data.items()},
              "annotations_sha256": {split: hashlib.sha256(
                  (args.data / f"oi5_ball_filename_to_bbox_{split}.json").read_bytes()
              ).hexdigest() for split in ("train", "val")}}
    args.output.mkdir(parents=True, exist_ok=True)
    existing = args.output / "config.json"
    if existing.exists() and json.loads(existing.read_text(encoding="utf-8")) != config:
        raise ValueError("Параметры изменились. Укажите новую папку через --output.")
    write_json(existing, config)
    print(f"Device: {device}. Фото: {config['split_sizes']}", flush=True)
    for name in EXPERIMENTS if args.experiment == "both" else (args.experiment,):
        run_experiment(name, data, config, args, device)


if __name__ == "__main__":
    main()
