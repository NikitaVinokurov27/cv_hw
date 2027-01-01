"""Три сравнимых прогона на официальных train и val VOC 2012."""
import argparse
import copy
import csv
import json
from pathlib import Path

import torch

from metrics import check_metrics, confusion, ious, loss_parts
from model import SmallUNet
from voc import VOID, VOCPairs, horizontal_flip, more_augmentations, normalized

VARIANTS = {
    "A": {"dice_weight": 0.0, "extra_augmentations": False},
    "B": {"dice_weight": 1.0, "extra_augmentations": False},
    "C": {"dice_weight": 1.0, "extra_augmentations": True},
}


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def batches(indices, batch_size):
    return indices.split(batch_size)


@torch.no_grad()
def evaluate(model, dataset, batch_size):
    model.eval()
    counts = torch.zeros(4, dtype=torch.int64)
    bce_sum = 0.0
    for indices in batches(torch.arange(len(dataset)), batch_size):
        images, labels = dataset.batch(indices)
        logits = model(normalized(images))
        counts += confusion(logits, labels)
        valid = int((labels != VOID).sum())
        bce_sum += float(loss_parts(logits, labels)[0]) * valid
    return {"val_bce": bce_sum / int(counts.sum()), **ious(counts)}


def train_batch(model, optimizer, images, labels, dice_weight):
    optimizer.zero_grad(set_to_none=True)
    bce, dice = loss_parts(model(images), labels)
    loss = bce + dice_weight * dice
    loss.backward()
    optimizer.step()
    return float(loss.detach())


def run(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    check_metrics()

    train = VOCPairs(args.data, "train", args.size)
    val = VOCPairs(args.data, "val", args.size)
    if set(train.ids) & set(val.ids):
        raise ValueError("Разбиения пересекаются")
    print(f"VOC 2012: train {len(train)}, val {len(val)}", flush=True)

    initial = SmallUNet().to(memory_format=torch.channels_last)
    models = {name: copy.deepcopy(initial) for name in VARIANTS}
    optimizers = {name: torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
                  for name, model in models.items()}
    schedulers = {name: torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=args.lr / 10)
                  for name, opt in optimizers.items()}
    config = {
        "seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size,
        "size": args.size, "lr": args.lr, "threads": args.threads, "torch": torch.__version__,
        "trainable_parameters": sum(p.numel() for p in initial.parameters()),
        "train": len(train), "val": len(val),
        "train_sha256": train.split_sha256, "val_sha256": val.split_sha256,
        "initialization": "random", "variants": VARIANTS,
    }
    save_json(args.output / "config.json", config)
    best = {}
    columns = ("variant", "epoch", "train_loss", "val_bce", "iou_foreground", "iou_background", "miou")
    with (args.output / "history.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            order_rng = torch.Generator().manual_seed(args.seed + epoch)
            aug_rng = torch.Generator().manual_seed(args.seed + 1000 + epoch)
            order = torch.randperm(len(train), generator=order_rng)
            losses = dict.fromkeys(VARIANTS, 0.0)
            for model in models.values():
                model.train()
            for step, indices in enumerate(batches(order, args.batch_size), 1):
                images, labels = train.batch(indices)
                horizontal_flip(images, labels, order_rng)
                plain = normalized(images)
                augmented = normalized(more_augmentations(images, aug_rng))
                for name, settings in VARIANTS.items():
                    inputs = augmented if settings["extra_augmentations"] else plain
                    losses[name] += len(indices) * train_batch(
                        models[name], optimizers[name], inputs, labels, settings["dice_weight"]
                    )
                if step % 25 == 0:
                    print(f"Эпоха {epoch}/{args.epochs}, батч {step}", flush=True)

            for name, model in models.items():
                scores = evaluate(model, val, args.batch_size)
                row = {"variant": name, "epoch": epoch, "train_loss": losses[name] / len(train), **scores}
                writer.writerow(row)
                print(f"{name}, эпоха {epoch}: mIoU {scores['miou']:.4f}, "
                      f"IoU объекта {scores['iou_foreground']:.4f}, BCE {scores['val_bce']:.4f}", flush=True)
                if name not in best or scores["miou"] > best[name]["miou"]:
                    best[name] = row
                    torch.save(model.state_dict(), args.output / f"{name}.pt")
                schedulers[name].step()
            stream.flush()
    save_json(args.output / "best.json", best)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Папка VOC2012")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.size, args.threads, args.lr) <= 0 or args.size < 32:
        parser.error("Нужны положительные гиперпараметры и размер изображения от 32")
    run(args)
