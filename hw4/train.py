"""Запуски A–D на одном разбиении Oxford-IIIT Pet."""
import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torchvision.models import ResNet18_Weights

from data import SEED, TRAIN_TRANSFORM, PetDataset, make_manifest, pk_batches
from model import Embedding, backbone, mine, squared_distances, triplet_loss
from retrieval import exact_search, metrics

EVAL_TRANSFORM = ResNet18_Weights.IMAGENET1K_V1.transforms()


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def load_batch(dataset, indexes):
    images, labels, image_ids = zip(*(dataset[index] for index in indexes))
    inputs = torch.stack(images).contiguous(memory_format=torch.channels_last)
    return inputs, torch.tensor(labels), image_ids


@torch.no_grad()
def extract_stem(stem, root, rows):
    dataset = PetDataset(root, rows, EVAL_TRANSFORM)
    return [stem(load_batch(dataset, range(i, min(i + 32, len(dataset))))[0])
            for i in range(0, len(dataset), 32)]


@torch.no_grad()
def embed(model, batches):
    model.eval()
    vectors = torch.cat([model(batch) for batch in batches]).numpy()
    assert np.isfinite(vectors).all()
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
    return vectors


def validate(model, batches, rows):
    vectors = embed(model, batches)
    labels = np.array([row["class_id"] for row in rows])
    query = np.array([row["role"] == "query" for row in rows])
    _, indexes = exact_search(vectors[query], vectors[~query])
    return metrics(indexes, labels[query], labels[~query])[0]


def verify_sampler_and_loss(rows):
    indexes = next(pk_batches(rows, 1, SEED))
    assert indexes == next(pk_batches(rows, 1, SEED))
    assert len({rows[i]["image_id"] for i in indexes}) == 32
    assert sorted(np.unique([rows[i]["class_id"] for i in indexes], return_counts=True)[1]) == [4] * 8

    vectors = torch.tensor([[1., 0.], [1., 0.], [0., 1.], [-1., 0.]])
    distances = squared_distances(vectors)
    torch.testing.assert_close(distances, distances.T)
    torch.testing.assert_close(distances.diag(), torch.zeros(4))
    assert (distances >= 0).all()
    labels = torch.tensor([1, 1, 2, 2])
    positive, negative = mine(distances, labels, "hard")
    torch.testing.assert_close(positive, torch.tensor([0., 0., 2., 2.]))
    torch.testing.assert_close(negative, torch.tensor([2., 2., 2., 4.]))
    loss, active = triplet_loss(positive, negative)
    torch.testing.assert_close(loss, torch.tensor(0.05))
    torch.testing.assert_close(active, torch.tensor(0.25))
    sample_a = mine(distances, labels, "random", torch.Generator().manual_seed(SEED))
    sample_b = mine(distances, labels, "random", torch.Generator().manual_seed(SEED))
    for left, right in zip(sample_a, sample_b):
        torch.testing.assert_close(left, right)


def train_step(model, optimizer, features, labels, mining, rng, check_updates):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    distances = squared_distances(model(features))
    pos, neg = mine(distances, labels, mining, rng)
    loss, fraction = triplet_loss(pos, neg)
    loss.backward()
    if check_updates:
        parameters = [model.head.weight]
        if model.tune:
            parameters.append(model.layer4[0].conv1.weight)
        assert all(weight.grad is not None and weight.grad.abs().max().item() > 0
                   for weight in parameters)
        before = [weight.detach().clone() for weight in parameters]
    optimizer.step()
    if check_updates:
        assert all(not torch.equal(old, new) for old, new in zip(before, parameters))
    return loss.item(), fraction.item()


def run(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)
    args.output.mkdir(parents=True, exist_ok=True)
    rows, data_summary = make_manifest(args.data, args.output / "manifest.csv")
    save_json(args.output / "dataset.json", data_summary)
    train_rows = [row for row in rows if row["split"] == "train"]
    train_dataset = PetDataset(args.data, train_rows, TRAIN_TRANSFORM)
    val_rows = [row for row in rows if row["split"] == "val"]
    verify_sampler_and_loss(train_rows)
    print("Манифест и проверки sampler/loss готовы", flush=True)

    digest = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    if not digest.startswith("f37072fd"):
        raise ValueError(f"Контрольная сумма ResNet18 не совпадает: {digest}")
    stem, layer4 = backbone(args.weights)
    stem.to(memory_format=torch.channels_last)
    layer4.to(memory_format=torch.channels_last)
    models = {
        name: Embedding(copy.deepcopy(layer4), name != "A", name == "D")
        for name in "ABCD"
    }
    for name in "CD":
        models[name].head.load_state_dict(models["B"].head.state_dict())
    modes = {"B": "random", "C": "hard", "D": "hard"}
    optimizers = {}
    for name in modes:
        model = models[name]
        groups = [{"params": model.head.parameters(), "lr": 1e-3}]
        if model.tune:
            groups.append({"params": model.layer4.parameters(), "lr": 1e-4})
        optimizers[name] = torch.optim.AdamW(groups, weight_decay=1e-4)

    config = {
        "seed": SEED, "epochs": args.epochs, "steps_per_epoch": args.steps,
        "torch": torch.__version__, "device": "cpu", "threads": args.threads,
        "weights_sha256": digest, "manifest_sha256": hashlib.sha256(
            (args.output / "manifest.csv").read_bytes()
        ).hexdigest(),
        "p": 8, "k": 4, "margin": 0.2, "train_crop": 112, "eval_crop": 224,
        "head_lr": 1e-3, "layer4_lr": 1e-4, "weight_decay": 1e-4, "mining": modes,
        "models": {
            name: {"dim": 512 if name == "A" else 128,
                   "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad)}
            for name, model in models.items()
        },
    }
    save_json(args.output / "config.json", config)
    val_features = extract_stem(stem, args.data, val_rows)
    print("Извлечены признаки val", flush=True)
    best = {"A": {"epoch": 0, **validate(models["A"], val_features, val_rows)}}
    print("A", best["A"], flush=True)
    torch.save(models["A"].state_dict(), args.output / "A.pt")

    columns = ("name", "epoch", "loss", "active", "recall_1", "recall_5", "map")
    rng = torch.Generator().manual_seed(SEED)
    with (args.output / "history.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            torch.manual_seed(SEED + epoch)
            sums = {name: np.zeros(2) for name in modes}
            for step, indexes in enumerate(pk_batches(train_rows, args.steps, SEED + epoch)):
                images, labels, image_ids = load_batch(train_dataset, indexes)
                first_step = epoch == 1 and step == 0
                if first_step:
                    assert image_ids == tuple(train_rows[i]["image_id"] for i in indexes)
                with torch.no_grad():
                    features = stem(images)
                for name, mode in modes.items():
                    sums[name] += train_step(models[name], optimizers[name], features,
                                             labels, mode, rng, first_step)
                if (step + 1) % 10 == 0:
                    print(f"Эпоха {epoch}, шаг {step + 1}/{args.steps}", flush=True)

            for name in modes:
                scores = validate(models[name], val_features, val_rows)
                loss, active = sums[name] / args.steps
                writer.writerow(dict(name=name, epoch=epoch, loss=loss, active=active, **scores))
                print(name, epoch, scores, flush=True)
                if name not in best or scores["map"] > best[name]["map"]:
                    best[name] = dict(epoch=epoch, **scores)
                    torch.save(models[name].state_dict(), args.output / f"{name}.pt")
            stream.flush()
    selected = max(modes, key=lambda name: best[name]["map"])
    save_json(args.output / "validation.json", {"models": best, "selected": selected})
    print("Выбрана по val:", selected, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.epochs, args.steps, args.threads) < 1:
        parser.error("epochs, steps и threads должны быть положительными")
    run(args)
