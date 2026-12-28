"""Манифест Oxford-IIIT Pet и подготовка изображений."""
import csv
import hashlib
import random
from collections import Counter, defaultdict

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2

SEED = 42
FIELDS = ("image_id", "path", "class_id", "split", "role")
# Обрезанная и зеркальная версия того же кадра, замеченная при просмотре выдачи.
VISUAL_PAIRS = (("Bombay_113", "Bombay_75"),)
TRAIN_TRANSFORM = v2.Compose([
    v2.RandomResizedCrop(112, scale=(0.65, 1.0), antialias=True),
    v2.RandomHorizontalFlip(),
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])


def difference_hash(image):
    small = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    return int.from_bytes(np.packbits(small[:, 1:] > small[:, :-1]).tobytes(), "big")


def groups_by_hash(rows):
    parent = list(range(len(rows)))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for right, (_, fingerprint) in enumerate(rows):
        for left in range(right):
            if (fingerprint ^ rows[left][1]).bit_count() <= 4:
                parent[root(right)] = root(left)
    positions = {row["image_id"]: index for index, (row, _) in enumerate(rows)}
    for left_id, right_id in VISUAL_PAIRS:
        if left_id in positions and right_id in positions:
            parent[root(positions[right_id])] = root(positions[left_id])
    groups = defaultdict(list)
    for index, (row, _) in enumerate(rows):
        groups[root(index)].append((index, row))
    return groups.values()


def make_manifest(source, output):
    labels = {}
    for filename in ("trainval.txt", "test.txt"):
        for line in (source / "annotations" / filename).read_text().splitlines():
            if line.strip() and not line.startswith("#"):
                image_id, class_id, *_ = line.split()
                class_id = int(class_id)
                if image_id in labels and labels[image_id] != class_id:
                    raise ValueError(f"Метки конфликтуют: {image_id}")
                labels[image_id] = class_id

    classes = sorted(set(labels.values()))
    assert len(classes) == 37
    random.Random(SEED).shuffle(classes)
    split = dict(zip(classes, ["train"] * 23 + ["val"] * 7 + ["test"] * 7))

    by_class = defaultdict(list)
    dropped = defaultdict(list)
    seen = {}
    for image_id, class_id in sorted(labels.items()):
        path = f"images/{image_id}.jpg"
        try:
            content = (source / path).read_bytes()
            with Image.open(source / path) as image:
                image.load()
                fingerprint = difference_hash(image)
        except OSError:
            dropped["unreadable"].append(image_id)
            continue

        digest = hashlib.sha256(content).digest()
        if digest in seen:
            dropped["exact_duplicate"].append({"excluded": image_id, "kept": seen[digest]})
            continue
        seen[digest] = image_id
        by_class[class_id].append((dict(
            image_id=image_id, path=path, class_id=class_id, split=split[class_id], role="",
        ), fingerprint))

    rows = []
    moved = Counter()
    for class_id, items in sorted(by_class.items()):
        part = split[class_id]
        if part in ("val", "test"):
            for group in groups_by_hash(items):
                lead, _ = group[0]
                role = "query" if lead % 3 == 0 else "gallery"
                for index, row in group:
                    row["role"] = role
                    moved[part] += (index % 3 == 0) != (role == "query")
            assert {row["role"] for row, _ in items} == {"query", "gallery"}
        rows.extend(row for row, _ in items)
    assert len(by_class) == len(classes)
    assert len(rows) + sum(map(len, dropped.values())) == len(labels)
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    return rows, {
        "listed": len(labels),
        "excluded": dict(dropped),
        "visual_pairs": VISUAL_PAIRS,
        "role_changes_for_similar_frames": dict(moved),
        "splits": {
            part: {
                "classes": [c for c in classes if split[c] == part],
                "images": sum(row["split"] == part for row in rows),
                **({
                    role: sum(row["split"] == part and row["role"] == role for row in rows)
                    for role in ("query", "gallery")
                } if part != "train" else {}),
            }
            for part in ("train", "val", "test")
        },
    }


def read_manifest(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row["class_id"] = int(row["class_id"])
    return rows


def pk_batches(rows, steps, seed, p=8, k=4):
    by_class = defaultdict(list)
    for index, row in enumerate(rows):
        by_class[row["class_id"]].append(index)
    classes = sorted(by_class)
    if len(classes) < p or any(len(members) < k for members in by_class.values()):
        raise ValueError("Недостаточно пород или снимков для P×K")
    rng = random.Random(seed)
    for _ in range(steps):
        yield [
            index
            for class_id in rng.sample(classes, p)
            for index in rng.sample(by_class[class_id], k)
        ]


class PetDataset(Dataset):
    def __init__(self, source, rows, transform):
        self.source = source
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.source / row["path"]) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, row["class_id"], row["image_id"]
