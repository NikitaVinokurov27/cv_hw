import json
import random
from pathlib import Path, PurePosixPath

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import tv_tensors
from torchvision.transforms import InterpolationMode, v2


IMAGE_SIZE = 320


def load_annotations(root, split):
    path = root / f"oi5_ball_filename_to_bbox_{split}.json"
    annotations = json.loads(path.read_text(encoding="utf-8"))
    for name in annotations:
        image_path = PurePosixPath(name)
        if image_path.parts != ("oi5_ball", image_path.name) or not (root / name).is_file():
            raise ValueError(f"Файл из {path.name} недоступен: {name}")
    return annotations


def split_annotations(root, seed):
    training = load_annotations(root, "train")
    test = load_annotations(root, "val")
    if len(training) < 3 or not test:
        raise ValueError("Недостаточно фотографий для train, dev и test")
    if set(training).intersection(test):
        raise ValueError("В train и val есть общие фотографии")
    names = sorted(training)
    random.Random(seed).shuffle(names)
    dev_count = max(1, round(0.1 * len(names)))
    train = {name: training[name] for name in names[dev_count:]}
    dev = {name: training[name] for name in names[:dev_count]}
    return train, dev, test


def make_transforms(training):
    operations = []
    if training:
        operations += [
            v2.RandomApply([v2.ColorJitter(brightness=0.25, contrast=0.20, saturation=0.20)], p=0.6),
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandomApply([
                v2.RandomAffine(
                    degrees=8, translate=(0.06, 0.06), scale=(0.90, 1.10),
                    interpolation=InterpolationMode.BILINEAR,
                ),
            ], p=0.55),
            v2.ClampBoundingBoxes(),
            v2.SanitizeBoundingBoxes(),
        ]
    operations += [v2.ToDtype(torch.float32, scale=True), v2.ToPureTensor()]
    return v2.Compose(operations)


class BallDataset(Dataset):
    def __init__(self, root, annotations, training=False):
        self.root = Path(root)
        self.samples = list(annotations.items())
        self.transforms = make_transforms(training)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        name, annotation = self.samples[index]
        with Image.open(self.root / name) as source:
            width, height = source.size
            resized = source.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
        image = v2.functional.to_image(resized)
        # В JSON сначала обе x, затем обе y. Torchvision ждёт пиксельные XYXY.
        boxes = torch.as_tensor(annotation, dtype=torch.float32).reshape(-1, 4)
        boxes = boxes[:, [0, 2, 1, 3]] * IMAGE_SIZE
        target = {
            "boxes": tv_tensors.BoundingBoxes(boxes, format="XYXY", canvas_size=(IMAGE_SIZE, IMAGE_SIZE)),
            "labels": torch.ones(len(boxes), dtype=torch.int64),
            "image_id": index,
            "original_size": (height, width),
            "name": name,
        }
        return self.transforms(image, target)


def collate_batch(batch):
    return tuple(zip(*batch))
