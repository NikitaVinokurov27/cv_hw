"""Данные VOC и преобразования для бинарной сегментации."""
import hashlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

VOID = 255
SPLIT_COUNTS = {"train": 1464, "val": 1449}


def ids_in(root, split):
    path = root / "ImageSets" / "Segmentation" / f"{split}.txt"
    ids = path.read_text().split()
    if len(ids) != SPLIT_COUNTS[split] or len(ids) != len(set(ids)):
        raise ValueError(f"Некорректный список {path}")
    return ids


def placement(width, height, size):
    ratio = size / max(width, height)
    w, h = max(1, round(width * ratio)), max(1, round(height * ratio))
    return (size - w) // 2, (size - h) // 2, w, h


def read_pair(root, image_id, size):
    with (
        Image.open(root / "JPEGImages" / f"{image_id}.jpg") as image,
        Image.open(root / "SegmentationClass" / f"{image_id}.png") as mask,
    ):
        if image.size != mask.size or mask.mode not in ("P", "L"):
            raise ValueError(f"Размеры или формат маски не совпадают для {image_id}")
        x, y, w, h = placement(*image.size, size)
        photo = np.asarray(image.convert("RGB").resize((w, h), Image.Resampling.BILINEAR))
        labels = np.asarray(mask.resize((w, h), Image.Resampling.NEAREST))
        if not np.all((labels <= 20) | (labels == VOID)):
            raise ValueError(f"Неизвестный класс в маске {image_id}")

    image_canvas = np.full((size, size, 3), 128, dtype=np.uint8)
    image_canvas[y:y + h, x:x + w] = photo
    mask_canvas = np.full((size, size), VOID, dtype=np.uint8)
    mask_canvas[y:y + h, x:x + w] = np.where(labels == VOID, VOID, labels > 0)
    return torch.from_numpy(image_canvas), torch.from_numpy(mask_canvas)


class VOCPairs(Dataset):
    def __init__(self, root: Path, split: str, size: int):
        self.ids = ids_in(root, split)
        self.images = torch.empty((len(self.ids), size, size, 3), dtype=torch.uint8)
        self.masks = torch.empty((len(self.ids), size, size), dtype=torch.uint8)
        for i, image_id in enumerate(self.ids):
            self.images[i], self.masks[i] = read_pair(root, image_id, size)
        self.split_sha256 = hashlib.sha256(
            (root / "ImageSets" / "Segmentation" / f"{split}.txt").read_bytes()
        ).hexdigest()

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        return self.images[index], self.masks[index], self.ids[index]

    def batch(self, indices):
        return self.images[indices].permute(0, 3, 1, 2).float().div_(255), self.masks[indices]


def horizontal_flip(images, labels, rng):
    selected = torch.rand(len(images), generator=rng) < 0.5
    images[selected] = images[selected].flip(-1)
    labels[selected] = labels[selected].flip(-1)


def more_augmentations(images, rng):
    # Цветовое преобразование и имитация частичного перекрытия объекта.
    result = images.clone()
    saturation = 0.6 + 0.8 * torch.rand((len(result), 1, 1, 1), generator=rng)
    gray = (result[:, 0:1] * 0.299 + result[:, 1:2] * 0.587 + result[:, 2:3] * 0.114)
    result = (gray + saturation * (result - gray)).clamp_(0, 1)
    size = images.shape[-1]
    side = size // 5
    offsets = torch.randint(0, size - side + 1, (len(result), 2), generator=rng)
    erase = torch.rand(len(result), generator=rng) < 0.5
    for i, (y, x) in enumerate(offsets.tolist()):
        if erase[i]:
            result[i, :, y:y + side, x:x + side] = 0.5
    return result


def normalized(images):
    return images.sub(0.5).mul_(2).contiguous(memory_format=torch.channels_last)
