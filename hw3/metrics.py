"""Лоссы и метрики, общие для всех запусков."""
import torch
from torch.nn import functional as F

from voc import VOID


def loss_parts(logits, labels):
    valid = labels != VOID
    target = labels == 1
    logits, target = logits[valid].float(), target[valid].float()
    if not logits.numel():
        raise ValueError("В батче нет размеченных пикселей")
    bce = F.binary_cross_entropy_with_logits(logits, target)
    probability = logits.sigmoid()
    dice = 1 - (2 * (probability * target).sum() + 1) / (
        probability.sum() + target.sum() + 1
    )
    return bce, dice


def confusion(logits, labels):
    valid = labels != VOID
    prediction = logits[valid] >= 0
    return torch.bincount(labels[valid].long() * 2 + prediction.long(), minlength=4)


def ious(counts):
    tn, fp, fn, tp = counts.tolist()
    background = tn / (tn + fp + fn)
    object_score = tp / (tp + fp + fn)
    return {
        "iou_background": background,
        "iou_foreground": object_score,
        "miou": (background + object_score) / 2,
    }


def check_metrics():
    logits = torch.tensor([[2., 2., -2., -2., 2.]])
    labels = torch.tensor([[1, 0, 1, 0, VOID]])
    torch.testing.assert_close(confusion(logits, labels), torch.tensor([1, 1, 1, 1]))
    assert ious(confusion(logits, labels))["miou"] == 1 / 3

    inverted = torch.tensor([[1., -1., 1.]])
    truth = torch.tensor([[0, 1, VOID]])
    assert ious(confusion(inverted, truth))["miou"] == 0

    losses = loss_parts(logits, labels)
    logits[0, -1] = -100.
    for original, updated in zip(losses, loss_parts(logits, labels), strict=True):
        torch.testing.assert_close(original, updated)
