"""Энкодер ResNet18, проекция, mining и triplet loss."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18


def backbone(weights):
    net = resnet18()
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool,
                         net.layer1, net.layer2, net.layer3)
    return stem.eval().requires_grad_(False), net.layer4


class Embedding(nn.Module):
    def __init__(self, layer4, projection, tune):
        super().__init__()
        self.layer4 = layer4.requires_grad_(tune)
        self.head = nn.Linear(512, 128) if projection else nn.Identity()
        self.tune = tune

    def train(self, mode=True):
        super().train(mode)
        self.layer4.train(mode and self.tune)
        return self

    def forward(self, features):
        pooled = self.layer4(features).mean((2, 3))
        return F.normalize(self.head(pooled), dim=1)


def squared_distances(vectors):
    norm = vectors.square().sum(dim=1, keepdim=True)
    distances = (norm + norm.T - 2 * (vectors @ vectors.T)).clamp_min(0)
    return distances.masked_fill(torch.eye(len(vectors), dtype=torch.bool, device=vectors.device), 0)


def mine(distances, labels, mode, generator=None):
    same = labels[:, None] == labels[None, :]
    positives = same.fill_diagonal_(False)
    negatives = labels[:, None] != labels[None, :]
    valid = positives.any(1) & negatives.any(1)
    if not valid.any():
        raise ValueError("В батче нет валидного триплета")
    d = distances[valid]
    pos, neg = positives[valid], negatives[valid]

    if mode == "hard":
        return d.masked_fill(~pos, -torch.inf).amax(1), d.masked_fill(~neg, torch.inf).amin(1)
    if mode != "random":
        raise ValueError(f"Неизвестный режим: {mode}")
    pos_ids = torch.multinomial(pos.float(), 1, generator=generator)
    neg_ids = torch.multinomial(neg.float(), 1, generator=generator)
    return d.gather(1, pos_ids).flatten(), d.gather(1, neg_ids).flatten()


def triplet_loss(positive, negative, margin=0.2):
    losses = (positive - negative + margin).relu()
    return losses.mean(), (losses > 0).float().mean()
