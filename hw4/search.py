"""Найти пять похожих фотографий по одному входному изображению."""
import argparse
import json
from pathlib import Path

import faiss
import torch
from PIL import Image

from model import Embedding, backbone
from train import EVAL_TRANSFORM


def run(args):
    torch.set_num_threads(4)
    faiss.omp_set_num_threads(4)
    name = args.model or json.loads((args.run / "validation.json").read_text())["selected"]
    stem, layer4 = backbone(args.weights)
    model = Embedding(layer4, name != "A", tune=False).eval()
    model.load_state_dict(torch.load(args.run / f"{name}.pt", weights_only=True))
    with Image.open(args.image) as image, torch.no_grad():
        query = model(stem(EVAL_TRANSFORM(image.convert("RGB")).unsqueeze(0))).numpy()
    index = faiss.read_index(str(args.run / f"index_{name}.faiss"))
    mapping = json.loads((args.run / f"index_{name}.json").read_text())
    if index.ntotal != len(mapping) or index.d != query.shape[1]:
        raise ValueError("Размеры индекса и таблицы ID не совпадают")
    scores, indexes = index.search(query, min(index.ntotal, 5))
    for score, index in zip(scores[0], indexes[0]):
        print(f"{score:.6f}\t{mapping[index]['path']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--model", choices="ABCD")
    run(parser.parse_args())
