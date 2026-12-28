"""Финальный тест выбранной модели и бейзлайна через FAISS."""
import argparse
import json
from pathlib import Path

import faiss
import numpy as np
import torch

from data import read_manifest
from model import Embedding, backbone
from retrieval import exact_search, metrics
from train import embed, extract_stem, save_json


def checked_index(query, gallery, query_labels, gallery_labels, gallery_rows, index_path):
    index = faiss.IndexFlatIP(gallery.shape[1])
    index.add(gallery)
    scores, order = index.search(query, len(gallery))
    exact_scores, exact_order = exact_search(query, gallery)
    np.testing.assert_allclose(scores, exact_scores, atol=3e-6)
    top_equal = order[:32, :5] == exact_order[:32, :5]
    if not top_equal.all():
        # При равенстве score допустим разный порядок ID.
        same_rank = (query[:32] @ gallery.T)[np.arange(32)[:, None], order[:32, :5]]
        np.testing.assert_allclose(same_rank, exact_scores[:32, :5], atol=3e-6)
    values, ap = metrics(order, query_labels, gallery_labels)
    direct, _ = metrics(exact_order, query_labels, gallery_labels)
    for name in values:
        np.testing.assert_allclose(values[name], direct[name], atol=1e-4, rtol=0)

    l2_index = faiss.IndexFlatL2(gallery.shape[1])
    l2_index.add(gallery)
    l2, l2_order = l2_index.search(query, len(gallery))
    np.testing.assert_allclose(l2, 2 - 2 * scores, atol=4e-6)
    l2_values, _ = metrics(l2_order, query_labels, gallery_labels)
    for name in values:
        np.testing.assert_allclose(values[name], l2_values[name], atol=1e-4, rtol=0)

    faiss.write_index(index, str(index_path))
    mapping_path = index_path.with_suffix(".json")
    save_json(mapping_path, gallery_rows)
    restored = faiss.read_index(str(index_path))
    mapping = json.loads(mapping_path.read_text())
    assert restored.ntotal == len(mapping) == len(gallery)
    assert len({row["image_id"] for row in mapping}) == restored.ntotal
    reload_scores, reload_indexes = restored.search(query[:32], 5)
    np.testing.assert_array_equal(reload_indexes, order[:32, :5])
    np.testing.assert_allclose(reload_scores, scores[:32, :5], atol=3e-6)
    return values, ap, scores[:, :5], order[:, :5], {
        "queries_checked": len(query), "gallery_index_size": len(gallery),
        "dimensions": gallery.shape[1], "exact_top5_equal_ids_out_of_160": int(top_equal.sum()),
        "exact_search_max_score_error": float(np.max(np.abs(scores - exact_scores))),
        "l2_max_error": float(np.max(np.abs(l2 - (2 - 2 * scores)))),
        "l2_top5_equal_ids": int((l2_order[:, :5] == order[:, :5]).sum()),
        "reloaded_top5_queries": len(reload_indexes),
    }


def describe_examples(queries, gallery, results, selected):
    base_ap, _, base_indexes = results["A"]
    selected_ap, _, selected_indexes = results[selected]
    query_classes = np.array([row["class_id"] for row in queries])
    gallery_classes = np.array([row["class_id"] for row in gallery])
    base_hits = (gallery_classes[base_indexes] == query_classes[:, None]).sum(axis=1)
    selected_hits = (gallery_classes[selected_indexes] == query_classes[:, None]).sum(axis=1)
    gap = selected_ap - base_ap
    # По два контраста и два близких результата, по возможности разных пород.
    contrast = selected_hits - base_hits
    orders = [np.lexsort((gap, contrast)), np.lexsort((-gap, -contrast)), np.argsort(abs(gap))]
    chosen, seen = [], set()
    for ranking in orders:
        picks = 0
        for i in ranking:
            if query_classes[i] in seen:
                continue
            seen.add(query_classes[i])
            chosen.append(i)
            picks += 1
            if picks == 2:
                break

    def neighbors(name, i):
        _, scores, indexes = results[name]
        return [
            {**gallery[j], "score": float(score), "relevant": bool(
                gallery[j]["class_id"] == queries[i]["class_id"]
            )}
            for j, score in zip(indexes[i], scores[i])
        ]

    return [
        {"query": queries[i], "ap_A": float(base_ap[i]), "ap_selected": float(selected_ap[i]),
         "A": neighbors("A", i), selected: neighbors(selected, i)}
        for i in chosen
    ]


def run(args):
    torch.set_num_threads(args.threads)
    faiss.omp_set_num_threads(args.threads)
    selected = json.loads((args.run / "validation.json").read_text())["selected"]
    rows = [row for row in read_manifest(args.run / "manifest.csv") if row["split"] == "test"]
    queries = [row for row in rows if row["role"] == "query"]
    gallery = [row for row in rows if row["role"] == "gallery"]
    labels_q = np.array([row["class_id"] for row in queries])
    labels_g = np.array([row["class_id"] for row in gallery])

    stem, layer4 = backbone(args.weights)
    stem.to(memory_format=torch.channels_last)
    batches = extract_stem(stem, args.data, queries + gallery)
    print(f"Тест: {len(queries)} запросов, {len(gallery)} фото в каталоге", flush=True)
    test, checks, results = {}, {}, {}
    for name in ("A", selected):
        model = Embedding(layer4, name != "A", tune=False)
        model.load_state_dict(torch.load(args.run / f"{name}.pt", weights_only=True))
        vectors = embed(model, batches).astype(np.float32, copy=False)
        query, collection = vectors[:len(queries)], vectors[len(queries):]
        np.savez_compressed(args.run / f"test_vectors_{name}.npz", query=query, gallery=collection)
        test[name], ap, scores, indexes, checks[name] = checked_index(
            query, collection, labels_q, labels_g, gallery, args.run / f"index_{name}.faiss"
        )
        results[name] = ap, scores, indexes
        print(name, test[name], checks[name], flush=True)

    deltas = {key: 100 * (test[selected][key] - value) for key, value in test["A"].items()}
    np.savez_compressed(args.run / "query_ap.npz", baseline=results["A"][0], selected=results[selected][0])
    save_json(args.run / "test.json",
              {"selected": selected, "models": test, "delta_pp": deltas, "checks": checks})
    save_json(args.run / "examples.json", describe_examples(queries, gallery, results, selected))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    run(parser.parse_args())
