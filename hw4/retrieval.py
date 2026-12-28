"""Точный поиск и метрики по полному ранжированию."""
import numpy as np


def exact_search(query, gallery):
    scores = query @ gallery.T
    indexes = np.argsort(-scores, axis=1, kind="stable")
    return np.take_along_axis(scores, indexes, axis=1), indexes


def metrics(indexes, query_labels, gallery_labels):
    relevant = query_labels[:, None] == gallery_labels[indexes]
    counts = relevant.sum(axis=1)
    if np.any(counts == 0) or np.any(counts == relevant.shape[1]):
        raise ValueError("В каталоге должны быть релевантные и нерелевантные снимки")
    precision = relevant.cumsum(axis=1) / np.arange(1, relevant.shape[1] + 1)
    average_precision = (precision * relevant).sum(axis=1) / counts
    # Recall@K в формате поиска по породам: доля запросов с хотя бы одним попаданием.
    return {
        "recall_1": float(relevant[:, 0].mean()),
        "recall_5": float(relevant[:, :5].any(axis=1).mean()),
        "map": float(average_precision.mean()),
    }, average_precision
