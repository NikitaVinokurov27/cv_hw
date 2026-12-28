import json
import sys
from pathlib import Path

import faiss
import numpy as np

run = Path(sys.argv[1])
selected = json.loads((run / "validation.json").read_text())["selected"]
faiss.omp_set_num_threads(4)
for name in ("A", selected):
    with np.load(run / f"test_vectors_{name}.npz") as vectors:
        query, gallery = vectors["query"][:32], vectors["gallery"]
    index = faiss.read_index(str(run / f"index_{name}.faiss"))
    mapping = json.loads((run / f"index_{name}.json").read_text())
    assert index.ntotal == len(gallery) == len(mapping)
    assert len({row["image_id"] for row in mapping}) == index.ntotal
    scores, ids = index.search(query, 5)
    exact = query @ gallery.T
    expected = np.argsort(-exact, axis=1, kind="stable")[:, :5]
    np.testing.assert_array_equal(ids, expected)
    np.testing.assert_allclose(scores, np.take_along_axis(exact, expected, axis=1), atol=3e-6)
    print(f"{name}: 32 запроса после загрузки, все ID совпали")
