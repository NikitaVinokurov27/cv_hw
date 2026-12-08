import argparse
import copy
import json
from pathlib import Path

import nbformat
from nbclient import NotebookClient

SOURCE = Path("hw1/hw1_indoor_outdoor.ipynb")
PREP = [1, 3, 4, 5, 7, 9, 10]
TRAIN = {"baseline": 11, "lr_0001": 15, "unstratified": 17}
ANALYSIS = [13, 18, 20, 21, 23]


def execute(source, indices, extra_before=None, extra_after=None):
    cells = [nbformat.v4.new_code_cell("%matplotlib inline")]
    for index in indices:
        if extra_before and index == extra_before[0]:
            cells.append(nbformat.v4.new_code_cell(extra_before[1]))
        cell = copy.deepcopy(source.cells[index])
        cell.outputs = []
        cell.execution_count = None
        cells.append(cell)
    if extra_after:
        cells.append(nbformat.v4.new_code_cell(extra_after))
    part = nbformat.v4.new_notebook(cells=cells, metadata=source.metadata)
    NotebookClient(part, timeout=None, kernel_name="python3",
                   allow_errors=False).execute()
    offset = 1
    completed = {}
    for index in indices:
        if extra_before and index == extra_before[0]:
            offset += 1
        completed[index] = part.cells[offset]
        offset += 1
    return part, completed


def train(name):
    source = nbformat.read(SOURCE, as_version=4)
    out = Path("run") / ("experiment-" + name)
    out.mkdir(parents=True, exist_ok=True)
    save = (
        "import json\n"
        "r = results[" + repr(name) + "]\n"
        "payload = dict(history=r['history'].to_dict(orient='list'), "
        "true=r['true'].tolist(), pred=r['pred'].tolist(), lr=r['lr'])\n"
        "Path(" + repr(str(out / "results.json")) + ").write_text(json.dumps(payload))"
    )
    part, _ = execute(source, PREP + [TRAIN[name]], extra_after=save)
    nbformat.write(part, out / "part.ipynb")


def combine():
    source = nbformat.read(SOURCE, as_version=4)
    out = Path("run/final")
    out.mkdir(parents=True, exist_ok=True)
    inject = """import json
for name in ['baseline', 'lr_0001', 'unstratified']:
    payload = json.loads((Path('run') / ('experiment-' + name) / 'results.json').read_text())
    results[name] = dict(history=pd.DataFrame(payload['history']),
                         true=np.array(payload['true']), pred=np.array(payload['pred']),
                         lr=payload['lr'])
"""
    _, completed = execute(source, PREP + ANALYSIS,
                           extra_before=(13, inject))
    for name, index in TRAIN.items():
        part = nbformat.read(Path("run") / ("experiment-" + name) / "part.ipynb", as_version=4)
        completed[index] = part.cells[-2]
    for index, cell in completed.items():
        source.cells[index].outputs = cell.outputs
        source.cells[index].execution_count = cell.execution_count
    source.cells.pop()
    nbformat.validate(source)
    nbformat.write(source, out / "hw1_indoor_outdoor.ipynb")
    import pandas as pd
    frames = []
    for name in TRAIN:
        payload = json.loads((Path("run") / ("experiment-" + name) / "results.json").read_text())
        frame = pd.DataFrame(payload["history"])
        frame.insert(0, "experiment", name)
        frames.append(frame)
    pd.concat(frames, ignore_index=True).to_csv(out / "metrics.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["train", "combine"])
    parser.add_argument("--experiment", choices=TRAIN)
    args = parser.parse_args()
    if args.mode == "train":
        if not args.experiment:
            parser.error("--experiment is required")
        train(args.experiment)
    else:
        combine()
