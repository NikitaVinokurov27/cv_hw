"""Скачивает снимки и маски из официальных списков сегментации VOC 2012."""
import argparse
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

REVISION = "e2646c0eed5c55295599126df9d322e9c19c2fa0"
MIRROR = "AmirMahdiRezaeiEECS/Transfer-Learning-with-Yolo-on-the-Pascal-VOC-Dataset"
BASE = f"https://raw.githubusercontent.com/{MIRROR}/{REVISION}/dataset/VOCdevkit/VOC2012"
THREAD = threading.local()


def fetch(root, relative):
    file = root / relative
    if file.is_file():
        return
    if not hasattr(THREAD, "session"):
        THREAD.session = requests.Session()
    for attempt in range(4):
        try:
            response = THREAD.session.get(f"{BASE}/{relative}", timeout=40)
            response.raise_for_status()
            temporary = file.with_suffix(file.suffix + ".part")
            temporary.write_bytes(response.content)
            temporary.replace(file)
            return
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def download(root, workers):
    for directory in ("JPEGImages", "SegmentationClass", "ImageSets/Segmentation"):
        (root / directory).mkdir(parents=True, exist_ok=True)
    names = []
    for part, count in (("train", 1464), ("val", 1449)):
        relative = f"ImageSets/Segmentation/{part}.txt"
        fetch(root, relative)
        ids = (root / relative).read_text().split()
        if len(set(ids)) != count or len(ids) != count or not all(
            re.fullmatch(r"\d{4}_\d{6}", name) for name in ids
        ):
            raise ValueError(f"Неожиданный список {part}")
        names.extend(ids)
    if len(names) != len(set(names)):
        raise ValueError("Разбиения пересекаются")
    files = [relative for name in names for relative in (
        f"JPEGImages/{name}.jpg", f"SegmentationClass/{name}.png"
    )]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, _ in enumerate(pool.map(lambda name: fetch(root, name), files), 1):
            if i % 500 == 0 or i == len(files):
                print(f"{i}/{len(files)} файлов", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    download(args.output, args.workers)
