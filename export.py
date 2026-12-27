"""Convert immutable predictions to small, auditable rank tables and paired estimates."""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np

from corpus import read_rows, save_json
from data import MANIFEST, TEST
from estimates import METHODS, calculate
from fetch import sha
from ranking import rank
from review import load_rows, unblind
from runfiles import LOCK, OUT, RUN, SCORES, SEALED, TRAINED, hashes, read

FILES = ["training-inputs.json", "training.json", "mining.json", "smoke.json", "controls.json",
         "sealed.json", "rotations.csv", "timings.csv", "selections.csv"]


def dump(path, rows, gold, predictions):
    gold = np.asarray(gold, dtype=bool)
    if gold.shape != (len(rows), 10) or (gold.sum(axis=1) != 2).any():
        raise ValueError("Invalid annotation array")
    result = []
    for name in METHODS:
        scores = predictions[name]
        if scores.shape != gold.shape:
            raise ValueError("Wrong number of predictions")
        positions = np.argsort(rank(scores), axis=1) + 1
        result.append(positions[gold].reshape(-1, 2))
    with path.open("w", newline="", encoding="utf-8") as file:
        out = csv.writer(file, lineterminator="\n")
        out.writerow(["id", "type"] + [f"{m}_{j}" for m in METHODS for j in (1, 2)])
        for i, row in enumerate(rows):
            out.writerow([row["id"], row["type"], *[int(p) for arr in result for p in arr[i]]])


def export(folder, ratings=None, development_ratings=None):
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError("Use an empty output folder. For existing results run estimates.py.")
    seal = read(SEALED)
    if (hashes(seal["source"]) != seal["source"] or sha(LOCK) != seal["identity"]
            or sha(TRAINED) != seal["training"] or sha(RUN/"controls.json") != seal["controls"]):
        raise ValueError("Sealed inputs differ")
    locked = read(LOCK)
    if hashes(locked["sources"]) != locked["sources"] or sha(MANIFEST) != locked["split"]:
        raise ValueError("Source or manifest changed")
    if sha(TEST) != read(MANIFEST)["sha256"]:
        raise ValueError("Fresh questions changed")
    controls = read(RUN/"controls.json")
    dev_hashes = {k: v["development_scores"] for k, v in read(TRAINED)["fits"].items()}
    dev_hashes.update(frozen=read(RUN/"mining.json")["dev"], bm25=controls["bm25"])
    for name in METHODS:
        if sha(RUN / f"{name}.npy") != dev_hashes[name]:
            raise ValueError(f"{name} development predictions changed")
    if sha(RUN/"timings.csv") != controls["timings"] or sha(RUN/"rotations.csv") != controls["rotations"]:
        raise ValueError("Changed development measurements")
    for filename, digest in read(TRAINED)["inputs"].items():
        if sha(RUN/filename) != digest:
            raise ValueError("Changed training artifact")
    folder.mkdir(exist_ok=True, parents=True)
    for name in FILES:
        shutil.copyfile(RUN / name, folder / name)
    shutil.copyfile(MANIFEST, folder/"manifest.json")
    dev = read_rows("dev")
    dump(folder/"dev-ranks.csv", dev, [r["gold"] for r in dev],
         {m: np.load(RUN/f"{m}.npy", allow_pickle=False) for m in METHODS})
    fresh = [json.loads(line) for line in TEST.read_bytes().splitlines()]
    with np.load(SCORES, allow_pickle=False) as data:
        if (data["ids"].tolist() != [r["id"] for r in fresh]
                or not np.array_equal(data["gold"], [r["gold"] for r in fresh])):
            raise ValueError("Test order or annotations changed")
        dump(folder/"fresh-ranks.csv", fresh, data["gold"], data)
    if ratings is not None:
        review = unblind(load_rows(folder/"selections.csv"), load_rows(ratings))
        shutil.copyfile(ratings, folder / "ratings.csv")
        save_json(folder/"review.json", review)
    if development_ratings is not None:
        from dev_review import reveal
        review = reveal(load_rows(folder / "dev-ranks.csv"), load_rows(development_ratings))
        shutil.copyfile(development_ratings, folder / "development-ratings.csv")
        save_json(folder/"development-review.json", review)
    stats = calculate(folder)
    save_json(folder/"summary.json", stats)
    files = {f.name: sha(f) for f in folder.iterdir() if f.is_file()}
    save_json(folder/"checksums.json", dict(local_scores=sha(SCORES), files=files))
    print("Primary comparison", stats["fresh"]["bridge"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--ratings", type=Path)
    parser.add_argument("--development-ratings", type=Path)
    args = parser.parse_args()
    export(args.output, args.ratings, args.development_ratings)
