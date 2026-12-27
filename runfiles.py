"""Separate the local run (weights, raw scores) from the distributable tables."""
from __future__ import annotations

import json
from pathlib import Path

from corpus import save_json
from data import MANIFEST, ORIGINAL, TEST
from fetch import ROOT, sha
from selection import NAMES, SPEC

RUN = ROOT / "runs" / "main"
OUT = ROOT / "results"
LOCK = RUN / "training-inputs.json"
TRAINED = RUN / "training.json"
SEALED = RUN / "sealed.json"
SCORES = RUN / "fresh-scores.npz"
TRAIN_FILES = ["PROTOCOL.md", "experiment.json", "fetch.py", "corpus.py", "data.py", "selection.py",
               "ranking.py", "net.py", "train.py", "runfiles.py", "requirements-windows-cu128.txt"]


def read(path):
    return json.loads(Path(path).read_bytes())


def hashes(files):
    return {f: sha(ROOT / f) for f in files}


def commit(path, data):
    temp = path.with_suffix(path.suffix + ".partial")
    save_json(temp, data)
    temp.replace(path)


def lock_file(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if read(path) != data:
            raise ValueError(f"{path.name} changed. Preserve this run and use a separate directory.")
    else:
        with path.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(data, f, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
            f.write("\n")


def identity(env):
    fresh = read(MANIFEST)
    if (fresh["sha256"] != sha(TEST) or fresh["pilot_hashes"] != ORIGINAL
            or fresh["sha256"] != SPEC["fresh_sha256"] or fresh["types"] != SPEC["fresh_types"]):
        raise ValueError("Check fresh split fingerprint")
    return dict(sources=hashes(TRAIN_FILES), split=sha(MANIFEST), environment=env)


def require_fit(name, record):
    if (sha(RUN / f"{name}.safetensors") != record["weights"]
            or sha(RUN / f"{name}.npy") != record["development_scores"]):
        raise ValueError(f"Bad fit artifacts for {name}")


def check_run(env):
    if read(LOCK) != identity(env):
        raise ValueError("Training sources, split or environment differ")
    record = read(TRAINED)
    if set(record["fits"]) != set(NAMES) or record["identity"] != sha(LOCK):
        raise ValueError("Expected complete, unchanged training record")
    for name in NAMES:
        info = record["fits"][name]
        require_fit(name, info)
        if info["name"] != name or len(info["history"]) != SPEC["epochs"]:
            raise ValueError("Wrong checkpoint or epoch count")
    for file, digest in record["inputs"].items():
        if sha(RUN / file) != digest:
            raise ValueError(f"Changed training artifact: {file}")
    return record
