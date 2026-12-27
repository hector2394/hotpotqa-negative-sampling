"""Lock all recipes, controls and analysis before scoring the reserved questions once."""
from __future__ import annotations

import argparse

from net import encode, environment, labels, model_for, predict, reset, tokenizer
import numpy as np

from data import check_new
from fetch import ROOT, sha, verify
from ranking import bm25, passages
from runfiles import (LOCK, RUN, SCORES, SEALED, TRAINED, check_run, hashes,
                      lock_file, read)
from selection import NAMES, SEEDS

FILES = ["controls.py", "estimates.py", "evaluate.py", "export.py", "review.py",
         "dev_review.py", "DEV-REVIEW.md"]


def signature(device):
    verify()
    check_run(environment(device))
    controls = read(RUN / "controls.json")
    if (controls["training"] != sha(TRAINED) or controls["source"] != sha(ROOT / "controls.py")
            or controls["timings"] != sha(RUN / "timings.csv")
            or controls["rotations"] != sha(RUN / "rotations.csv")
            or controls["bm25"] != sha(RUN / "bm25.npy")):
        raise ValueError("Controls changed")
    return dict(training=sha(TRAINED), controls=sha(RUN/"controls.json"), source=hashes(FILES),
                identity=sha(LOCK), device=device)


def evaluate(resume=False):
    if SCORES.exists():
        raise FileExistsError("Completed. Use the saved rankings to recompute the analysis.")
    if SEALED.exists() != resume:
        raise ValueError("Only use --resume after interruption, with unchanged sources and inputs")
    device = read(LOCK)["environment"]["device"]
    reset(SEEDS[0])
    sig = signature(device)
    lock_file(SEALED, sig)
    print("Fixed all checkpoints, sources and comparisons. Checking disjointness.", flush=True)
    rows = check_new()
    tensors = encode(tokenizer(), rows)
    arrays = dict(ids=np.array([r["id"] for r in rows]), gold=labels(rows),
                  bm25=np.stack([bm25(r["question"], passages(r)) for r in rows]))
    for name in ["frozen", *NAMES]:
        path = None if name == "frozen" else RUN / f"{name}.safetensors"
        model = model_for(device, path)
        arrays[name] = predict(model, tensors, device)
        del model
        print("Scored", name, flush=True)
    if signature(device) != sig:
        raise ValueError("Source or input changed while scoring")
    temp = SCORES.with_suffix(".partial.npz")
    np.savez_compressed(temp, **arrays)
    temp.replace(SCORES)
    print("All predictions saved before computing metrics.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    evaluate(parser.parse_args().resume)
