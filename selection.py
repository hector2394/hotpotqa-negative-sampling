"""Sampling within a question. Positions are zero based and sorted within label."""
from __future__ import annotations

import csv
import json
import math
import random

from fetch import ROOT

SPEC = json.loads((ROOT / "experiment.json").read_bytes())
ARMS = SPEC["arms"]
SEEDS = SPEC["seeds"]
NAMES = [f"{arm}-{s}" for s in SEEDS for arm in ARMS]


def positions(qid, gold, scores, arm, seed):
    if (len(gold) != 10 or len(scores) != 10 or any(g not in (0, 1) for g in gold)
            or sum(gold) != 2 or not all(math.isfinite(x) for x in scores)):
        raise ValueError("Expected two annotations among ten finite scores")
    pos = [i for i, g in enumerate(gold) if g]
    neg = [i for i, g in enumerate(gold) if not g]
    if arm == "hard":
        chosen = sorted(neg, key=lambda i: -scores[i])[:2]
    elif arm == "uniform":
        # Independent of the batch permutation, dropout, and other questions.
        chosen = random.Random(f"negative-v1|{seed}|{qid}").sample(neg, 2)
    elif arm == "all":
        chosen = neg
    else:
        raise ValueError("Unknown sampling strategy")
    return pos + sorted(chosen)


def make_selections(rows, logits):
    if len(rows) == 0 or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Missing or repeated question ID")
    plans = {name: [] for name in NAMES}
    for r, scores in zip(rows, logits, strict=True):
        for s in SEEDS:
            for a in ARMS:
                plans[f"{a}-{s}"].append(positions(r["id"], r["gold"], scores, a, s))
    return plans


def write_selections(path, rows, logits, plans):
    def pair(values):
        return " ".join(map(str, values))

    with path.open("w", encoding="utf-8", newline="") as output:
        out = csv.writer(output, lineterminator="\n")
        out.writerow(["id", "positives", "hard"] + [f"uniform-{s}" for s in SEEDS]
                     + [f"score_{i}" for i in range(10)])
        for i, (row, z) in enumerate(zip(rows, logits, strict=True)):
            first = plans[f"hard-{SEEDS[0]}"][i]
            out.writerow([row["id"], pair(first[:2]), pair(first[2:])]
                         + [pair(plans[f"uniform-{s}"][i][2:]) for s in SEEDS]
                         + [repr(float(v)) for v in z])


def jobs():
    # Rotate first arm so the same recipe does not always run at the same time.
    for i, s in enumerate(SEEDS):
        k = i % len(ARMS)
        for a in ARMS[k:] + ARMS[:k]:
            yield a, s
