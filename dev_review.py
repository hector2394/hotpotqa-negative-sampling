"""Blind, balanced development review. Does the losing list supply the missing facts?"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from fetch import ROOT, sha
from review import load_rows

N = 8
LABELS = ("covered", "missing", "uncertain")


def key(s):
    return hashlib.sha256(s.encode()).digest()


def make_sample(items):
    groups = {"hard": [], "uniform": []}
    for r in items:
        if r["type"] != "bridge":
            continue
        answers = {}
        for arm in groups:
            answers[arm] = max(int(r[f"{arm}-17_{j}"]) for j in (1, 2)) <= 5
        if sum(answers.values()) == 1:
            lost = next(m for m, hit in answers.items() if not hit)
            groups[lost].append(r["id"])
    size = min(N, *(len(g) for g in groups.values()))
    if size == 0:
        raise ValueError("No balanced disagreement sample available")
    pool = [(qid, lost) for lost, group in groups.items()
            for qid in sorted(group, key=lambda uid: key("bridge-sample|"+uid))[:size]]
    pool.sort(key=lambda t: key("blind-order|"+t[0]))
    return {f"D{i:02d}": dict(id=qid, lost=m) for i, (qid, m) in enumerate(pool, 1)}


def make_packet(run):
    import numpy as np
    from corpus import read_rows
    from data import ORIGINAL, data_path
    from ranking import rank

    if sha(data_path("dev")) != ORIGINAL["dev"]:
        raise ValueError("Wrong development split")
    dev = read_rows("dev")
    items = [dict(id=row["id"], type=row["type"]) for row in dev]
    orders = {}
    for arm in ("hard", "uniform"):
        if sha(run/f"{arm}-17.npy") != json.loads((run/f"{arm}-17.json").read_bytes())["development_scores"]:
            raise ValueError("Changed development output")
        orders[arm] = rank(np.load(run/f"{arm}-17.npy", allow_pickle=False))
        for i, row in enumerate(dev):
            gold = [j for j, flag in enumerate(row["gold"]) if flag]
            for k, j in enumerate(gold, 1):
                items[i][f"{arm}-17_{k}"] = orders[arm][i].tolist().index(j)+1
    sample = make_sample(items)
    ix = {r["id"]: i for i, r in enumerate(dev)}
    lines = []
    for tag, slot in sample.items():
        i = ix[slot["id"]]
        row = dev[i]
        shown = set(orders[slot["lost"]][i, :5])
        lines.append(f"\n{tag}  {row['question']}")
        for j in range(10):
            if row["gold"][j]:
                status = "retained" if j in shown else "missing"
            elif j in shown:
                status = "candidate"
            else:
                continue
            lines.append(f"{status}  {row['titles'][j]} — {row['bodies'][j]}")
    return "\n".join(lines)


def reveal(rows, ratings):
    sample = make_sample(rows)
    if {r["tag"] for r in ratings} != set(sample) or len(ratings) != len(sample):
        raise ValueError("A judgment for every sampled list is required")
    counts = {arm: Counter() for arm in ("uniform", "hard")}
    details = []
    for judgment in ratings:
        item = sample[judgment["tag"]]
        if judgment["judgment"] not in LABELS or not judgment["reason"].strip():
            raise ValueError("Unknown judgment or missing reason")
        counts[item["lost"]][judgment["judgment"]] += 1
        details.append(dict(**item, **judgment))
    return dict(by_losing_arm={m: {x: c[x] for x in LABELS} for m, c in counts.items()}, details=details)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT/"runs"/"main")
    parser.add_argument("--ranks", type=Path, default=ROOT/"results"/"dev-ranks.csv")
    parser.add_argument("--ratings", type=Path)
    args = parser.parse_args()
    if args.ratings:
        value = reveal(load_rows(args.ranks), load_rows(args.ratings))
        print(json.dumps(value["by_losing_arm"], indent=2))
    else:
        print(make_packet(args.run))
