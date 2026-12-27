"""Make a training-only review packet, hiding whether each passage was mined or drawn."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import string
from collections import Counter
from pathlib import Path

from selection import SPEC
from fetch import ROOT

CHOICES = {"alternative", "uncertain", "none"}


def load_rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def key(value):
    return hashlib.sha256(("review-v1|"+value).encode()).hexdigest()


def sample(selections):
    chosen = sorted(selections, key=lambda x: key(x["id"]))[:SPEC["review_questions"]]
    result = {}
    for number, row in enumerate(chosen, start=1):
        hard = set(map(int, row["hard"].split()))
        uniform = set(map(int, row[f"uniform-{SPEC['diagnostic_seed']}"].split()))
        positions = sorted(hard | uniform, key=lambda j: key(row["id"]+"|"+str(j)))
        for letter, index in zip(string.ascii_uppercase, positions):
            result[f"{number:02d}{letter}"] = dict(id=row["id"], index=index, hard=index in hard,
                                                   uniform=index in uniform)
    return result


def packet(selections):
    original = ROOT / ".cache" / "splits" / "train.jsonl"
    rows = {r["id"]: r for r in map(json.loads, original.read_bytes().splitlines())}
    result = []
    last = None
    for tag, item in sample(selections).items():
        r = rows[item["id"]]
        text = lambda i: r["titles"][i] + " — " + r["bodies"][i]
        if last != r["id"]:
            last = r["id"]
            result.append(f"\n{tag[:2]}  {r['question']}")
            result += ["Supporting  "+text(i) for i in range(10) if r["gold"][i]]
        result.append(f"{tag}  {text(item['index'])}")
    return "\n".join(result)


def unblind(selections, ratings):
    assignment = sample(selections)
    ids = [r["tag"] for r in ratings]
    if set(ids) != set(assignment) or len(ids) != len(set(ids)):
        raise ValueError("Review all unique passages exactly once")
    counts = {k: Counter() for k in ("hard", "uniform", "unique")}
    details = []
    for r in ratings:
        entry = assignment[r["tag"]]
        if r["judgment"] not in CHOICES or not r["reason"].strip():
            raise ValueError("Each judgment needs a label and reason")
        counts["unique"][r["judgment"]] += 1
        for arm in ("hard", "uniform"):
            if entry[arm]:
                counts[arm][r["judgment"]] += 1
        details.append(dict(**entry, **r))
    return dict(counts={a: {c: v[c] for c in sorted(CHOICES)} for a, v in counts.items()},
                details=details)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selections", type=Path, default=ROOT / "results" / "selections.csv")
    parser.add_argument("--ratings", type=Path, help="Reveal membership after judgments are saved")
    args = parser.parse_args()
    selections = load_rows(args.selections)
    if args.ratings:
        print(json.dumps(unblind(selections, load_rows(args.ratings))["counts"], indent=2))
    else:
        print(packet(selections))
