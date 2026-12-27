"""Recreate the original split boundary, then reserve new questions without scoring them."""
from __future__ import annotations

import json
from collections import Counter

import numpy as np

from corpus import (DATA, ORDER_SEED, SPLITS, clean, data_path, json_bytes, prepare,
                    read_rows, save_json, source_keys)
from fetch import CACHE, DIGESTS, HP_REV, sha, verify

ORIGINAL = {
    "train": "3dc373621238e7cea9d29015dfd1edc721c1142212f614a661b64d35f3436d05",
    "dev": "e56d736228b04574960bbc94684aaf7cd59594266f4b7e0ef3717e8fe4a5ba10",
    "audit": "f429329d6d65e922d5f7cd6544b1b02b0f4c22f2ea5320ec1a4ec138f4951114",
}
BOUNDARY = 13527
TARGET = 4096
SHUFFLE = 27122026
TEST = DATA / "fresh.jsonl"
MANIFEST = DATA / "fresh.json"


def accept(row, used):
    keys = source_keys(row)
    if len(keys) != 22 or not used.isdisjoint(keys):
        return False
    used.update(keys)
    return True


def exclude_prior():
    manifest = json.loads((DATA / "manifest.json").read_bytes())
    if (manifest["scanned"], manifest["selection_seed"], manifest["revision"]) != (BOUNDARY, ORDER_SEED, HP_REV):
        raise ValueError("Wrong pilot selection boundary")
    used = set()
    for part, digest in ORIGINAL.items():
        if sha(data_path(part)) != digest:
            raise ValueError(f"Changed original {part} split")
        for row in read_rows(part):
            if not accept(row, used):
                raise ValueError("Source overlap in pilot")
    return used


def check_new():
    meta = json.loads(MANIFEST.read_bytes())
    used = exclude_prior()
    if meta["sha256"] != sha(TEST):
        raise ValueError("Changed fresh split")
    rows = [json.loads(line) for line in TEST.read_bytes().splitlines()]
    if len(rows) != TARGET or any(not accept(r, used) for r in rows):
        raise ValueError("Unexpected count or source overlap")
    if len(used) != (sum(SPLITS.values()) + TARGET)*22 or len(used) != meta["distinct_keys"]:
        raise ValueError("Source key mismatch")
    if dict(Counter(r["type"] for r in rows)) != meta["types"]:
        raise ValueError("Question types changed")
    return rows


def reserve():
    import pyarrow.parquet as pq

    verify()
    if not (DATA / "manifest.json").exists():
        prepare()
    used = exclude_prior()
    if MANIFEST.exists():
        check_new()
        return json.loads(MANIFEST.read_bytes())
    files = [str(CACHE / path) for path in DIGESTS if path.startswith("hotpot/")]
    table = pq.read_table(files, columns=["id", "question", "type", "level", "context", "supporting_facts"])
    candidates = np.random.default_rng(ORDER_SEED).permutation(table.num_rows)[BOUNDARY:]
    counts = Counter()
    accepted = []
    for start in range(0, len(candidates), 512):
        for raw in table.take(candidates[start:start+512]).to_pylist():
            row, reason = clean(raw)
            if row is None:
                counts[reason] += 1
            elif not accept(row, used):
                counts["overlap_or_duplicate"] += 1
            else:
                counts["selected"] += 1
                accepted.append(row)
                if len(accepted) == TARGET:
                    break
        if len(accepted) == TARGET:
            break
        if start % 4096 == 0:
            print("Fresh candidates selected", len(accepted), flush=True)
    if len(accepted) != TARGET:
        raise ValueError(f"Insufficient source-disjoint questions: {counts}")
    np.random.default_rng(SHUFFLE).shuffle(accepted)
    temp = TEST.with_suffix(".partial")
    with temp.open("wb") as file:
        for row in accepted:
            file.write(json_bytes(row) + b"\n")
    temp.replace(TEST)
    meta = dict(revision=HP_REV, pilot_rows_examined=BOUNDARY, pilot_hashes=ORIGINAL,
                pilot_sizes=SPLITS, permutation_seed=ORDER_SEED, fresh_seed=SHUFFLE,
                fresh_examined=sum(counts.values()), counts=dict(counts), distinct_keys=len(used),
                n=len(accepted), types=dict(Counter(r["type"] for r in accepted)), sha256=sha(TEST))
    save_json(MANIFEST, meta)
    return meta


if __name__ == "__main__":
    print(json.dumps(reserve(), indent=2))
