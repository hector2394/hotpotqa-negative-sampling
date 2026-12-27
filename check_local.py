"""Verify every exported position against local full scores and recheck all split exclusions."""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
import re
import unicodedata
from pathlib import Path

import numpy as np

from runfiles import OUT, RUN, SCORES
from fetch import CACHE, sha
from selection import NAMES


def norm(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", html.unescape(text)).casefold()))


def check_sources(manifest):
    used = set()
    for part, digest in {**manifest["pilot_hashes"], "fresh": manifest["sha256"]}.items():
        path = CACHE / "splits" / f"{part}.jsonl"
        if sha(path) != digest:
            raise ValueError(f"{part} split changed")
        with path.open(encoding="utf-8") as file:
            for line in file:
                record = json.loads(line)
                words = " ".join(sorted(norm(record["question"]).split()))
                fields = [("id", record["id"]), ("question", words)]
                for col in ("titles", "bodies"):
                    fields.extend((col, norm(text)) for text in record[col])
                for name, value in fields:
                    signature = name, hashlib.sha256(value.encode()).digest()
                    if signature in used:
                        raise ValueError(f"Overlap in {name}")
                    used.add(signature)
    if len(used) != manifest["distinct_keys"]:
        raise ValueError("Unexpected number of keys")
    print("Independently checked disjointness of", len(used), "keys")


def check_positions(folder, part, scores):
    rows = [json.loads(line) for line in (CACHE/"splits"/f"{part}.jsonl").read_bytes().splitlines()]
    with (folder/f"{part}-ranks.csv").open(newline="", encoding="utf-8") as file:
        ranks = list(csv.DictReader(file))
    checks = 0
    for m in ["bm25", "frozen", *NAMES]:
        z = scores[m].tolist()
        for row, item, values in zip(rows, ranks, z, strict=True):
            if (item["id"], item["type"]) != (row["id"], row["type"]):
                raise ValueError("Different question")
            if len(values) != 10 or not all(math.isfinite(x) for x in values):
                raise ValueError("Bad raw scores")
            order = sorted(range(10), key=lambda j: -values[j])
            raw = [order.index(j)+1 for j in range(10) if row["gold"][j]]
            if raw != [int(item[f"{m}_1"]), int(item[f"{m}_2"])]:
                raise ValueError(f"Bad ranks: {row['id']} {m}")
            checks += 2
    print(part, checks, "positions matched")
    return checks


def check_local(folder):
    check_sources(json.loads((folder/"manifest.json").read_bytes()))
    if sha(SCORES) != json.loads((folder/"checksums.json").read_bytes())["local_scores"]:
        raise ValueError("Raw test scores changed")
    with np.load(SCORES, allow_pickle=False) as scores:
        count = check_positions(folder, "fresh", scores)
    dev = {m: np.load(RUN/f"{m}.npy", allow_pickle=False) for m in ["bm25", "frozen", *NAMES]}
    count += check_positions(folder, "dev", dev)
    print("Total verified rank positions", count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=OUT)
    check_local(parser.parse_args().results)
