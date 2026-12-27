"""Deterministic, text-disjoint pilot from the HotpotQA distractor training set."""
from __future__ import annotations

import hashlib
import html
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

from fetch import CACHE, DIGESTS, HP_REV, sha, verify

SPLITS = {"train": 4096, "dev": 768, "audit": 2048}
ORDER_SEED = 26012
SPLIT_SEED = 2027
DATA = CACHE / "splits"


def norm(text: str) -> str:
    text = unicodedata.normalize("NFKC", html.unescape(text)).casefold()
    return " ".join(re.findall(r"\w+", text))


def json_bytes(item: object) -> bytes:
    return json.dumps(item, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def save_json(path: Path, item: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(item, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
                    + "\n", encoding="utf-8", newline="\n")


def key(s: str) -> bytes:
    return hashlib.sha256(s.encode()).digest()


def source_keys(row: dict) -> set[bytes]:
    """Deduplicate all candidates, including distractors. Sorting tokens also catches word reordering."""
    words = sorted(norm(row["question"]).split())
    return ({key("id " + row["id"]), key("q " + " ".join(words))}
            | {key("title " + norm(title)) for title in row["titles"]}
            | {key("body " + norm(body)) for body in row["bodies"]})


def clean(raw: dict) -> tuple[dict | None, str]:
    titles = raw["context"]["title"]
    parts = raw["context"]["sentences"]
    facts = raw["supporting_facts"]
    if len(titles) != 10 or len(parts) != 10 or len(set(map(norm, titles))) != 10:
        return None, "bad_candidate_set"
    gold = set(facts["title"])
    if len(gold) != 2 or not gold.issubset(titles) or len(facts["sent_id"]) != len(facts["title"]):
        return None, "bad_gold"
    for title, index in zip(facts["title"], facts["sent_id"], strict=True):
        sentences = parts[titles.index(title)]
        if not (0 <= index < len(sentences)) or not sentences[index].strip():
            return None, "bad_sentence"
    bodies = [" ".join(s.strip() for s in paragraph if s.strip()) for paragraph in parts]
    if not norm(raw["question"]) or not all(bodies) or not all(map(norm, titles)):
        return None, "blank"
    # No label or original paragraph position is used to break score ties.
    order = sorted(range(10), key=lambda i: key(raw["id"] + "\0" + titles[i]))
    row = {field: raw[field] for field in ("id", "question", "type", "level")}
    row.update(titles=[titles[i] for i in order], bodies=[bodies[i] for i in order],
               gold=[titles[i] in gold for i in order])
    return row, "eligible"


def select(table, target: int) -> tuple[list[dict], dict]:
    used: set[bytes] = set()
    counts = Counter()
    accepted = []
    order = np.random.default_rng(ORDER_SEED).permutation(table.num_rows)
    for offset in range(0, table.num_rows, 512):
        for raw in table.take(order[offset:offset+512]).to_pylist():
            row, reason = clean(raw)
            if row is None:
                counts[reason] += 1
                continue
            keys = source_keys(row)
            if len(keys) != 22 or not used.isdisjoint(keys):
                counts["overlap_or_duplicate"] += 1
                continue
            used.update(keys)
            accepted.append(row)
            counts["selected"] += 1
            if len(accepted) == target:
                np.random.default_rng(SPLIT_SEED).shuffle(accepted)
                return accepted, dict(counts)
    raise RuntimeError(f"Too few disjoint examples. Review the design before fitting. {counts}")


def data_path(split: str) -> Path:
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split}")
    return DATA / f"{split}.jsonl"


def read_rows(split: str) -> list[dict]:
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    path = data_path(split)
    if sha(path) != manifest["splits"][split]["sha256"]:
        raise ValueError(f"{split} does not match the manifest")
    rows = [json.loads(line) for line in path.read_bytes().split(b"\n") if line]
    if len(rows) != SPLITS[split]:
        raise ValueError(f"Wrong number of rows for {split}")
    return rows


def prepare() -> None:
    import pyarrow.parquet as pq

    verify()
    files = [str(CACHE / name) for name in DIGESTS if name.startswith("hotpot/")]
    # Never load the answers. Titles and supporting-fact indices define the target.
    table = pq.read_table(files, columns=["id", "question", "type", "level", "context", "supporting_facts"])
    rows, counts = select(table, sum(SPLITS.values()))
    DATA.mkdir(parents=True, exist_ok=True)
    manifest = dict(revision=HP_REV, available=table.num_rows, scanned=sum(counts.values()),
                    selection=counts, selection_seed=ORDER_SEED, split_seed=SPLIT_SEED, splits={})
    offset = 0
    for name, n in SPLITS.items():
        subset = rows[offset:offset+n]
        offset += n
        path = data_path(name)
        with path.open("wb") as file:
            for row in subset:
                file.write(json_bytes(row) + b"\n")
        manifest["splits"][name] = dict(
            n=len(subset), sha256=sha(path), types=dict(Counter(r["type"] for r in subset)),
            levels=dict(Counter(r["level"] for r in subset)))
    save_json(DATA / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    prepare()
