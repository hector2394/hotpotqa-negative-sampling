"""Development-only question replacements and a single-request benchmark."""
from __future__ import annotations

import csv
import time

from net import (batch_text, encode, environment, labels, model_for, predict,
                 reset, tokenizer)
import numpy as np
import torch

from corpus import read_rows
from estimates import DIAG
from fetch import ROOT, sha, verify
from ranking import bm25, passages, per_question, rank
from runfiles import RUN, SEALED, TRAINED, check_run, commit, read
from selection import SPEC


def donors(types, shift):
    types = np.asarray(types)
    source = np.arange(len(types))
    for group in np.unique(types):
        ix = np.flatnonzero(types == group)
        source[ix] = np.roll(ix, shift)
    if (source == np.arange(len(types))).any() or not (types[source] == types).all():
        raise ValueError("Invalid replacement")
    return source


def write_csv(name, entries):
    with (RUN / name).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(entries[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(entries)


def rotate_questions(rows, models, tok, device):
    output = [dict(id=r["id"], type=r["type"]) for r in rows]
    types = [r["type"] for r in rows]
    gold = labels(rows)
    for shift in SPEC["rotations"]:
        source = donors(types, shift)
        altered = [dict(row, question=rows[j]["question"]) for row, j in zip(rows, source, strict=True)]
        inputs = encode(tok, altered)
        for key, model in models.items():
            scores = predict(model, inputs, device)
            flags = per_question(scores, gold)["both_at_5"]
            for entry, flag in zip(output, flags, strict=True):
                entry[f"{key}_{shift}"] = int(flag)
        print("Completed development rotation", shift, flush=True)
    write_csv("rotations.csv", output)


def measure(rows, models, tok, device):
    names = ["bm25", *models]
    expected = {name: rank(np.load(RUN / f"{name}.npy", allow_pickle=False)) for name in names}
    disagreements = {name: dict(full_order=0, top_five=0) for name in names}
    output = []
    warmup = SPEC["warmups"]
    for i, row in enumerate(rows[:warmup+SPEC["requests"]]):
        record = {"id": row["id"]}
        k = i % len(names)
        for key in names[k:] + names[:k]:
            start = time.perf_counter_ns()
            question, texts = row["question"], passages(row)
            if key == "bm25":
                scores = bm25(question, texts)
            else:
                x = batch_text(tok, [question]*10, texts)
                inputs = {field: value.to(device) for field, value in x.items()}
                scores = models[key](**inputs).logits.flatten().cpu().numpy()
            order = rank(scores)
            elapsed_ms = (time.perf_counter_ns()-start)/1e6
            record[key] = elapsed_ms
            if i >= warmup:
                original = expected[key][i]
                disagreements[key]["full_order"] += int(not np.array_equal(order, original))
                disagreements[key]["top_five"] += int(set(order[:5]) != set(original[:5]))
        if i >= warmup:
            output.append(record)
            if len(output) % 64 == 0:
                print("Timed development requests", len(output), flush=True)
    write_csv("timings.csv", [{key: r[key] for key in ["id", *names]} for r in output])
    return disagreements


@torch.inference_mode()
def controls():
    if SEALED.exists() or (RUN / "controls.json").exists():
        raise FileExistsError("Controls complete or test started. Keep the original timings.")
    verify()
    device = read(RUN / "training-inputs.json")["environment"]["device"]
    reset(SPEC["diagnostic_seed"])
    check_run(environment(device))
    rows = read_rows("dev")
    tok = tokenizer()
    models = {k: model_for(device, None if k == "frozen" else RUN / f"{k}.safetensors") for k in DIAG}
    np.save(RUN / "bm25.npy", np.stack([bm25(r["question"], passages(r)) for r in rows]))
    print("Starting development benchmark", flush=True)
    timing = RUN / "timing-record.json"
    if not timing.exists():
        mismatch = measure(rows, models, tok, device)
        commit(timing, dict(mismatches=mismatch, timings=sha(RUN/"timings.csv"),
                            training=sha(TRAINED), source=sha(ROOT/"controls.py")))
    record = read(timing)
    if (record["timings"] != sha(RUN/"timings.csv") or record["training"] != sha(TRAINED)
            or record["source"] != sha(ROOT/"controls.py")):
        raise ValueError("Timing record changed")
    rotate_questions(rows, models, tok, device)
    commit(RUN/"controls.json", dict(**record, rotations=sha(RUN/"rotations.csv"), bm25=sha(RUN/"bm25.npy")))
    print("Development controls complete", record["mismatches"], flush=True)


if __name__ == "__main__":
    controls()
