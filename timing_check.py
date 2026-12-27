"""Supplementary repeatability check, performed after the original timing results."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

from fetch import ROOT, sha
from selection import ARMS, SPEC

METHODS = ["bm25", "frozen"] + [f"{a}-{SPEC['diagnostic_seed']}" for a in ARMS]
PASSES = 3


def summarize(folder):
    with (folder/"timings.csv").open(newline="", encoding="utf-8") as file:
        data = list(csv.DictReader(file))
    n = SPEC["requests"]
    if len(data) != PASSES*n or len(set(r["id"] for r in data)) != n:
        raise ValueError("Wrong number of timing records")
    ids = [r["id"] for r in data[:n]]
    results = {}
    for method in METHODS:
        summary = []
        for i in range(PASSES):
            selected = data[i*n:(i+1)*n]
            if any(int(r["pass"]) != i+1 for r in selected) or [r["id"] for r in selected] != ids:
                raise ValueError("Unpaired requests")
            x = [float(r[method]) for r in selected]
            if not all(0 < t < float("inf") for t in x):
                raise ValueError("Invalid request time")
            summary.append(dict(p50=statistics.median(x),
                                p95=statistics.quantiles(x, n=100, method="inclusive")[94],
                                order_changes=sum(int(r[method+"_change"]) for r in selected)))
        results[method] = summary
    return results, ids


def record(folder):
    from net import (batch_text, environment, model_for, reset, tokenizer, torch)
    import numpy as np
    from corpus import read_rows, save_json
    from data import ORIGINAL, data_path
    from fetch import verify
    from ranking import bm25, passages, rank
    from runfiles import RUN, SEALED, TRAINED, check_run, read
    if folder.exists():
        raise FileExistsError("Use a new folder for a separate experiment")
    verify()
    if sha(data_path("dev")) != ORIGINAL["dev"] or sha(TRAINED) != read(SEALED)["training"]:
        raise ValueError("Changed development data or weights")
    device = read(SEALED)["device"]
    reset(SPEC["diagnostic_seed"])
    check_run(environment(device))
    rows = read_rows("dev")
    tok = tokenizer()
    models = {k: model_for(device, None if k == "frozen" else RUN / f"{k}.safetensors") for k in METHODS[1:]}
    expected = {name: rank(np.load(RUN/f"{name}.npy", allow_pickle=False)) for name in METHODS}
    output = []
    warmup = SPEC["warmups"]
    with torch.inference_mode():
        for p in range(1, PASSES+1):
            for i, row in enumerate(rows[:warmup+SPEC["requests"]]):
                record = {"pass": p, "id": row["id"]}
                k = i % len(METHODS)
                for key in METHODS[k:] + METHODS[:k]:
                    start = time.perf_counter_ns()
                    question, texts = row["question"], passages(row)
                    if key == "bm25":
                        scores = bm25(question, texts)
                    else:
                        x = batch_text(tok, [question]*10, texts)
                        inputs = {field: value.to(device) for field, value in x.items()}
                        scores = models[key](**inputs).logits.flatten().cpu().numpy()
                    order = rank(scores)
                    duration = (time.perf_counter_ns()-start)/1e6
                    record[key] = duration
                    record[key+"_change"] = int(not np.array_equal(order, expected[key][i]))
                if i >= warmup:
                    output.append(record)
            print("Timing pass", p, "complete", flush=True)
    folder.mkdir(parents=True, exist_ok=False)
    with (folder/"timings.csv").open("w", newline="", encoding="utf-8") as file:
        out = csv.DictWriter(file, fieldnames=list(output[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(output)
    summary, _ = summarize(folder)
    save_json(folder/"summary.json", dict(methods=summary, training=sha(TRAINED),
              timings=sha(folder/"timings.csv"), code=sha(Path(__file__))))


def verify_timing(folder, results):
    result = json.loads((folder/"summary.json").read_bytes())
    summary, ids = summarize(folder)
    with (results/"timings.csv").open(newline="", encoding="utf-8") as file:
        if ids != [r["id"] for r in csv.DictReader(file)]:
            raise ValueError("Different query set")
    if (result["methods"] != summary or sha(results/"training.json") != result["training"]
            or sha(folder/"timings.csv") != result["timings"] or sha(Path(__file__)) != result["code"]):
        raise ValueError("Supplementary data changed")
    for m, runs in summary.items():
        print(m, "p95 ms", [round(x["p95"], 2) for x in runs],
              "rank changes", sum(x["order_changes"] for x in runs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", type=Path, help="Record exactly three rounds in a new directory")
    parser.add_argument("--results", type=Path, default=ROOT/"results")
    args = parser.parse_args()
    if args.record:
        record(args.record)
    verify_timing(args.record or ROOT/"timing-check", args.results)
