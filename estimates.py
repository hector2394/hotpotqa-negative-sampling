"""Recompute the evidence from saved ranks. No model or training corpus needed."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from selection import ARMS, NAMES, SEEDS, SPEC

ROOT = Path(__file__).resolve().parent
METHODS = ["bm25", "frozen", *NAMES]
DIAG = ["frozen"] + [f"{a}-{SPEC['diagnostic_seed']}" for a in ARMS]


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as src:
        items = list(csv.DictReader(src))
    if not items or len(items) != len({r["id"] for r in items}):
        raise ValueError(f"Missing or duplicate questions in {path.name}")
    return items


def read_ranks(path):
    rows = read_csv(path)
    names = ["id", "type"] + [f"{m}_{i}" for m in METHODS for i in [1, 2]]
    if list(rows[0]) != names:
        raise ValueError("Unexpected columns")
    positions = np.array([[[int(r[f"{m}_1"]), int(r[f"{m}_2"])] for m in METHODS] for r in rows])
    if positions.min() < 1 or positions.max() > 10 or np.any(positions[:, :, 0] == positions[:, :, 1]):
        raise ValueError("Invalid pair of ranks")
    return rows, (positions <= SPEC["cutoff"]).sum(axis=2)


def cluster_intervals(differences, draws, seed):
    """Resample whole rows, grouping identical vectors only for computational efficiency."""
    d = np.asarray(differences)
    if d.ndim != 2 or d.shape[0] < 2 or not d.shape[1] or not np.isin(d, [-1, 0, 1]).all() or draws < 2:
        raise ValueError("Expected paired binary differences [question, matched seed]")
    n, s = d.shape
    support, counts = np.unique(d, axis=0, return_counts=True)
    rng = np.random.default_rng(seed)
    # A multinomial count for each unique vector is exactly the empirical row bootstrap.
    weights = rng.multinomial(n, counts/n, size=draws)
    totals = weights @ support
    paired = totals.sum(axis=1)/(n*s)
    # Use the same sampled seed multiplicities across all questions in a replicate.
    mult = rng.multinomial(s, [1/s]*s, size=draws)
    crossed = (totals*mult).sum(axis=1)/(n*s)
    return dict(estimate=float(d.mean()), question_ci95=np.quantile(paired, [.025, .975]).tolist(),
                question_and_seed_ci95=np.quantile(crossed, [.025, .975]).tolist(),
                draws=draws, seed=seed, n=n)


def decide(estimate, bounds, gains):
    count = SPEC["min_winning_seeds"]
    threshold = SPEC["min_practical_gain"]
    if estimate >= threshold and bounds[0] > 0 and sum(x > 0 for x in gains) >= count:
        return "hard"
    if estimate <= -threshold and bounds[1] < 0 and sum(x < 0 for x in gains) >= count:
        return "uniform"
    return "inconclusive"


def group_summary(found, primary=False):
    if not len(found):
        raise ValueError("Empty stratum")
    both = (found == 2).astype(int)
    values = {}
    grid = {}
    for key in ["bm25", "frozen", *ARMS]:
        ms = [key] if key in ("bm25", "frozen") else [f"{key}-{s}" for s in SEEDS]
        indices = [METHODS.index(m) for m in ms]
        grid[key] = both[:, indices]
        rates = grid[key].mean(axis=0)
        values[key] = dict(both=float(grid[key].mean()), recall=float(found[:, indices].mean()/2),
                           hit=float((found[:, indices] >= 1).mean()),
                           successes=grid[key].sum(axis=0).tolist(),
                           min_max=[float(rates.min()), float(rates.max())])
    d = grid["hard"] - grid["uniform"]
    by_seed = {}
    for i, s in enumerate(SEEDS):
        x = d[:, i]
        by_seed[str(s)] = dict(wins=int((x > 0).sum()), losses=int((x < 0).sum()),
                               ties=int((x == 0).sum()), gain=float(x.mean()))
    result = dict(n=len(found), methods=values, paired=by_seed, difference=float(d.mean()),
                  consistent_wins=int((d == 1).all(axis=1).sum()),
                  consistent_losses=int((d == -1).all(axis=1).sum()))
    if primary:
        analysis = cluster_intervals(d, SPEC["resamples"], SPEC["bootstrap_seed"])
        result["intervals"] = analysis
        result["decision"] = decide(analysis["estimate"], analysis["question_ci95"],
                                    [y["gain"] for y in by_seed.values()])
    return result


def summarize_split(rows, counts, fresh=False):
    kind = np.array([r["type"] for r in rows])
    if set(kind) != {"bridge", "comparison"} or len(rows) != len(counts):
        raise ValueError("Missing or unexpected question type")
    if fresh and {t: int((kind == t).sum()) for t in set(kind)} != SPEC["fresh_types"]:
        raise ValueError("Unexpected fresh stratum sizes")
    groups = {"overall": group_summary(counts)}
    for t in ["bridge", "comparison"]:
        groups[t] = group_summary(counts[kind == t], primary=fresh and t == "bridge")
    return groups


def replacements(folder, dev, results):
    controls = read_csv(folder / "rotations.csv")
    if [(r["id"], r["type"]) for r in controls] != [(r["id"], r["type"]) for r in dev]:
        raise ValueError("Rotation rows are misaligned")
    response = {}
    for m in DIAG:
        vals = np.array([[int(r[f"{m}_{shift}"]) for shift in SPEC["rotations"]] for r in controls])
        if not np.isin(vals, [0, 1]).all():
            raise ValueError("Expect binary rotation outcomes")
        original = (results[:, METHODS.index(m)] == 2).mean()
        means = vals.mean(axis=0)
        response[m] = dict(original=float(original), rotated=means.tolist(), mean=float(means.mean()),
                           min_max=[float(means.min()), float(means.max())], gap=float(original - means.mean()))
    return response


def timing(folder, dev):
    rows = read_csv(folder / "timings.csv")
    start = SPEC["warmups"]
    if [r["id"] for r in rows] != [r["id"] for r in dev[start:start+SPEC["requests"]]]:
        raise ValueError("Unexpected request IDs")
    stats = {}
    for m in ["bm25", *DIAG]:
        x = np.array([float(r[m]) for r in rows])
        if not (x > 0).all() or not np.isfinite(x).all():
            raise ValueError("Bad latency")
        p95 = float(np.quantile(x, .95))
        stats[m] = dict(n=len(x), p50_ms=float(np.median(x)), p95_ms=p95,
                        qps=float(1000/x.mean()), within_budget=p95 <= SPEC["p95_target_ms"],
                        p95_blocks=[float(np.quantile(a, .95)) for a in np.array_split(x, 4)])
    return stats


def sampling(folder):
    rows = read_csv(folder / "selections.csv")
    stats = {}
    for m in ["hard", *[f"uniform-{s}" for s in SEEDS]]:
        overlaps, rank_sum = [], 0
        for r in rows:
            h, picked = (set(map(int, r[k].split())) for k in ["hard", m])
            positives = set(map(int, r["positives"].split()))
            order = sorted((i for i in range(10) if i not in positives), key=lambda i: -float(r[f"score_{i}"]))
            if h != set(order[:2]) or len(picked) != 2 or not picked.isdisjoint(positives):
                raise ValueError("Selection inconsistency")
            overlaps.append(len(h & picked))
            rank_sum += sum(1+order.index(i) for i in picked)
        stats[m] = {"overlap_counts": [overlaps.count(i) for i in range(3)],
                    "mean_negative_rank": rank_sum/(2*len(rows))}
    return stats, {r["id"] for r in rows}


def calculate(folder):
    dev, d = read_ranks(folder / "dev-ranks.csv")
    fresh, f = read_ranks(folder / "fresh-ranks.csv")
    selection, train_ids = sampling(folder)
    if len(dev) != 768 or len(train_ids) != 4096:
        raise ValueError("Unexpected training or development size")
    d_ids, f_ids = {r["id"] for r in dev}, {r["id"] for r in fresh}
    if train_ids & (d_ids | f_ids) or d_ids & f_ids:
        raise ValueError("Overlapping question IDs")
    return dict(fresh=summarize_split(fresh, f, fresh=True), development=summarize_split(dev, d),
                rotations=replacements(folder, dev, d), timings=timing(folder, dev), sampling=selection)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    folder = parser.parse_args().results
    result = calculate(folder)
    if result != json.loads((folder / "summary.json").read_bytes()):
        raise ValueError("Saved summary differs. Check evidence, package versions and sampling settings.")
    print("Recomputed all estimates from the saved evidence.")
    primary = result["fresh"]["bridge"]
    print(json.dumps({k: primary[k] for k in ("intervals", "decision")}, indent=2))
