"""Independent check of the portable study using only Python 3.11+ standard library."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def check(ok, label):
    if not ok:
        raise ValueError(f"Check failed for {label}")


def match(x, y):
    check(math.isclose(x, y, abs_tol=1e-12, rel_tol=1e-10), (x, y))


def digest(path, expected):
    with path.open("rb") as f:
        check(hashlib.file_digest(f, "sha256").hexdigest() == expected, path.name)


def source_digest(name, expected):
    with (ROOT / name).open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() == expected:
            return
    if name in {"PROTOCOL.md", "DEV-REVIEW.md"}:
        revision = read(ROOT / "documentation-revisions.json")[name]
        check(revision["path"] == name, "documentation revision path")
        check(revision["sealed_sha256"] == expected, "original document seal")
        digest(ROOT / name, revision["current_sha256"])
    else:
        digest(ROOT / name, expected)


def rows(path):
    with path.open(encoding="utf-8", newline="") as file:
        data = list(csv.DictReader(file))
    check(len(data) == len({row["id"] for row in data}) > 0, path.name)
    return data


def provenance(folder, spec):
    files = read(folder / "checksums.json")["files"]
    for file, value in files.items():
        check(Path(file).name == file, "top-level artifact")
        digest(folder / file, value)
    lock = read(folder/"training-inputs.json")
    seal = read(folder/"sealed.json")
    training = read(folder/"training.json")
    controls = read(folder/"controls.json")
    meta = read(folder/"manifest.json")
    for f, source in {**lock["sources"], **seal["source"]}.items():
        source_digest(f, source)
    digest(folder/"manifest.json", lock["split"])
    check(spec["fresh_sha256"] == meta["sha256"] and spec["fresh_types"] == meta["types"], "fresh split")
    check(sum(meta["counts"].values()) == meta["fresh_examined"], "fresh selection")
    check(meta["counts"]["selected"] == sum(meta["types"].values()) == meta["n"], "accepted rows")
    check(meta["distinct_keys"] == (meta["n"] + sum(meta["pilot_sizes"].values())) * 22, "source key count")
    for ref in (seal, training, read(folder/"mining.json")):
        digest(folder/"training-inputs.json", ref["identity"])
    for ref in (controls, seal):
        digest(folder/"training.json", ref["training"])
    digest(folder/"controls.json", seal["controls"])
    digest(folder/"timings.csv", controls["timings"])
    digest(folder/"rotations.csv", controls["rotations"])
    for f in ("smoke.json", "mining.json", "selections.csv"):
        digest(folder/f, training["inputs"][f])
    info = read(folder/"smoke.json")
    check(info["losses_before_steps"][-1] < info["losses_before_steps"][0]
          and info["classifier_max_change"] > 0, "fixed batch")
    fits = training["fits"]
    names = {f"{arm}-{s}" for arm in spec["arms"] for s in spec["seeds"]}
    check(set(fits) == names, "training grid")
    check(len({r["weights"] for r in fits.values()}) == len(fits), "distinct checkpoints")
    for s in spec["seeds"]:
        check(len({fits[f"{a}-{s}"]["order_sha256"] for a in spec["arms"]}) == 1, "matched order")
        check(fits[f"hard-{s}"]["end_rng_sha256"] == fits[f"uniform-{s}"]["end_rng_sha256"], "matched RNG")
    for name in names:
        fit = fits[name]
        count = meta["pilot_sizes"]["train"]*spec["epochs"]
        width = 10 if name.startswith("all-") else 4
        check(fit["name"] == name and fit["classifier_max_change"] > 0 and
              len(fit["history"]) == spec["epochs"] and fit["updates"] * spec["questions_per_update"] == count
              and fit["train_pairs"] == width*count and fit["comparisons"] == (width-2)*2*count, name)
    return fits


def check_picks(selections, summary, spec):
    selected, ranks = Counter(), Counter()
    overlaps = {k: Counter() for k in summary["sampling"]}
    for row in selections:
        label = list(map(int, row["positives"].split()))
        neg = [i for i in range(10) if i not in label]
        order = sorted(neg, key=lambda j: (-float(row[f"score_{j}"]), j))
        check(len(neg) == 8 and len(label) == 2, "positives")
        hard = sorted(order[:2])
        for method in overlaps:
            pair = list(map(int, row[method].split()))
            if method == "hard":
                expected = hard
            else:
                seed = int(method.split("-")[1])
                expected = sorted(random.Random(f"negative-v1|{seed}|{row['id']}").sample(neg, 2))
            check(len(set(pair)) == 2 and pair == expected, method)
            selected[method] += 2
            ranks[method] += sum(order.index(j)+1 for j in pair)
            overlaps[method][len(set(pair) & set(hard))] += 1
    for m, target in summary["sampling"].items():
        match(ranks[m]/selected[m], target["mean_negative_rank"])
        check([overlaps[m][k] for k in (0, 1, 2)] == target["overlap_counts"], "sampling overlap")
    check(len(selections) == 4096 and len(selected) == 1+len(spec["seeds"]), "selection size")


def outcomes(data, method):
    pairs = [tuple(int(r[f"{method}_{i}"]) for i in (1, 2)) for r in data]
    check(all(1 <= a <= 10 and 1 <= b <= 10 and a != b for a, b in pairs), method)
    return [int(a <= 5)+int(b <= 5) for a, b in pairs]


def check_group(data, result, spec, primary=False):
    n = len(data)
    check(result["n"] == n > 0, "group size")
    by_name = {}
    seeds = spec["seeds"]
    for m, stats in result["methods"].items():
        names = [m] if m in ("bm25", "frozen") else [f"{m}-{s}" for s in seeds]
        vectors = [outcomes(data, key) for key in names]
        by_name[m] = vectors
        wins = [v.count(2) for v in vectors]
        check(wins == stats["successes"], m)
        denom = n*len(names)
        match(sum(wins)/denom, stats["both"])
        match(sum(sum(v) for v in vectors)/(2*denom), stats["recall"])
        match(1 - sum(v.count(0) for v in vectors)/denom, stats["hit"])
    delta, gains = [0]*n, []
    for i, s in enumerate(seeds):
        pairs = zip(by_name["hard"][i], by_name["uniform"][i], strict=True)
        diff = [int(x == 2)-int(y == 2) for x, y in pairs]
        delta = [x+y for x, y in zip(delta, diff, strict=True)]
        stats = result["paired"][str(s)]
        check([diff.count(k) for k in [1, -1, 0]] ==
              [stats[k] for k in ("wins", "losses", "ties")], f"changes {s}")
        gains.append(sum(diff)/n)
        match(gains[-1], stats["gain"])
    check(delta.count(len(seeds)) == result["consistent_wins"]
          and delta.count(-len(seeds)) == result["consistent_losses"], "all-seed changes")
    observed = sum(delta)/(n*len(seeds))
    match(observed, result["difference"])
    if primary:
        analysis = result["intervals"]
        match(observed, analysis["estimate"])
        lower, upper = analysis["question_ci95"]
        check(analysis["draws"] == spec["resamples"] and analysis["n"] == n, "bootstrap settings")
        check(-1 <= lower <= observed <= upper <= 1, "bounds")
        pick = "inconclusive"
        if abs(observed) >= spec["min_practical_gain"]:
            if lower > 0 and sum(g > 0 for g in gains) >= spec["min_winning_seeds"]:
                pick = "hard"
            if upper < 0 and sum(g < 0 for g in gains) >= spec["min_winning_seeds"]:
                pick = "uniform"
        check(pick == result["decision"], "decision")
        print(f"Bridge n={n}, hard minus uniform {observed:+.2%}, decision {pick}")
        print("Wins and losses in all matched runs", result["consistent_wins"], result["consistent_losses"])


def check_controls(folder, dev, stats, spec):
    control = rows(folder/"rotations.csv")
    check([(r["id"], r["type"]) for r in control] ==
          [(r["id"], r["type"]) for r in dev], "rotation IDs")
    for m, target in stats["rotations"].items():
        rate = outcomes(dev, m).count(2)/len(dev)
        match(rate, target["original"])
        rates = []
        for i in spec["rotations"]:
            vector = [int(row[f"{m}_{i}"]) for row in control]
            check(set(vector) <= {0, 1}, "rotation results")
            rates.append(sum(vector)/len(dev))
        for x, y in zip(rates, target["rotated"], strict=True):
            match(x, y)
        match(statistics.mean(rates), target["mean"])
        match(rate-statistics.mean(rates), target["gap"])
    timing = rows(folder/"timings.csv")
    w = spec["warmups"]
    check([r["id"] for r in timing] == [r["id"] for r in dev[w:w+spec["requests"]]], "timing IDs")
    for m, target in stats["timings"].items():
        values = [float(row[m]) for row in timing]
        check(min(values) > 0, m)
        match(statistics.median(values), target["p50_ms"])
        match(1000/statistics.mean(values), target["qps"])
        p95 = statistics.quantiles(values, n=100, method="inclusive")[94]
        match(p95, target["p95_ms"])
        check((p95 <= spec["p95_target_ms"]) == target["within_budget"], m)


def verify(folder):
    spec = read(ROOT / "experiment.json")
    summary = read(folder / "summary.json")
    fits = provenance(folder, spec)
    if folder.resolve() == (ROOT/"results").resolve():
        replay = read(ROOT/"replication"/"seed17.json")
        targets = {"split_manifest": read(folder/"training-inputs.json")["split"],
                   "training_identity": read(folder/"training.json")["identity"],
                   "frozen_logits": read(folder/"mining.json")["train"],
                   "selections": read(folder/"training.json")["inputs"]["selections.csv"]}
        for name in ["uniform-17", "hard-17"]:
            for key in ["weights", "development_scores", "order_sha256", "end_rng_sha256"]:
                targets[f"{name}_{key}"] = fits[name][key]
        check(set(replay["compared"]) == set(targets), "replication coverage")
        for key, target in targets.items():
            item = replay["compared"][key]
            check(item["actual"] == target == item["expected"] and item["match"], key)
        print("All 12 recorded seed-17 rebuild comparisons agree with the original fingerprints.")
    selections = rows(folder / "selections.csv")
    check_picks(selections, summary, spec)
    if (folder / "review.json").exists():
        from review import unblind
        with (folder / "ratings.csv").open(newline="", encoding="utf-8") as file:
            registry = list(csv.DictReader(file))
        check(unblind(selections, registry) == read(folder/"review.json"), "review")
    if (folder / "development-review.json").exists():
        from dev_review import reveal
        with (folder / "development-ratings.csv").open(newline="", encoding="utf-8") as file:
            registry = list(csv.DictReader(file))
        check(reveal(rows(folder/"dev-ranks.csv"), registry) ==
              read(folder/"development-review.json"), "development review")
    ids = {r["id"] for r in selections}
    for path, split in (("dev", "development"), ("fresh", "fresh")):
        data = rows(folder / f"{path}-ranks.csv")
        keys = {r["id"] for r in data}
        check(ids.isdisjoint(keys), "overlap across splits")
        ids |= keys
        if split == "fresh":
            check(dict(Counter(r["type"] for r in data)) == spec["fresh_types"], "fresh types")
        else:
            check(len(data) == 768, "development size")
            for name, fit in fits.items():
                match(outcomes(data, name).count(2)/len(data), fit["history"][-1]["dev"]["both_at_5"])
            check_controls(folder, data, summary, spec)
        for group in ("overall", "bridge", "comparison"):
            subset = data if group == "overall" else [r for r in data if r["type"] == group]
            check_group(subset, summary[split][group], spec, split == "fresh" and group == "bridge")
    print("Files, training metadata, selections, rankings, paired differences, controls and decision agree.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    verify(parser.parse_args().results)
