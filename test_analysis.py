from __future__ import annotations

import numpy as np
import pytest

from controls import donors
from dev_review import make_sample, reveal
from estimates import METHODS, cluster_intervals, decide, group_summary, read_ranks
from export import dump
from review import sample, unblind
from selection import SEEDS


def test_paired_row_bootstrap_preserves_opposite_seed_outcomes():
    d = np.array([[1, -1], [-1, 1], [1, -1], [-1, 1]])
    x = cluster_intervals(d, 5000, 271)
    assert x["estimate"] == 0
    assert x["question_ci95"] == [0, 0]
    assert x["question_and_seed_ci95"][0] < 0 < x["question_and_seed_ci95"][1]
    assert x == cluster_intervals(d, 5000, 271)


def test_paired_row_bootstrap_small_exact_distribution():
    # Two questions with row means zero and one. The empirical bootstrap
    # puts 1/4, 1/2, 1/4 mass on 0, 1/2, 1 respectively.
    x = cluster_intervals(np.array([[0, 0], [1, 1]]), 3000, 12)
    assert x["estimate"] == 0.5
    assert x["question_ci95"] == x["question_and_seed_ci95"] == [0, 1]


def test_constant_pair_gain_and_impossible_data():
    assert cluster_intervals(np.ones((10, 5)), 200, 1)["question_ci95"] == [1, 1]
    with pytest.raises(ValueError):
        cluster_intervals(np.array([[0, -2], [1, 0]]), 15, 4)


@pytest.mark.parametrize("estimate,lo,hi,wins,outcome", [
    (.02, .001, .04, 4, "hard"), (.02, 0., .05, 5, "inconclusive"),
    (.02, .01, .04, 3, "inconclusive"), (.019, .01, .03, 5, "inconclusive"),
    (-.02, -.04, -.01, 1, "uniform"), (-.02, -.04, 0, 0, "inconclusive")
])
def test_decision_boundaries(estimate, lo, hi, wins, outcome):
    gains = [1]*wins + [-1]*(5-wins)
    assert decide(estimate, [lo, hi], gains) == outcome


def test_question_wins_ties_losses():
    x = np.zeros((4, len(METHODS)), dtype=int)
    for s in SEEDS:
        x[:, METHODS.index(f"hard-{s}")] = [2, 1, 2, 2]
        x[:, METHODS.index(f"uniform-{s}")] = [0, 2, 2, 1]
    summary = group_summary(x, primary=True)
    assert summary["paired"]["17"] == {"wins": 2, "losses": 1, "ties": 1, "gain": .25}
    assert summary["methods"]["hard"]["recall"] == 7/8
    assert summary["consistent_wins"] == 2 and summary["consistent_losses"] == 1
    assert summary["difference"] == .25


def test_rotation_preserves_type_and_has_no_fixed_points():
    x = ["A", "B", "A", "B", "A", "A", "B"]
    out = donors(x, 1)
    assert sorted(out.tolist()) == list(range(len(x)))
    assert all(x[i] == x[j] and i != j for i, j in enumerate(out))
    with pytest.raises(ValueError):
        donors(x, 3)


def test_export_and_stable_ties(tmp_path):
    p = tmp_path / "ranks.csv"
    pairs = [(0, 4), (0, 5), (8, 9)]
    rows = [{"id": str(i), "type": "bridge"} for i in range(len(pairs))]
    gold = np.array([[i in pair for i in range(10)] for pair in pairs])
    dump(p, rows, gold, {m: np.ones((3, 10)) for m in METHODS})
    _, counts = read_ranks(p)
    assert counts[:, 0].tolist() == [2, 1, 0]
    p.write_text(p.read_text().replace("1,5,", "1,1,", 1))
    with pytest.raises(ValueError, match="ranks"):
        read_ranks(p)


def test_review_deduplicates_before_unblinding():
    selections = [{"id": "q", "hard": "1 5", "uniform-17": "5 7"}]
    expected = sample(selections)
    assert len(expected) == 3
    labels = [dict(tag=k, reason="named entity", judgment="none") for k in expected]
    result = unblind(selections, labels)
    assert [result["counts"][k]["none"] for k in ("hard", "uniform", "unique")] == [2, 2, 3]
    with pytest.raises(ValueError):
        unblind(selections, labels[:-1])


def test_blind_development_sample_is_balanced_and_order_independent():
    rows = []
    for i in range(25):
        x, y = ((2, 6) if i % 2 else (6, 2))
        rows.append({"id": str(i), "type": "bridge", "hard-17_1": 1, "hard-17_2": x,
                     "uniform-17_1": 1, "uniform-17_2": y})
    rows.append(dict(rows[0], id="omit", type="comparison"))
    sample = make_sample(rows)
    assert sample == make_sample(rows[::-1])
    assert len(sample) == 16 and all(r["id"] != "omit" for r in sample.values())
    ratings = [dict(tag=k, reason="test", judgment="covered") for k in sample]
    out = reveal(rows, ratings)
    assert all(v["covered"] == 8 for v in out["by_losing_arm"].values())
    ratings[0]["judgment"] = "unexpected"
    with pytest.raises(ValueError):
        reveal(rows, ratings)


def test_unbalanced_sample_uses_all_of_the_smaller_group():
    rows = [{"id": str(i), "type": "bridge", "hard-17_1": 5, "hard-17_2": 1,
             "uniform-17_1": 8, "uniform-17_2": 7} for i in range(5)]
    with pytest.raises(ValueError):
        make_sample(rows)
    rows.append({"id": "rare", "type": "bridge", "hard-17_1": 1, "hard-17_2": 8,
                 "uniform-17_1": 4, "uniform-17_2": 3})
    sample = make_sample(rows)
    assert len(sample) == 2 and "rare" in {r["id"] for r in sample.values()}
