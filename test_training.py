from __future__ import annotations

import itertools
import random
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from net import loss_for, predict, select_inputs, torch
from data import accept
from ranking import summarize
from runfiles import lock_file
from selection import ARMS, NAMES, SEEDS, jobs, make_selections, positions
from train import step_loss

GOLD = [False, True, False, False, True, False, False, False, False, False]
SCORES = [0, 946, 80, 80, -1, 80, 1, 10, 4, 83]


def test_hard_excludes_positives_stable_tie_and_position_order():
    assert positions("a", GOLD, SCORES, "hard", 17) == [1, 4, 2, 9]
    assert positions("a", GOLD, [1]*10, "hard", 17) == [1, 4, 0, 2]
    assert positions("a", GOLD, SCORES, "all", 17) == [1, 4, 0, 2, 3, 5, 6, 7, 8, 9]


def test_uniform_independent_and_replayable():
    state = random.getstate()
    choices = [tuple(positions(str(i), GOLD, SCORES, "uniform", 43)[2:]) for i in range(500)]
    assert random.getstate() == state
    assert choices[2] == tuple(positions("2", GOLD, [0]*10, "uniform", 43)[2:])
    assert set(choices) == set(itertools.combinations([0, 2, 3, 5, 6, 7, 8, 9], 2))


def test_exhaustive_positions_no_label_leaks():
    for a, b in itertools.combinations(range(10), 2):
        labels = [i in (a, b) for i in range(10)]
        for arm in ARMS:
            result = positions("q", labels, SCORES, arm, 17)
            assert result[:2] == [a, b]
            assert len(set(result)) == len(result) == (10 if arm == "all" else 4)
            assert all(not labels[i] for i in result[2:])


@pytest.mark.parametrize("changes", ["shape", "nan", "wrong gold", "unknown"])
def test_malformed_inputs(changes):
    scores = SCORES[:]
    gold = GOLD[:]
    arm = "hard"
    if changes == "shape":
        scores.pop()
    elif changes == "nan":
        scores[0] = float("nan")
    elif changes == "wrong gold":
        gold[5] = True
    else:
        arm = "oops"
    with pytest.raises(ValueError):
        positions("a", gold, scores, arm, 17)


def test_all_recipes_once():
    order = list(jobs())
    assert sorted(f"{a}-{s}" for a, s in order) == sorted(NAMES)
    assert Counter(s for _, s in order) == {s: len(ARMS) for s in SEEDS}
    rows = [{"id": q, "gold": GOLD} for q in ["x", "y"]]
    result = make_selections(rows, np.array([SCORES, SCORES]))
    assert set(result) == set(NAMES)
    with pytest.raises(ValueError):
        make_selections(rows + rows, np.zeros((4, 10)))


def test_gather_and_inference_fence():
    x = {"input_ids": torch.arange(20).reshape(2, 10, 1)}
    plan = [[3, 5, 0, 1], [1, 4, 7, 9]]
    subset = select_inputs(x, plan)
    assert subset["input_ids"].squeeze(-1).tolist() == [[3, 5, 0, 1], [11, 14, 17, 19]]
    with pytest.raises(ValueError, match="ten"):
        predict(torch.nn.Identity(), subset, "cpu")


@pytest.mark.parametrize("width", [4, 10])
def test_gradient_matches_scalar_pairwise_objective(width):
    data = torch.arange(2*width, dtype=torch.float64).reshape(2, width)/3
    x = data.clone().requires_grad_(True)
    loss = loss_for(x)
    naive = torch.stack([torch.log1p(torch.exp(row[n]-row[p]))
                         for row in x for p in (0, 1) for n in range(2, width)]).mean()
    torch.testing.assert_close(loss, naive)
    grad, = torch.autograd.grad(loss, (x,))
    ref, = torch.autograd.grad(naive, (x,))
    torch.testing.assert_close(grad, ref)
    assert torch.all(grad[:, :2] < 0) and torch.all(grad[:, 2:] > 0)


@pytest.mark.parametrize("width", [4, 10])
def test_accumulation_matches_full_batch(width):
    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.tensor(-0.2))

        def forward(self, input_ids):
            return SimpleNamespace(logits=self.w * input_ids)

    model = Toy()
    x = torch.linspace(-1, 1, 8*width).reshape(8, width, 1)
    actual = step_loss(model, {"input_ids": x}, torch.arange(8), "cpu")
    grad = model.w.grad.detach().clone()
    model.zero_grad(set_to_none=True)
    ref = loss_for((model.w * x).squeeze(-1))
    ref.backward()
    torch.testing.assert_close(actual, ref.detach())
    torch.testing.assert_close(grad, model.w.grad)


def test_metric_random_placements():
    gold = np.array([[j in pair for j in range(10)] for pair in itertools.combinations(range(10), 2)])
    scores = np.zeros_like(gold, dtype=float)
    assert summarize(scores, gold)["both_at_5"] == pytest.approx(2/9)


def test_reject_distractor_overlap_without_polluting_used_keys():
    row = lambda q: dict(id=q, question="different "+q, titles=[q+str(i) for i in range(10)],
                         bodies=[q+str(i)+" body" for i in range(10)])
    used = set()
    assert accept(row("a"), used)
    other = row("b")
    other["titles"][9] = "A9!!"
    assert not accept(other, used)
    assert len(used) == 22 and accept(row("b"), used)


def test_lock_roundtrip_refuses_drift(tmp_path):
    p = tmp_path / "lock.json"
    lock_file(p, {"x": 1})
    lock_file(p, {"x": 1})
    with pytest.raises(ValueError):
        lock_file(p, {"x": 2})
