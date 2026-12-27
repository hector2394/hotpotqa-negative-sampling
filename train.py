"""Mine on training rows only. Fit every matched arm and save the fixed last epoch."""
from __future__ import annotations

import argparse
import gc
import hashlib
import math
import time

from net import (encode, environment, forward, labels, loss_for, model_for, predict,
                 reset, select_inputs, tokenizer)
import numpy as np
import torch
from safetensors.torch import save_file
from transformers import get_linear_schedule_with_warmup

from corpus import read_rows
from data import ORIGINAL, data_path
from fetch import sha, verify
from ranking import summarize
from runfiles import (LOCK, RUN, SEALED, TRAINED, check_run, commit, identity,
                      lock_file, read, require_fit)
from selection import NAMES, SEEDS, SPEC, jobs, make_selections, write_selections


def step_loss(model, x, order, device):
    """Accumulate the mean gradient across equally sized microbatches."""
    chunks = order.split(SPEC["microbatch"])
    if len(chunks[-1]) != len(chunks[0]):
        raise ValueError("This recipe requires equal microbatches")
    values = []
    for indices in chunks:
        loss = loss_for(forward(model, x, indices, device)) / len(chunks)
        loss.backward()
        values.append(loss.detach())
    return torch.stack(values).sum()


def smoke(device, tok, rows):
    reset(SEEDS[0])
    rows = rows[:SPEC["questions_per_update"]]
    inputs = encode(tok, rows)
    # This isolated check uses two sampled negatives and no mining or test data.
    chosen = make_selections(rows, np.zeros((len(rows), 10)))[f"uniform-{SEEDS[0]}"]
    x = select_inputs(inputs, chosen)
    model = model_for(device)
    model.eval()
    opt = torch.optim.AdamW(model.parameters(), lr=SPEC["lr"], weight_decay=SPEC["weight_decay"])
    start = model.classifier.weight.detach().clone()
    losses = []
    for _ in range(12):
        opt.zero_grad(set_to_none=True)
        loss = step_loss(model, x, torch.arange(len(rows)), device)
        torch.nn.utils.clip_grad_norm_(model.parameters(), SPEC["max_norm"], error_if_nonfinite=True)
        opt.step()
        losses.append(float(loss))
    change = float((start - model.classifier.weight.detach()).abs().max())
    if not (change > 0 and losses[-1] < losses[0]):
        raise ValueError("Smoke check failed")
    return dict(losses_before_steps=losses, classifier_max_change=change, dropout=False)


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def fit(name, seed, device, tx, plan, dx, dy):
    path = RUN / f"{name}.json"
    weights = RUN / f"{name}.safetensors"
    saved = RUN / f"{name}.npy"
    if path.exists():
        record = read(path)
        require_fit(name, record)
        if record["name"] != name or record["identity"] != sha(LOCK):
            raise ValueError("Fit belongs to another run")
        print("Checked completed fit", name, flush=True)
        return record
    reset(seed)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    x = select_inputs(tx, plan)
    n, width = x["input_ids"].shape[:2]
    b = SPEC["questions_per_update"]
    if n % b or b % SPEC["microbatch"]:
        raise ValueError("Training must contain complete equal-size updates")
    steps = n // b * SPEC["epochs"]
    model = model_for(device)
    initial = model.classifier.weight.detach().clone()
    opt = torch.optim.AdamW(model.parameters(), lr=SPEC["lr"], weight_decay=SPEC["weight_decay"])
    sched = get_linear_schedule_with_warmup(opt, int(SPEC["warmup"]*steps), steps)
    rng = np.random.default_rng(seed)
    order_hash = hashlib.sha256()
    history = []
    sync(device)
    start = time.perf_counter()
    for epoch in range(1, SPEC["epochs"]+1):
        tic = time.perf_counter()
        order = rng.permutation(n)
        order_hash.update(order.astype("<i8").tobytes())
        losses, norms = [], []
        model.train()
        for step, indices in enumerate(torch.from_numpy(order).split(b), start=1):
            opt.zero_grad(set_to_none=True)
            loss = step_loss(model, x, indices, device)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), SPEC["max_norm"])
            opt.step()
            sched.step()
            losses.append(loss)
            norms.append(norm.detach())
            if step in (16, 128, 256, 384, 512):
                partial = float(torch.stack(losses).mean())
                if not math.isfinite(partial):
                    raise ValueError("Non-finite training loss")
                print(name, "epoch", epoch, "step", step, "loss", round(partial, 5),
                      "seconds", round(time.perf_counter()-tic, 1), flush=True)
        mean_loss = float(torch.stack(losses).mean())
        mean_norm = float(torch.stack(norms).mean())
        if not math.isfinite(mean_norm) or not mean_norm > 0:
            raise ValueError("Invalid gradient norm")
        sync(device)
        training_seconds = time.perf_counter() - tic
        scores = predict(model, dx, device)
        dev = summarize(scores, dy)
        history.append(dict(epoch=epoch, training_loss=mean_loss, mean_gradient_norm=mean_norm,
                            train_seconds=training_seconds, dev=dev))
        print(name, "epoch", epoch, "dev both@5", round(dev["both_at_5"]*len(dy)), "/", len(dy), flush=True)
    total = time.perf_counter()-start
    state = torch.cuda.get_rng_state() if device == "cuda" else torch.get_rng_state()
    delta = float((initial-model.classifier.weight.detach()).abs().max())
    if not delta > 0:
        raise ValueError("Classifier did not change")
    save_file(model.state_dict(), str(weights))
    np.save(saved, scores)
    record = dict(name=name, seed=seed, identity=sha(LOCK), history=history, weights=sha(weights),
                  development_scores=sha(saved), classifier_max_change=delta, updates=steps,
                  parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  train_pairs=steps*b*width, comparisons=steps*b*2*(width-2),
                  order_sha256=order_hash.hexdigest(), end_rng_sha256=hashlib.sha256(state.numpy().tobytes()).hexdigest(),
                  elapsed_seconds=total, peak_mib=torch.cuda.max_memory_allocated()/2**20 if device == "cuda" else None)
    commit(path, record)
    return record


def start(device="cuda", smoke_only=False):
    verify()
    reset(SEEDS[0])
    env = environment(device)
    print(env, flush=True)
    for part in ("train", "dev"):
        if sha(data_path(part)) != ORIGINAL[part]:
            raise ValueError(f"{part} split changed")
    rows = read_rows("train")
    tok = tokenizer()
    if smoke_only:
        print(smoke(device, tok, rows), flush=True)
        return
    if SEALED.exists():
        raise FileExistsError("This run has already entered the test phase.")
    lock_file(LOCK, identity(env))
    if TRAINED.exists():
        check_run(env)
        print("All fits already complete", flush=True)
        return
    if not (RUN / "smoke.json").exists():
        check = smoke(device, tok, rows)
        commit(RUN / "smoke.json", check)
        print("Fixed-batch check", check, flush=True)
    print("Encoding the training and development sets", flush=True)
    dev = read_rows("dev")
    tx, dx = encode(tok, rows), encode(tok, dev)
    dy = labels(dev)
    labels(rows)
    reset(SEEDS[0])
    mine = RUN / "mining.json"
    if not mine.exists():
        frozen = model_for(device)
        sync(device)
        tic = time.perf_counter()
        train_scores = predict(frozen, tx, device)
        elapsed = time.perf_counter()-tic
        np.save(RUN / "train-frozen.npy", train_scores)
        np.save(RUN / "frozen.npy", predict(frozen, dx, device))
        del frozen
        commit(mine, dict(elapsed_seconds=elapsed, pairs=len(rows)*10, identity=sha(LOCK),
                          train=sha(RUN/"train-frozen.npy"), dev=sha(RUN/"frozen.npy")))
    info = read(mine)
    if (info["identity"] != sha(LOCK) or sha(RUN/"train-frozen.npy") != info["train"]
            or sha(RUN/"frozen.npy") != info["dev"]):
        raise ValueError("Frozen scores changed")
    logits = np.load(RUN/"train-frozen.npy", allow_pickle=False)
    plans = make_selections(rows, logits)
    write_selections(RUN / "selections.csv", rows, logits, plans)
    print("Training negatives fixed. Mining seconds", round(info["elapsed_seconds"], 1), flush=True)
    fits = {}
    for arm, seed in jobs():
        name = f"{arm}-{seed}"
        fits[name] = fit(name, seed, device, tx, plans[name], dx, dy)
        gc.collect()
    for s in SEEDS:
        same_order = {fits[f"{a}-{s}"]["order_sha256"] for a in SPEC["arms"]}
        if len(same_order) != 1 or fits[f"hard-{s}"]["end_rng_sha256"] != fits[f"uniform-{s}"]["end_rng_sha256"]:
            raise ValueError("Paired randomness check failed")
    if set(fits) != set(NAMES) or read(LOCK) != identity(env):
        raise ValueError("Missing fit or changed source")
    paths = ["smoke.json", "train-frozen.npy", "frozen.npy", "mining.json", "selections.csv"]
    commit(TRAINED, dict(identity=sha(LOCK), fits=fits, inputs={p: sha(RUN/p) for p in paths}))
    check_run(env)
    print("Matched training complete. No new test outcomes used.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    start(args.device, args.smoke)
