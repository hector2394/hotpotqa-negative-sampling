"""TinyBERT cross-encoder. Tokens are held on the CPU between steps."""
from __future__ import annotations

import os
import platform
import random

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ.setdefault("RAYON_NUM_THREADS", "4")

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from safetensors.torch import load_file
from transformers import BertForSequenceClassification, BertTokenizerFast

from fetch import CE_REV, MODEL
from ranking import passages
from selection import SPEC


def reset(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")


def environment(device):
    return dict(python=platform.python_version(), platform=platform.platform(),
                torch=torch.__version__, transformers=transformers.__version__, numpy=np.__version__,
                device=device, gpu=torch.cuda.get_device_name() if device == "cuda" else None,
                cuda=torch.version.cuda, model_revision=CE_REV, threads=torch.get_num_threads())


def tokenizer():
    return BertTokenizerFast.from_pretrained(MODEL, local_files_only=True)


def model_for(device, checkpoint=None):
    model, info = BertForSequenceClassification.from_pretrained(
        MODEL, local_files_only=True, use_safetensors=True, output_loading_info=True, attn_implementation="eager")
    if info["missing_keys"] or info["mismatched_keys"] or info["error_msgs"]:
        raise RuntimeError(f"Incomplete pretrained model: {info}")
    if checkpoint is not None:
        model.load_state_dict(load_file(str(checkpoint), device="cpu"), strict=True)
    return model.to(device).eval()


def batch_text(tok, questions, documents):
    return dict(tok(questions, documents, padding="max_length", truncation="only_second",
                    max_length=SPEC["tokens"], return_tensors="pt"))


def encode(tok, rows):
    parts = []
    for i in range(0, len(rows), 64):
        group = rows[i:i+64]
        queries = [r["question"] for r in group for _ in range(10)]
        docs = [doc for r in group for doc in passages(r)]
        parts.append(batch_text(tok, queries, docs))
    return {k: torch.cat([chunk[k] for chunk in parts]).view(len(rows), 10, -1) for k in parts[0]}


def select_inputs(tensors, plan):
    ids = torch.as_tensor(plan, dtype=torch.long)
    batch = torch.arange(len(ids))[:, None]
    return {k: v[batch, ids] for k, v in tensors.items()}


def forward(model, tensors, indices, device):
    width = tensors["input_ids"].shape[1]
    inputs = {k: v[indices].flatten(0, 1).to(device) for k, v in tensors.items()}
    return model(**inputs).logits.reshape(-1, width)


def loss_for(scores):
    """First two scores are positives. The remaining two or eight are training negatives."""
    if scores.ndim != 2 or scores.shape[1] not in (4, 10) or not scores.shape[0]:
        raise ValueError("Expected a nonempty grid of two positives and two or eight negatives")
    return F.softplus(scores[:, None, 2:] - scores[:, :2, None]).mean()


@torch.inference_mode()
def predict(model, tensors, device):
    model.eval()
    if tensors["input_ids"].shape[1] != 10:
        raise ValueError("Evaluation must rank all ten candidates")
    b = SPEC["microbatch"]
    scores = [forward(model, tensors, slice(i, i+b), device)
              for i in range(0, len(tensors["input_ids"]), b)]
    result = torch.cat(scores).cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError("Non-finite model prediction")
    return result


def labels(rows):
    y = np.array([r["gold"] for r in rows], dtype=bool)
    if y.shape != (len(rows), 10) or (y.sum(axis=1) != 2).any():
        raise ValueError("Invalid annotation counts")
    return y
