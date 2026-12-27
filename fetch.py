"""Download only the pinned public training shards and safe model files."""
from __future__ import annotations

import hashlib
import shutil
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"
MODEL = CACHE / "model"
HP_REV = "1908d6afbbead072334abe2965f91bd2709910ab"
CE_REV = "81d1926f67cb8eee2c2be17ca9f793c7c3bd20cc"
BASE = {
    "hotpot": f"https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/{HP_REV}/distractor/",
    "model": f"https://huggingface.co/cross-encoder/ms-marco-TinyBERT-L2-v2/resolve/{CE_REV}/",
}
DIGESTS = {
    "hotpot/train-00000-of-00002.parquet": "76d3bb3048a7cc73c1958107c0c5872a00d7e7d00c105b81e92f6769e7822e68",
    "hotpot/train-00001-of-00002.parquet": "713661628434fbb19fff7392e2e321e4ed107e3c7c7784d0690946e5f722763f",
    "model/model.safetensors": "a0e7364ddf91ff7028f1102e1b91ac7a72e3db4061241bd84efe45c72c9af03a",
    "model/config.json": "2144195e107cd7ea61556478e7add12986ebfbc3085f924fc0b90c2410604879",
    "model/tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    "model/tokenizer_config.json": "a5c2e5a7b1a29a0702cd28c08a399b5ecc110c263009d17f7e3b415f25905fd8",
    "model/special_tokens_map.json": "3c3507f36dff57bce437223db3b3081d1e2b52ec3e56ee55438193ecb2c94dd6",
    "model/vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
}


def sha(path: Path) -> str:
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def verify(download: bool = False) -> None:
    for resource, digest in DIGESTS.items():
        path = CACHE / resource
        if not path.exists() and download:
            group, filename = resource.split("/")
            path.parent.mkdir(exist_ok=True, parents=True)
            partial = path.with_suffix(path.suffix + ".partial")
            print("Downloading", resource, flush=True)
            with urllib.request.urlopen(BASE[group] + filename, timeout=180) as src:
                with partial.open("wb") as dst:
                    shutil.copyfileobj(src, dst, 1 << 20)
            if sha(partial) != digest:
                raise ValueError(f"Bad download: {resource}")
            partial.replace(path)
        if not path.is_file() or sha(path) != digest:
            raise ValueError(f"Missing or modified {resource}. Check the cache and run fetch.py.")


if __name__ == "__main__":
    verify(download=True)
    print(f"Verified {len(DIGESTS)} inputs.")
