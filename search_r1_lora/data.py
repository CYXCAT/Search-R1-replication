"""Dataset preparation from FlashRAG (the source used by the official Search-R1 scripts).

train.jsonl       NQ train + HotpotQA train                       (training)
val.jsonl         random subset of NQ dev + HotpotQA dev           (validation / checkpoint selection)
bamboogle.jsonl   Bamboogle test (125 questions)                   (final test only)
"""
from __future__ import annotations

import json
import random
from pathlib import Path

REPO = "RUC-NLPIR/FlashRAG_datasets"


def _rows(ds, source: str) -> list[dict]:
    return [{"id": f"{source}-{r['id']}", "question": r["question"], "golden_answers": list(r["golden_answers"]),
             "data_source": source} for r in ds]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_jsonl(path: str | Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def prepare(out_dir: str, val_per_source: int = 500, seed: int = 42) -> dict:
    import datasets
    from huggingface_hub import HfApi

    revision = HfApi().dataset_info(REPO).sha
    load = lambda cfg, split: datasets.load_dataset(REPO, cfg, split=split, revision=revision)  # noqa: E731

    train = _rows(load("nq", "train"), "nq") + _rows(load("hotpotqa", "train"), "hotpotqa")
    rng = random.Random(seed)
    val = []
    for cfg in ("nq", "hotpotqa"):
        rows = _rows(load(cfg, "dev"), cfg)
        rng.shuffle(rows)
        val += rows[:val_per_source]
    rng.shuffle(val)
    bamboogle = _rows(load("bamboogle", "test"), "bamboogle")

    out = Path(out_dir)
    write_jsonl(out / "train.jsonl", train)
    write_jsonl(out / "val.jsonl", val)
    write_jsonl(out / "bamboogle.jsonl", bamboogle)
    manifest = {
        "source": REPO, "revision": revision, "seed": seed,
        "train": {"files": ["nq/train", "hotpotqa/train"], "count": len(train)},
        "val": {"files": ["nq/dev", "hotpotqa/dev"], "per_source": val_per_source, "count": len(val)},
        "bamboogle": {"files": ["bamboogle/test"], "count": len(bamboogle)},
        "preprocessing": "question.strip(), append '?' if missing (at prompt time); golden_answers kept as list",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest
