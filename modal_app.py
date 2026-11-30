"""Search-R1 + LoRA on Modal.

One-time setup
    modal run modal_app.py::prepare_data                 # NQ+HotpotQA train, val, Bamboogle -> /data/datasets
    modal run modal_app.py::download_wiki                # wiki-18 corpus + E5 flat index (~80 GB) -> /wiki
    modal run modal_app.py::inspect_mask                 # print a tokenised trajectory with its loss mask
    modal run modal_app.py::retriever_check              # E5 retriever answers a few queries

Training (GRPO or PPO; presets smoke | pilot | main; extra overrides "k=v,k=v")
    modal run modal_app.py::train --algo grpo --preset smoke
    modal run --detach modal_app.py::train --algo grpo --preset main
    modal run --detach modal_app.py::train --algo ppo  --preset main --overrides "micro_batch_size=2"

Evaluation on Bamboogle
    modal run modal_app.py::evaluate --mode direct --name direct
    modal run modal_app.py::evaluate --mode search --adapter /data/runs/grpo-main/best --name grpo
    modal run modal_app.py::evaluate --mode search --adapter /data/runs/ppo-main/best  --name ppo
    modal run modal_app.py::results_table

Environment knobs (read locally at launch): TRAIN_GPU (default A100-80GB),
RETRIEVER_GPU (default none -> CPU flat index; e.g. L40S -> fp16 GPU index).
"""
from __future__ import annotations

import os
from pathlib import Path

import modal

ROOT = Path(__file__).parent
APP_NAME = "search-r1-lora"
TRAIN_GPU = os.environ.get("TRAIN_GPU", "A100-80GB")
RETRIEVER_GPU = os.environ.get("RETRIEVER_GPU") or None

app = modal.App(APP_NAME)
data_vol = modal.Volume.from_name("search-r1-lora", create_if_missing=True)
wiki_vol = modal.Volume.from_name("search-r1-wiki", create_if_missing=True)

INDEX_PATH = "/wiki/e5_Flat.index"
CORPUS_PATH = "/wiki/wiki-18.jsonl"

train_image = (
    modal.Image.from_registry("nvidia/cuda:13.1.1-devel-ubuntu24.04", add_python="3.12")
    .apt_install("libnuma1", "git")
    .pip_install_from_requirements(str(ROOT / "requirements.txt"))
    .env({"HF_HOME": "/data/huggingface", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_python_source("search_r1_lora")
)

retriever_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.13.0", "transformers==5.19.0", "datasets==5.1.0", "huggingface_hub",
                 "numpy", "faiss-gpu-cu12" if RETRIEVER_GPU else "faiss-cpu")
    .env({"HF_HOME": "/wiki/huggingface"})
    .add_local_python_source("search_r1_lora")
)


# --------------------------------------------------------------------------- data
@app.function(image=train_image, cpu=8, memory=32768, timeout=3600, volumes={"/data": data_vol})
def prepare_data(val_per_source: int = 500):
    import json

    from search_r1_lora.data import prepare

    manifest = prepare("/data/datasets", val_per_source=val_per_source)
    data_vol.commit()
    print(json.dumps(manifest, indent=2))


@app.function(image=retriever_image, cpu=8, memory=16384, timeout=6 * 3600, volumes={"/wiki": wiki_vol})
def download_wiki():
    """Official artefacts: PeterJinGo/wiki-18-e5-index (split in parts) + PeterJinGo/wiki-18-corpus."""
    import shutil
    import tarfile

    from huggingface_hub import hf_hub_download

    tmp = Path("/wiki/_download")
    tmp.mkdir(parents=True, exist_ok=True)
    if not Path(INDEX_PATH).exists():
        parts = [hf_hub_download("PeterJinGo/wiki-18-e5-index", f, repo_type="dataset", local_dir=tmp)
                 for f in ("part_aa", "part_ab")]
        with open(INDEX_PATH + ".partial", "wb") as out:
            for p in parts:
                with open(p, "rb") as f:
                    shutil.copyfileobj(f, out, length=64 << 20)
        os.replace(INDEX_PATH + ".partial", INDEX_PATH)
        wiki_vol.commit()
    if not Path(CORPUS_PATH).exists():
        gz = hf_hub_download("PeterJinGo/wiki-18-corpus", "wiki-18.jsonl.gz", repo_type="dataset", local_dir=tmp)
        # The file is a gzipped *tar* (member .../wiki_dump.jsonl), not a gzipped jsonl: a plain gunzip
        # leaves a 512-byte tar header in front of the first record and NUL padding at the end.
        with tarfile.open(gz, "r:gz") as tar:
            member = next(m for m in tar if m.isfile() and m.name.endswith(".jsonl"))
            with tar.extractfile(member) as f, open(CORPUS_PATH + ".partial", "wb") as out:
                shutil.copyfileobj(f, out, length=64 << 20)
        os.replace(CORPUS_PATH + ".partial", CORPUS_PATH)
        wiki_vol.commit()
    shutil.rmtree(tmp, ignore_errors=True)
    wiki_vol.commit()
    for p in (INDEX_PATH, CORPUS_PATH):
        print(p, f"{Path(p).stat().st_size / 1024**3:.1f} GiB")


SOURCE_VOLUME = "info7375-ghouse-retrieval"   # a classmate's verified copy (read-only mount)
SOURCE_DIR = "/src/wiki18-e5"


@app.function(image=retriever_image, cpu=4, memory=8192, timeout=4 * 3600,
              volumes={"/wiki": wiki_vol, "/src": modal.Volume.from_name(SOURCE_VOLUME).read_only()})
def copy_wiki_from_volume():
    """Copy index + corpus from SOURCE_VOLUME, verifying sha256, sizes and corpus row count against the
    source's assets_manifest.json in the same streaming pass. Files are renamed into place only if they match."""
    import hashlib
    import json
    import shutil
    import time

    src = Path(SOURCE_DIR)
    manifest = json.loads((src / "assets_manifest.json").read_text())
    shutil.rmtree("/wiki/_download", ignore_errors=True)

    def copy(name: str, dst: str, sha: str, size: int, count_lines: bool = False) -> dict:
        t0, h, n, lines = time.time(), hashlib.sha256(), 0, 0
        with open(src / name, "rb") as f, open(dst + ".partial", "wb") as out:
            while chunk := f.read(64 << 20):
                h.update(chunk)
                out.write(chunk)
                n += len(chunk)
                if count_lines:
                    lines += chunk.count(b"\n")
        ok = h.hexdigest() == sha and n == size
        result = {"file": name, "bytes": n, "sha256": h.hexdigest(), "sha256_ok": h.hexdigest() == sha,
                  "size_ok": n == size, "seconds": round(time.time() - t0)}
        if count_lines:
            result |= {"rows": lines, "rows_ok": lines == manifest["corpus_rows"]}
            ok = ok and lines == manifest["corpus_rows"]
        if not ok:
            os.remove(dst + ".partial")
            raise RuntimeError(f"verification failed: {result}")
        os.replace(dst + ".partial", dst)
        wiki_vol.commit()
        print(json.dumps(result), flush=True)
        return result

    results = [copy("e5_Flat.index", INDEX_PATH, manifest["index_sha256"], manifest["index_bytes"]),
               copy("wiki-18.jsonl", CORPUS_PATH, manifest["corpus_sha256"], manifest["corpus_bytes"], True)]
    with open(CORPUS_PATH) as f:  # first record must be clean JSON (no tar header)
        first = json.loads(f.readline())
    provenance = {"copied_from": f"{SOURCE_VOLUME}:{SOURCE_DIR}", "source_manifest": manifest,
                  "verification": results, "first_record_keys": sorted(first),
                  "copied_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    Path("/wiki/provenance.json").write_text(json.dumps(provenance, indent=2))
    wiki_vol.commit()
    print(json.dumps({"first_record": {k: str(v)[:80] for k, v in first.items()}}))


# --------------------------------------------------------------------------- retriever
# Cost: 16 cores x $0.047 + 80 GiB x $0.008 ~= $1.39/h (was 160 GiB, ~$2.03/h). The flat index is 60.1 GiB in
# RAM; the corpus is a memory-mapped Arrow file. One container only (calls from parallel runs queue up
# instead of starting a second 150 s / 60 GiB load), and it shuts down 5 min after the last call.
@app.cls(image=retriever_image, cpu=16, memory=80 * 1024, gpu=RETRIEVER_GPU, timeout=24 * 3600,
         scaledown_window=5 * 60, max_containers=1, volumes={"/wiki": wiki_vol})
class E5Retriever:
    """wiki-18 + intfloat/e5-base-v2 + FAISS flat IP index, top-k passages (paper setup)."""

    @modal.enter()
    def load(self):
        import time

        from search_r1_lora.retriever import E5FaissEngine

        t0 = time.time()
        self.engine = E5FaissEngine(INDEX_PATH, CORPUS_PATH, use_gpu_index=RETRIEVER_GPU is not None)
        print(f"retriever ready in {time.time() - t0:.0f}s", flush=True)

    @modal.method()
    def search(self, queries: list[str], topk: int = 3) -> list[list[dict]]:
        return self.engine.search(queries, topk)

    @modal.method()
    def describe(self) -> dict:
        return self.engine.describe()


class _ClsRetriever:
    """Adapter so the trainer/evaluator can call the Modal class like any other backend."""

    def __init__(self):
        self.obj = E5Retriever()

    def search(self, queries, topk):
        return self.obj.search.remote(queries, topk) if queries else []

    def describe(self):
        return self.obj.describe.remote()


@app.function(image=retriever_image, timeout=3600)
def retriever_check():
    import json
    import time

    r = _ClsRetriever()
    t0 = time.time()
    print(json.dumps(r.describe(), indent=2))
    print(f"cold start (index + corpus load): {time.time() - t0:.0f}s", flush=True)
    queries = ["who wrote hamlet", "capital of australia", "Rick Scott governor of Florida Hurricane Irma",
               "first African American mayor of New York City"]
    t0 = time.time()
    results = r.search(queries, 3)
    print(f"warm search, {len(queries)} queries: {time.time() - t0:.2f}s")
    for q, docs in zip(queries, results):
        print("Q:", q)
        for d in docs:
            print("   ", d["contents"][:160].replace("\n", " | "))
    batch = [f"{q} {i}" for i in range(64) for q in queries][:256]
    t0 = time.time()
    r.search(batch, 3)
    print(f"warm search, {len(batch)} queries: {time.time() - t0:.2f}s")


# --------------------------------------------------------------------------- inspection
@app.function(image=train_image, cpu=2, memory=8192, timeout=900, volumes={"/data": data_vol})
def inspect_mask():
    """Unit-sized masking check with the real Qwen tokenizer and a scripted policy."""
    from transformers import AutoTokenizer

    from search_r1_lora.prompts import build_prompt
    from search_r1_lora.retriever import MockRetriever
    from search_r1_lora.rollout import run_rollouts

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct")
    script = iter(["<think>I need the capital.</think>\n<search> capital of France </search>",
                   "<think>Doc 1 says Paris.</think>\n<answer> Paris </answer>"])
    enc = lambda s: tok.encode(s, add_special_tokens=False)  # noqa: E731
    gen = lambda prompts, max_tokens: [enc(next(script)) for _ in prompts]  # noqa: E731
    prompt = enc(build_prompt(tok, "What is the capital of France", "search"))
    (t,) = run_rollouts([prompt], gen, MockRetriever(), enc, tok.decode, topk=1)
    print(f"prompt tokens: {len(prompt)} (mask 0, not part of the response)\n")
    print(f"{'mask':>4}  token")
    for tid, m in zip(t.response_ids, t.loss_mask):
        print(f"{m:>4}  {tok.decode([tid])!r}")
    trained = tok.decode([i for i, m in zip(t.response_ids, t.loss_mask) if m])
    masked = tok.decode([i for i, m in zip(t.response_ids, t.loss_mask) if not m])
    print("\nTRAINABLE TEXT:\n", trained, "\n\nMASKED (observation) TEXT:\n", masked)
    assert "<search> capital of France </search>" in trained and "<answer> Paris </answer>" in trained
    assert "Paris is the capital" in masked and "<information>" in masked and "Paris is the capital" not in trained
    print("\nmask check passed")


# --------------------------------------------------------------------------- training
@app.function(image=train_image, gpu=TRAIN_GPU, cpu=8, memory=96 * 1024, timeout=24 * 3600,
              volumes={"/data": data_vol}, secrets=[modal.Secret.from_dict({"VLLM_LOGGING_LEVEL": "WARNING"})])
def train(algo: str = "grpo", preset: str = "smoke", overrides: str = ""):
    from search_r1_lora.config import make_config, parse_overrides
    from search_r1_lora.trainer import Trainer

    cfg = make_config(algo, preset, parse_overrides(overrides))
    retriever = _ClsRetriever() if cfg.retriever == "modal" else None
    trainer = Trainer(cfg, on_save=data_vol.commit, retriever=retriever)
    trainer.train()
    data_vol.commit()
    print("run dir:", trainer.run_dir)


# --------------------------------------------------------------------------- evaluation
@app.function(image=train_image, gpu=TRAIN_GPU, cpu=8, memory=64 * 1024, timeout=4 * 3600, volumes={"/data": data_vol})
def evaluate(mode: str = "direct", adapter: str = "", name: str = "", data_file: str = "/data/datasets/bamboogle.jsonl",
             retriever: str = "modal", limit: int = 0):
    from search_r1_lora.evaluate import evaluate as run_eval
    from search_r1_lora.retriever import MockRetriever

    if mode not in ("direct", "search"):
        raise ValueError(f"mode must be direct or search, got {mode!r}")
    if retriever not in ("modal", "mock"):
        raise ValueError(f"retriever must be 'modal' (E5 wiki-18) or 'mock' (smoke only), got {retriever!r}")
    data_vol.reload()
    r = None
    if mode == "search":
        r = _ClsRetriever() if retriever == "modal" else MockRetriever()  # mock runs get a -MOCK name
    name = name or (mode if not adapter else Path(adapter).parent.name)
    run_eval("Qwen/Qwen2.5-3B-Instruct", data_file, f"/data/eval/{name}", mode, retriever=r,
             adapter_path=adapter or None, name=name, limit=limit or None)
    data_vol.commit()


@app.function(image=train_image, volumes={"/data": data_vol})
def results_table():
    import json

    paper = {"direct": 0.024, "grpo": 0.232, "ppo": 0.264}
    print("| Experiment | Paper EM | Your EM | Correct / total | Searches/q | Notes |")
    print("|---|---:|---:|---:|---:|---|")
    skipped = []
    for d in sorted(Path("/data/eval").glob("*/summary.json")):
        s = json.loads(d.read_text())
        if not s.get("paper_comparable_retrieval", s["mode"] == "direct"):
            skipped.append(s["name"])
            continue
        key = next((k for k in paper if k in s["name"]), None)
        print(f"| {s['name']} | {paper.get(key, '-')} | {s['em']:.3f} | {s['correct']}/{s['n']} | "
              f"{s['mean_searches']:.2f} | {s['mode']}, retriever={s.get('retriever', {}).get('kind')}, "
              f"adapter={s['adapter']} |")
    if skipped:
        print("\nNot shown (mock or unverified retriever, not paper-comparable):", ", ".join(skipped))
