"""Bamboogle (or any jsonl split) evaluation, identical settings for every experiment.

mode="direct": base model, DIRECT_TEMPLATE, single generation, no search, no adapter.
mode="search": SEARCH_TEMPLATE, multi-turn rollout with the retriever, optional LoRA adapter.

Fixed across runs: example order (file order), prompts, extraction (last <answer>), normalisation
(official qa_em), retriever / top-k, action budget, greedy decoding, max lengths.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from .data import load_jsonl
from .prompts import build_prompt
from .reward import em_check, extract_answer, normalize_answer, subem_check
from .retriever import describe_retriever
from .rollout import run_rollouts

EVAL_SETTINGS = dict(temperature=0.0, max_turns=4, max_response_length=500, max_obs_length=500,
                     max_context_length=4096, topk=3)


def evaluate(model_id: str, data_file: str, out_dir: str, mode: str, retriever=None, adapter_path: str | None = None,
             name: str = "", settings: dict | None = None, limit: int | None = None) -> dict:
    from huggingface_hub import HfApi
    from transformers import AutoTokenizer

    from .vllm_engine import VLLMGenerator

    s = {**EVAL_SETTINGS, **(settings or {})}
    if mode == "search" and retriever is None:
        raise ValueError("search mode needs a retriever")
    retriever_info = describe_retriever(retriever) if mode == "search" else {"kind": "none"}
    if retriever_info.get("paper_comparable") is False and "MOCK" not in name:
        name = f"{name or mode}-MOCK"
        out_dir = f"{out_dir.rstrip('/')}-MOCK"
    examples = load_jsonl(data_file)[:limit]
    tok = AutoTokenizer.from_pretrained(model_id)
    try:
        model_revision = HfApi().model_info(model_id).sha
    except Exception:
        model_revision = "unknown"

    engine = VLLMGenerator(model_id, s["max_context_length"], 0.85, seed=0, enable_lora=adapter_path is not None)
    engine.set_adapter(adapter_path)
    encode = lambda x: tok.encode(x, add_special_tokens=False)  # noqa: E731
    prompts = [build_prompt(tok, ex["question"], mode) for ex in examples]

    t0 = time.time()
    if mode == "direct":
        gen = engine.make_generate(s["temperature"], stop=["</answer>"])
        outs = gen([encode(p) for p in prompts], [s["max_response_length"]] * len(prompts))
        raw = [tok.decode(o) for o in outs]
        trajs = [None] * len(examples)
    elif mode == "search":
        trajs = run_rollouts([encode(p) for p in prompts], engine.make_generate(s["temperature"]), retriever,
                             encode, tok.decode, max_turns=s["max_turns"], max_response_length=s["max_response_length"],
                             max_obs_length=s["max_obs_length"], max_context_length=s["max_context_length"],
                             topk=s["topk"])
        raw = [tok.decode(t.response_ids) for t in trajs]
    else:
        raise ValueError(mode)
    elapsed = time.time() - t0

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    records, correct, sub_correct = [], 0, 0
    gen_settings = {**s, "mode": mode, "adapter": adapter_path, "retriever": retriever_info}
    for ex, prompt, text, t in zip(examples, prompts, raw, trajs):
        model_text = t.model_text if t is not None else text
        answer = extract_answer(model_text)
        em = em_check(answer, ex["golden_answers"]) if answer is not None else 0
        sub = subem_check(answer, ex["golden_answers"]) if answer is not None else 0
        correct += em
        sub_correct += sub
        rec = {
            "question_id": ex["id"], "question": ex["question"], "reference_answers": ex["golden_answers"],
            "prompt": prompt, "raw_model_output": text, "extracted_answer": answer,
            "normalized_answer": normalize_answer(answer) if answer is not None else None,
            "exact_match_score": em, "substring_em": sub,
            "generation_settings": gen_settings, "model_id": model_id, "model_revision": model_revision,
        }
        if t is not None:
            rec |= {"termination": t.termination, "n_search": t.n_search, "n_invalid": t.n_invalid,
                    "search_queries": [e["query"] for e in t.events if e["type"] == "search"],
                    "retrieved_docs": [e["docs"] for e in t.events if e["type"] == "search"]}
        records.append(rec)

    n = len(examples)
    summary = {
        "name": name or mode, "mode": mode, "data_file": data_file, "n": n, "correct": correct,
        "em": correct / n, "em_str": f"{correct / n:.3f} ({correct}/{n})", "substring_em": sub_correct / n,
        "answer_rate": sum(r["extracted_answer"] is not None for r in records) / n,
        "mean_searches": sum(r.get("n_search", 0) for r in records) / n,
        "elapsed_s": elapsed, "model_id": model_id, "model_revision": model_revision,
        "adapter": adapter_path, "retriever": retriever_info,
        "paper_comparable_retrieval": mode == "direct" or retriever_info.get("paper_comparable") is True,
        "settings": gen_settings,
    }
    with open(out / "records.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("name", "em_str", "substring_em", "answer_rate", "mean_searches")}))
    return summary
