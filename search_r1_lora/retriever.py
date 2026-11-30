"""Retrieval backends.

All backends implement `search(queries: list[str], topk: int) -> list[list[dict]]` where each
doc dict has at least a "contents" field ("title\\ntext", the wiki-18 corpus format).

* MockRetriever   - tiny in-memory corpus with word-overlap scoring. Control-flow smoke tests ONLY;
                    never report results obtained with it as paper-comparable.
* HttpRetriever   - talks to the official Search-R1 retrieval_server.py (/retrieve endpoint).
* ModalRetriever  - calls the E5Retriever Modal class defined in modal_app.py.
* E5FaissEngine   - the engine itself (intfloat/e5-base-v2, mean pooling, L2-normalized,
                    "query: " prefix, FAISS flat inner-product index over wiki-18), matching
                    search_r1/search/retrieval_server.py.
"""
from __future__ import annotations

import re
from typing import Protocol


class Retriever(Protocol):
    def search(self, queries: list[str], topk: int) -> list[list[dict]]: ...


_MOCK_CORPUS = [
    "Paris\nParis is the capital and most populous city of France.",
    "Beijing\nBeijing is the capital of the People's Republic of China.",
    "Barack Obama\nBarack Obama was born in Honolulu, Hawaii, and served as the 44th president of the United States.",
    "Mount Everest\nMount Everest is Earth's highest mountain above sea level, located in the Himalayas.",
    "William Shakespeare\nWilliam Shakespeare was an English playwright born in Stratford-upon-Avon.",
    "Python (programming language)\nPython was created by Guido van Rossum and first released in 1991.",
    "Albert Einstein\nAlbert Einstein was a German-born theoretical physicist who developed the theory of relativity.",
    "Amazon River\nThe Amazon River in South America is the largest river by discharge volume of water in the world.",
]


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


class MockRetriever:
    """Word-overlap retrieval over a handful of passages (or a user-supplied list)."""

    def __init__(self, corpus: list[str] | None = None):
        self.corpus = corpus or _MOCK_CORPUS
        self._toks = [_tokens(c) for c in self.corpus]

    def describe(self) -> dict:
        return {"kind": "mock", "paper_comparable": False, "corpus_size": len(self.corpus),
                "note": "word-overlap over a tiny built-in corpus; control-flow tests only"}

    def search(self, queries: list[str], topk: int) -> list[list[dict]]:
        results = []
        for q in queries:
            qt = _tokens(q)
            scored = sorted(range(len(self.corpus)), key=lambda i: -len(qt & self._toks[i]))
            results.append([{"id": str(i), "contents": self.corpus[i]} for i in scored[:topk]])
        return results


class HttpRetriever:
    def __init__(self, url: str, timeout: float = 300.0):
        self.url = url
        self.timeout = timeout

    def describe(self) -> dict:
        return {"kind": "http", "url": self.url, "paper_comparable": None,
                "note": "external server; corpus/index not verified by this client"}

    def search(self, queries: list[str], topk: int) -> list[list[dict]]:
        import requests

        if not queries:
            return []
        resp = requests.post(self.url, json={"queries": queries, "topk": topk, "return_scores": True}, timeout=self.timeout)
        resp.raise_for_status()
        out = []
        for items in resp.json()["result"]:
            out.append([it["document"] if "document" in it else it for it in items])
        return out


class ModalRetriever:
    def __init__(self, app_name: str, cls_name: str = "E5Retriever"):
        import modal

        self._obj = modal.Cls.from_name(app_name, cls_name)()

    def describe(self) -> dict:
        return self._obj.describe.remote()

    def search(self, queries: list[str], topk: int) -> list[list[dict]]:
        if not queries:
            return []
        return self._obj.search.remote(queries, topk)


def describe_retriever(r) -> dict:
    return r.describe() if hasattr(r, "describe") else {"kind": type(r).__name__, "paper_comparable": None}


def build_retriever(kind: str, url: str = "", modal_app: str = "") -> Retriever:
    if kind == "mock":
        return MockRetriever()
    if kind == "http":
        return HttpRetriever(url)
    if kind == "modal":
        return ModalRetriever(modal_app)
    raise ValueError(f"unknown retriever kind {kind!r}")


class E5FaissEngine:
    """Dense retrieval engine. Heavy: loads a ~65 GB flat index into RAM (or fp16 onto GPU)."""

    def __init__(self, index_path: str, corpus_path: str, model_name: str = "intfloat/e5-base-v2",
                 use_gpu_index: bool = False, query_max_length: int = 256, batch_size: int = 128):
        import datasets
        import faiss
        import torch
        from transformers import AutoModel, AutoTokenizer

        import os

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.info = {"kind": "e5-faiss-flat", "paper_comparable": True, "encoder": model_name,
                     "query_prefix": "query: ", "pooling": "mean+l2norm", "gpu_index_fp16": use_gpu_index}
        for key, path in (("index", index_path), ("corpus", corpus_path)):
            st = os.stat(path)
            self.info[key] = {"path": path, "bytes": st.st_size, "mtime": int(st.st_mtime)}
        self.index = faiss.read_index(index_path)
        self.info["index"]["ntotal"] = int(self.index.ntotal)
        if use_gpu_index:
            co = faiss.GpuMultipleClonerOptions()
            co.useFloat16 = True
            co.shard = True
            self.index = faiss.index_cpu_to_all_gpus(self.index, co=co)
        # Memory-mapped Arrow dataset; rows are {"id", "contents"}.
        self.corpus = datasets.load_dataset("json", data_files=corpus_path, split="train", num_proc=8)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).eval().to(self.device)
        if self.device == "cuda":
            self.model = self.model.half()
        self.query_max_length = query_max_length
        self.batch_size = batch_size
        self.info["corpus"]["rows"] = len(self.corpus)

    def describe(self) -> dict:
        return dict(self.info)

    def encode(self, queries: list[str]):
        import torch

        embs = []
        for i in range(0, len(queries), self.batch_size):
            chunk = [f"query: {q}" for q in queries[i:i + self.batch_size]]
            inputs = self.tokenizer(chunk, max_length=self.query_max_length, padding=True, truncation=True,
                                    return_tensors="pt").to(self.device)
            with torch.no_grad():
                hidden = self.model(**inputs).last_hidden_state
            mask = inputs["attention_mask"][..., None].bool()
            pooled = hidden.masked_fill(~mask, 0.0).sum(1) / inputs["attention_mask"].sum(1)[..., None]
            embs.append(torch.nn.functional.normalize(pooled.float(), dim=-1).cpu().numpy())
        import numpy as np

        return np.concatenate(embs, axis=0).astype("float32")

    def search(self, queries: list[str], topk: int) -> list[list[dict]]:
        if not queries:
            return []
        _, idxs = self.index.search(self.encode(queries), topk)
        flat = [int(i) for row in idxs for i in row]
        docs = self.corpus[flat]  # one batched Arrow read
        rows = [{"id": str(docs["id"][j]), "contents": docs["contents"][j]} for j in range(len(flat))]
        return [rows[k * topk:(k + 1) * topk] for k in range(len(queries))]
