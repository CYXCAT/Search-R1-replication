"""Outcome reward and exact-match metric.

Normalization and EM are copied from the official Search-R1 implementation
(verl/utils/reward_score/qa_em.py), which in turn follows the SQuAD/DPR convention:
lower-case -> strip punctuation -> drop articles (a/an/the) -> collapse whitespace.

Answer extraction difference (documented deviation-free): the official code scores the
*prompt + response* string and therefore skips the first <answer> match, which is the
"<answer> Beijing </answer>" example inside the prompt. We score the *response only*, so
we take the last <answer>...</answer> match, which selects the same span.
"""
from __future__ import annotations

import re
import string
from typing import Iterable

ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)


def normalize_answer(s: str) -> str:
    def remove_articles(text: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text: str) -> str:
        return " ".join(text.split())

    def remove_punc(text: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(s.lower())))


def em_check(prediction: str, golden_answers: str | Iterable[str]) -> int:
    if isinstance(golden_answers, str):
        golden_answers = [golden_answers]
    pred = normalize_answer(prediction)
    return int(any(normalize_answer(g) == pred for g in golden_answers))


def subem_check(prediction: str, golden_answers: str | Iterable[str]) -> int:
    if isinstance(golden_answers, str):
        golden_answers = [golden_answers]
    pred = normalize_answer(prediction)
    return int(any(normalize_answer(g) in pred for g in golden_answers))


def extract_answer(response: str) -> str | None:
    """Last <answer>...</answer> span in the model's response, or None."""
    matches = ANSWER_RE.findall(response)
    return matches[-1].strip() if matches else None


def outcome_reward(response: str, golden_answers: list[str]) -> float:
    """Paper reward: 1 if the extracted final answer exact-matches a reference, else 0.

    No format reward (matches the paper's main configuration).
    """
    answer = extract_answer(response)
    if answer is None:
        return 0.0
    return float(em_check(answer, golden_answers))
