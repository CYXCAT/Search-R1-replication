"""Multi-turn Search-R1 rollout with a token-level loss mask.

Every trajectory is stored as
    prompt_ids    : chat-templated prompt tokens (never trained)
    response_ids  : model turns and environment observations, interleaved
    loss_mask     : 1 for tokens the policy sampled, 0 for <information> blocks and
                    invalid-action feedback inserted by the environment

so retrieved passages stay in the context (the policy conditions on them) but are excluded
from the policy loss, the KL term and the PPO value loss (Search-R1 "retrieved token masking").

The loop mirrors LLMGenerationManager.run_llm_loop in the official repo: up to `max_turns`
rounds in which a <search> triggers retrieval, followed by one final round in which a search
is no longer answered.

Invariant: len(prompt_ids) + len(response_ids) <= max_context_length for every trajectory.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Protocol

from .prompts import INVALID_ACTION_FEEDBACK, information_block
from .retriever import Retriever

ACTION_RE = re.compile(r"<(search|answer)>(.*?)</\1>", re.DOTALL)
STOP_STRINGS = ["</search>", "</answer>"]


class Generator(Protocol):
    def __call__(self, prompts: list[list[int]], max_tokens: list[int]) -> list[list[int]]:
        """Return newly generated token ids for each prompt (stopping at STOP_STRINGS / EOS)."""


@dataclass
class Trajectory:
    prompt_ids: list[int]
    response_ids: list[int] = field(default_factory=list)
    loss_mask: list[int] = field(default_factory=list)
    model_turns: list[str] = field(default_factory=list)   # decoded text of each model turn
    events: list[dict] = field(default_factory=list)        # search queries + docs, invalid actions
    n_search: int = 0
    n_invalid: int = 0
    done: bool = False
    termination: str = ""

    def append_observation(self, ids: list[int], max_context_length: int) -> bool:
        """Append environment tokens if they fit in the remaining context; otherwise end the trajectory
        with 'context_limit' instead of continuing from a cut-off observation. Returns True if appended."""
        if len(ids) > max_context_length - self.total_len:
            self.done, self.termination = True, "context_limit"
            return False
        self.append(ids, trainable=False)
        return True

    def append(self, ids: list[int], trainable: bool) -> None:
        self.response_ids.extend(ids)
        self.loss_mask.extend([1 if trainable else 0] * len(ids))

    @property
    def total_len(self) -> int:
        return len(self.prompt_ids) + len(self.response_ids)

    @property
    def model_text(self) -> str:
        return "".join(self.model_turns)


def parse_action(text: str) -> tuple[str | None, str]:
    m = ACTION_RE.search(text)
    if m is None:
        return None, ""
    return m.group(1), m.group(2).strip()


def run_rollouts(
    prompt_ids: list[list[int]],
    generate: Generator,
    retriever: Retriever,
    encode: Callable[[str], list[int]],
    decode: Callable[[list[int]], str],
    *,
    max_turns: int = 4,
    max_response_length: int = 500,
    max_obs_length: int = 500,
    max_context_length: int = 4096,
    topk: int = 3,
) -> list[Trajectory]:
    trajs = [Trajectory(prompt_ids=list(p)) for p in prompt_ids]

    for turn in range(max_turns + 1):
        final_round = turn == max_turns
        active = []
        for t in trajs:
            if t.done:
                continue
            if max_context_length - t.total_len <= 0:
                t.done, t.termination = True, "context_limit"
                continue
            active.append(t)
        if not active:
            break

        outs = generate(
            [t.prompt_ids + t.response_ids for t in active],
            [min(max_response_length, max_context_length - t.total_len) for t in active],
        )

        pending: list[tuple[Trajectory, str]] = []
        for t, ids in zip(active, outs):
            text = decode(ids)
            t.append(ids, trainable=True)
            t.model_turns.append(text)
            action, content = parse_action(text)
            if action == "answer":
                t.done, t.termination = True, "answer"
            elif final_round:
                t.done, t.termination = True, "max_turns"
            elif action == "search":
                pending.append((t, content))
            else:
                t.n_invalid += 1
                t.events.append({"turn": turn, "type": "invalid"})
                t.append_observation(encode(INVALID_ACTION_FEEDBACK), max_context_length)

        if pending:
            results = retriever.search([q for _, q in pending], topk)
            assert len(results) == len(pending)
            for (t, query), docs in zip(pending, results):
                t.n_search += 1
                t.events.append({"turn": turn, "type": "search", "query": query, "docs": docs})
                # max_obs_length truncation follows the official code (it may cut </information>);
                # an observation that does not fit in the remaining context ends the trajectory.
                t.append_observation(encode(information_block(docs))[:max_obs_length], max_context_length)

    for t in trajs:
        if not t.done:
            t.done, t.termination = True, "context_limit"
    return trajs
