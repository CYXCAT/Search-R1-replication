"""Rollout control flow + loss mask with a character-level tokenizer and a scripted policy."""
from search_r1_lora.prompts import INVALID_ACTION_FEEDBACK
from search_r1_lora.retriever import MockRetriever
from search_r1_lora.rollout import run_rollouts

enc = lambda s: [ord(c) for c in s]  # noqa: E731
dec = lambda ids: "".join(chr(i) for i in ids)  # noqa: E731


def scripted(turns_per_sample):
    its = [iter(t) for t in turns_per_sample]
    calls = []

    def gen(prompts, max_tokens):
        calls.append(len(prompts))
        # active samples are passed in order; map by prompt prefix
        return [enc(next(its[p[0] - 1000])) for p in prompts]

    return gen, calls


def test_search_then_answer_mask():
    gen, _ = scripted([["<search> capital of France </search>", "<answer> Paris </answer>"]])
    (t,) = run_rollouts([[1000, 1, 2]], gen, MockRetriever(), enc, dec, topk=1)
    assert t.termination == "answer" and t.n_search == 1
    trained = dec([i for i, m in zip(t.response_ids, t.loss_mask) if m])
    masked = dec([i for i, m in zip(t.response_ids, t.loss_mask) if not m])
    assert trained == "<search> capital of France </search><answer> Paris </answer>"
    assert masked.strip().startswith("<information>") and "Paris is the capital" in masked
    assert t.prompt_ids == [1000, 1, 2]


def test_invalid_action_feedback_is_masked_and_budget():
    gen, calls = scripted([["blah", "<search> a </search>", "<search> b </search>"],
                           ["<answer> x </answer>"]])
    t1, t2 = run_rollouts([[1000], [1001]], gen, MockRetriever(), enc, dec, max_turns=2, topk=1)
    assert t2.termination == "answer"
    assert t1.n_invalid == 1 and t1.n_search == 1 and t1.termination == "max_turns"
    assert calls == [2, 1, 1]  # finished samples drop out of later rounds
    masked = dec([i for i, m in zip(t1.response_ids, t1.loss_mask) if not m])
    assert INVALID_ACTION_FEEDBACK in masked


def test_obs_truncation_and_context_limit():
    gen, _ = scripted([["<search> a </search>"] * 10])
    (t,) = run_rollouts([[1000]], gen, MockRetriever(), enc, dec, max_turns=5, max_obs_length=7,
                        max_context_length=60, topk=3)
    assert t.termination == "context_limit"
    obs_runs, run = [], 0
    for m in t.loss_mask:
        if m == 0:
            run += 1
        elif run:
            obs_runs.append(run)
            run = 0
    assert all(r <= 7 for r in obs_runs + [run])
