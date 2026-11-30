"""Prompt templates.

SEARCH_TEMPLATE is the verbatim 'base' template from the official Search-R1 data scripts
(scripts/data_process/qa_search_train_merge.py). For Instruct models the official
pipeline wraps it as a single user turn with the tokenizer's chat template, which we do too.
"""
from __future__ import annotations

SEARCH_TEMPLATE = (
    "Answer the given question. "
    "You must conduct reasoning inside <think> and </think> first every time you get new information. "
    "After reasoning, if you find you lack some knowledge, you can call a search engine by <search> query </search> "
    "and it will return the top searched results between <information> and </information>. "
    "You can search as many times as your want. "
    "If you find no further external knowledge needed, you can directly provide the answer inside <answer> and </answer>, "
    "without detailed illustrations. For example, <answer> Beijing </answer>. Question: {question}\n"
)

# Direct-inference baseline: same answer format, no search tool offered.
DIRECT_TEMPLATE = (
    "Answer the given question. "
    "Provide the answer inside <answer> and </answer>, without detailed illustrations. "
    "For example, <answer> Beijing </answer>. Question: {question}\n"
)

INVALID_ACTION_FEEDBACK = (
    "\nMy previous action is invalid. "
    "If I want to search, I should put the query between <search> and </search>. "
    "If I want to give the final answer, I should put the answer between <answer> and </answer>. Let me try again.\n"
)


def normalize_question(question: str) -> str:
    """Official preprocessing: strip and make sure the question ends with '?'."""
    question = question.strip()
    if question and question[-1] != "?":
        question += "?"
    return question


def build_prompt(tokenizer, question: str, mode: str = "search") -> str:
    template = SEARCH_TEMPLATE if mode == "search" else DIRECT_TEMPLATE
    content = template.format(question=normalize_question(question))
    messages = [{"role": "user", "content": content}]
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    return content


def format_information(docs: list[dict]) -> str:
    """Official passages2string: 'Doc i(Title: t) text' per passage."""
    out = ""
    for i, doc in enumerate(docs):
        content = doc["contents"]
        title = content.split("\n")[0]
        text = "\n".join(content.split("\n")[1:])
        out += f"Doc {i + 1}(Title: {title}) {text}\n"
    return out


def information_block(docs: list[dict]) -> str:
    return f"\n\n<information>{format_information(docs).strip()}</information>\n\n"
