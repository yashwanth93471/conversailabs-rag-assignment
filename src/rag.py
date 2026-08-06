"""Question in, grounded answer plus citations out."""

from __future__ import annotations

from dataclasses import dataclass, field

from src import llm
from src.config import MIN_SCORE, NOT_FOUND_MESSAGE, TOP_K
from src.vector_store import Hit, search


@dataclass
class Answer:
    question: str
    text: str
    found: bool
    citations: list[Hit] = field(default_factory=list)


def ask(question: str) -> Answer:
    question = question.strip()
    if not question:
        return Answer(question, "Please enter a question.", found=False)

    hits = search(question, top_k=TOP_K)

    # Gate 1: nothing in the corpus is even close.
    if not hits or hits[0].score < MIN_SCORE:
        return Answer(question, NOT_FOUND_MESSAGE, found=False)

    result = llm.generate(question, hits)

    # Gate 2: the model itself says the context is insufficient.
    if not result["found"] or not result["answer"]:
        return Answer(question, NOT_FOUND_MESSAGE, found=False)

    # Cite only the snippets the model actually used.
    used = [hits[i - 1] for i in result["used"] if 1 <= i <= len(hits)]
    if not used:
        used = [hits[0]]

    return Answer(question, result["answer"], found=True, citations=used)
