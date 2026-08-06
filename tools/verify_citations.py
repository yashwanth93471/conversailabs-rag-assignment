"""Mechanically verify each citation's page containment and source attribution.

Page containment alone cannot catch a citation lifted from the wrong judgment,
and this corpus contains near-duplicate case names (two Common Cause matters,
two Puttaswamy matters). Each question therefore declares the document that must
answer it, and attribution is checked rather than eyeballed.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import fitz

from src.config import PDF_DIR, use_utf8_stdio
from src.rag import ask


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def page_contains(pdf: str, page: int, snippet: str, probe: int = 60) -> bool:
    """True if a normalised probe from the snippet appears on that exact page."""
    path = PDF_DIR / pdf
    if not path.exists():
        return False
    with fitz.open(path) as document:
        if not 1 <= page <= len(document):
            return False
        haystack = _norm(document[page - 1].get_text("text"))
    needle = _norm(snippet)
    # probe from the middle: chunk edges may be split mid-word
    mid = max(0, len(needle) // 2 - probe // 2)
    return needle[mid : mid + probe] in haystack


def main() -> int:
    use_utf8_stdio()
    questions = json.loads(Path("tools/questions.json").read_text())
    tally = {"PASS": 0, "WRONG-DOC": 0, "FAIL": 0, "NO-ANSWER": 0}
    print("expect_pages is reference only, not a pass/fail criterion.")

    for i, item in enumerate(questions, start=1):
        expect_doc = item["expect_doc"]
        # expect_pages and note are documentation, printed but never asserted:
        # a correct citation may legitimately land on an adjacent page.
        pages = ", ".join(str(p) for p in item["expect_pages"])
        print(f"\n{i:>2}. expect {expect_doc} pages {pages}")
        print(f"    note: {item['note']}")

        answer = ask(item["question"])  # exactly one LLM call
        if not answer.found:
            tally["NO-ANSWER"] += 1
            print(f"{i:>2}. NO-ANSWER  {item['question'][:60]}")
            continue

        for hit in answer.citations:
            if not page_contains(hit.doc, hit.page, hit.text):
                status = "FAIL"  # snippet is not on the cited page
            elif hit.doc != expect_doc:
                status = "WRONG-DOC"  # right page, wrong judgment
            else:
                status = "PASS"
            tally[status] += 1
            line = f"{i:>2}. {status:<9}  {hit.doc} p{hit.page}  score={hit.score:.3f}"
            if status == "WRONG-DOC":
                line += f"\n      expected {expect_doc}\n      actual   {hit.doc}"
            print(line)

    print(
        f"\n{tally['PASS']} PASS, {tally['WRONG-DOC']} WRONG-DOC, "
        f"{tally['FAIL']} FAIL, {tally['NO-ANSWER']} NO-ANSWER"
    )
    return 1 if tally["WRONG-DOC"] or tally["FAIL"] or tally["NO-ANSWER"] else 0


if __name__ == "__main__":
    sys.exit(main())
