"""Interactive question-answering CLI."""

from __future__ import annotations

import sys

from src import config
from src.rag import Answer, ask


def render(answer: Answer) -> None:
    print("\nAnswer:")
    print(f"  {answer.text}")

    if not answer.found:
        print()
        return

    print("\nSource:" if len(answer.citations) == 1 else "\nSources:")
    for hit in answer.citations:
        snippet = " ".join(hit.text.split())
        print(f"  Case     : {hit.case}")
        print(f"  Document : {hit.doc}")
        print(f"  Page     : {hit.page}")
        print(f"  Retrieved Text: \"{snippet}\"")
        print(f"  (score {hit.score:.3f})")
        print()


def main() -> int:
    config.use_utf8_stdio()
    try:
        config.validate()
    except RuntimeError as exc:
        print(f"ERROR: {exc}")
        return 1

    # Single-shot mode: python -m src.ask "your question"
    if len(sys.argv) > 1:
        render(ask(" ".join(sys.argv[1:])))
        return 0

    print("RAG over supplied case documents. Type a question, or 'exit' to quit.\n")
    while True:
        try:
            question = input("Question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if question.lower() in {"exit", "quit", "q"}:
            return 0
        if not question:
            continue
        try:
            render(ask(question))
        except RuntimeError as exc:
            print(f"\nERROR: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
