"""OpenRouter chat completion, constrained to answer only from context."""

from __future__ import annotations

import json
from typing import Any

from openai import OpenAI

from src.config import OPENROUTER_API_KEY, OPENROUTER_BASE_URL, OPENROUTER_MODEL
from src.vector_store import Hit

SYSTEM_PROMPT = """You answer questions strictly from the numbered context snippets provided.
The snippets are extracts from Indian Supreme Court judgments.

Rules:
- Use ONLY the snippets. Never use outside legal knowledge or assumptions.
- Snippets may come from different cases. If the question names a specific case,
  use only snippets from that case.
- If the snippets do not contain the answer, set "found" to false and leave
  "answer" empty. Do not guess.
- List in "used" the numbers of ONLY the snippets that directly support your answer.
- Keep the answer factual and concise.

Respond with a single JSON object and nothing else:
{"answer": "<string>", "used": [<int>, ...], "found": <true|false>}"""

# Sized for a reasoning model: the trace is returned separately in
# `message.reasoning` but is still billed against this cap, so a value tuned for
# a non-reasoning model truncates the JSON mid-string.
MAX_TOKENS = 3000


class TruncatedResponseError(RuntimeError):
    """The model hit the token cap. Retrying hits the same cap, so we don't."""


def _client() -> OpenAI:
    return OpenAI(api_key=OPENROUTER_API_KEY, base_url=OPENROUTER_BASE_URL)


def _build_context(hits: list[Hit]) -> str:
    blocks = [
        f"[{i}] (case: {h.case} | document: {h.doc} | page: {h.page})\n{h.text}"
        for i, h in enumerate(hits, start=1)
    ]
    return "\n\n".join(blocks)


def _parse(raw: str, finish_reason: str | None = None) -> dict[str, Any]:
    """Free models often wrap JSON in prose or code fences. Recover from both."""
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.lstrip().startswith("json"):
            text = text.lstrip()[4:]
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(
            f"No JSON object in model output "
            f"(finish_reason={finish_reason}): {raw[:200]}"
        )
    return json.loads(text[start : end + 1])


def generate(question: str, hits: list[Hit], retries: int = 1) -> dict[str, Any]:
    """Return {"answer": str, "used": list[int], "found": bool}."""
    user_prompt = (
        f"Context snippets:\n\n{_build_context(hits)}\n\n"
        f"Question: {question}\n\nJSON:"
    )

    last_error: Exception | None = None
    for _ in range(retries + 1):
        try:
            response = _client().chat.completions.create(
                model=OPENROUTER_MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.0,
                max_tokens=MAX_TOKENS,
            )
            choice = response.choices[0]
            if choice.finish_reason == "length":
                # Retrying would hit the identical cap and burn another call.
                raise TruncatedResponseError(
                    f"Model output was cut off at max_tokens={MAX_TOKENS} "
                    f"(finish_reason=length). Raise MAX_TOKENS in src/llm.py."
                )
            parsed = _parse(choice.message.content or "", choice.finish_reason)
            return {
                "answer": str(parsed.get("answer", "")).strip(),
                "used": [int(n) for n in parsed.get("used", []) if isinstance(n, int)],
                "found": bool(parsed.get("found", False)),
            }
        except TruncatedResponseError:
            raise  # not retryable — fail fast rather than spend a second call
        except Exception as exc:
            last_error = exc

    raise RuntimeError(f"OpenRouter call failed: {last_error}") from last_error
