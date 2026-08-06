# RAG over Supreme Court Case Documents

Demo video: https://www.loom.com/share/6213d15c22a143398d41b0223521976a

A retrieval-augmented QA application that answers questions strictly from a
supplied set of Indian Supreme Court judgment PDFs, returning the case name,
document name, page number, and the retrieved text for every answer.

## Architecture

PDFs -> per-page text extraction (PyMuPDF) -> page-scoped chunking (1000 chars,
200 overlap) -> local embeddings (BGE-small-en-v1.5, 384-dim) -> Qdrant (cosine)
-> top-8 retrieval -> OpenRouter free model with a strict context-only prompt ->
JSON answer naming the snippets actually used -> citations rendered for those
snippets only.

Two design decisions drive citation accuracy:

1. **Chunks never span a page boundary**, so every cited page number is exact by
   construction.
2. **The case name is prepended to the embedded text only**, not to the stored
   citation text. A judgment names itself on page 1, so without this, questions
   naming a case cannot retrieve anything from its later pages — the main
   defence against contamination across 28 lexically similar judgments.
   Measured: all 8 hits for a Lalita Kumari question came from the correct
   judgment out of 13,002 chunks.

Two derived names collided (two distinct Common Cause matters), so names are
resolved across the corpus and disambiguated with the reporter page range only
where they clash.

## Libraries

| Library | Purpose |
|---|---|
| PyMuPDF | per-page PDF text extraction |
| fastembed | local ONNX embeddings, no GPU or API quota |
| qdrant-client | vector storage and cosine search |
| openai | OpenAI-compatible client pointed at OpenRouter |
| python-dotenv | configuration |

## Embedding model

`BAAI/bge-small-en-v1.5` (384 dimensions), run locally via fastembed.

Embeddings are local because they cost nothing and are deterministic across
runs, so evaluation is never interrupted by a quota. OpenRouter serves the LLM.

## Verification

Each cited snippet is checked back against its cited page, and each citation
against the document expected to answer the question. Across 10 questions
spanning 10 judgments: **zero cross-document errors, confirmed on two
independently rebuilt indexes** — including between the two Justice K.S.
Puttaswamy judgments and all three Common Cause matters, whose derived names are
near-identical. 24 of 24 citations correct. Page-level accuracy held across both
runs: p611 of a 681-page judgment cited twice, D.K. Basu p13 three times, with
retrieval reproducing to three decimals (0.875) on the rebuilt index.

One limitation. A compound question was declined on the first run and answered
on the second at identical retrieval scores — top 0.655, the supporting passage
at rank 2 in both. Retrieval was unchanged; only the model's `found` verdict
differed. The fabrication guard is therefore model-side and probabilistic at the
decision boundary: `temperature=0.0` reduces that variance without eliminating
it.

## Assumptions

- The supplied PDFs contain an extractable text layer (verified across all 28)
  and are in English; no OCR path is implemented.
- Case names are derived from filenames of the form
  `NN_Case_Name_vs_Other_Party_pNNNN-pNNNN.pdf`, whose suffix is the source
  reporter's page range; cited pages are pages of the supplied PDF, not the
  reporter's printed pagination.
- Embedding runs on CPU via fastembed; no GPU is assumed.
- Retrieval returns 8 candidates; the model cites only those it uses.
- The model's `found: false` carries the fabrication guard, and it is not
  deterministic (see Verification). The 0.30 cosine floor is a cheap backstop
  for degenerate input, not the mechanism that prevents hallucination: off-topic
  queries scored 0.52-0.60 here against 0.677 for a legitimate one — a gap of
  0.076, too narrow to threshold on.
- Compound multi-fact questions may be declined when supporting passages are
  spread across pages that do not all enter the top-k window.
- The Qdrant collection is dropped and rebuilt on each ingest, so re-running
  ingestion is safe.
- stdout and stderr are reconfigured to UTF-8 at startup so model output
  containing non-cp1252 characters renders on a default Windows console.
- Removing or killing the Qdrant container mid-write can leave vector segments
  unflushed while payloads recover, producing a collection that reports green
  with zero-valued vectors; re-run ingestion if all similarity scores return
  0.000.

## How to run

```bash
git clone <repo-url> && cd conversailabs-rag-assignment
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env      # add your OPENROUTER_API_KEY and OPENROUTER_MODEL
docker compose up -d      # starts Qdrant on localhost:6333
```

`.env.example` names the free model this was verified against, so only the API
key needs filling in.

Ingestion takes approximately 50 minutes on CPU for the full 28-document corpus
(2,870 pages, 13,002 chunks). It is a one-time step.

```bash
python -m src.ingest      # parse, embed, index
python -m src.ask         # interactive Q&A
```

Single question: `python -m src.ask "..."`
Verify citations: `python -m tools.verify_citations`
