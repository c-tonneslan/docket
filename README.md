# Docket

Civic-intelligence platform. Ask plain-English questions about real local legislation and get answers that are **grounded in the source records** — with citations — or an honest "I can't ground that" when the data doesn't support an answer.

Currently covers **Philadelphia City Council** legislation (via the Legistar public API), with a roadmap toward additional jurisdictions and, eventually, national coverage.

## What it does

1. **Ingest** — pulls Philadelphia City Council matters from Legistar, extracts the full bill text from each Matter's PDF attachment (falling back to the title when a PDF is missing or unreadable), normalizes the messy real-world data (null fields, HTML in titles, transmittal boilerplate, duplicate/amended records), chunks it, and stores it in Postgres with vector embeddings.
2. **Hybrid retrieval** — combines dense (pgvector) and keyword (Postgres full-text) search, fused with Reciprocal Rank Fusion, to find the most relevant records.
3. **Cite-or-refuse answers** — a local LLM (via Ollama, $0) answers *only* from the retrieved records and must cite each claim to a real bill, or explicitly refuse. Every citation is independently verified against what was actually retrieved, so the model can't invent a source — and it reports a bill's status only from the record, so it never presents a pending bill as enacted law.

## Status

Working Philadelphia slice: full-text ingestion → hybrid retrieval → cited answers → web UI, on a $0 local stack (Postgres + pgvector + Ollama). **809 tests** (786 on the civic modules, 23 on the original tasks/auth/health API). See [`docs/CIVIC_CONTEXT.md`](docs/CIVIC_CONTEXT.md) for the full architecture, test inventory, and roadmap.

## Quickstart (local)

Requires Docker and [Ollama](https://ollama.com) with `llama3.1:8b` pulled.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
docker compose up -d
ollama pull llama3.1:8b
.venv/bin/python -c "from app.civic import db, ingest; db.init(); print(ingest.run_ingest()); db.close_pool()"
.venv/bin/uvicorn app.main:app
```

Then ask a question:

```bash
curl -s -X POST localhost:8000/civic/ask -H 'content-type: application/json' \
  -d '{"question":"What recent legislation concerns zoning?"}'
```

### Web UI

With the API running on `:8000`, start the Next.js frontend in a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000) and ask a question from the
browser. The UI (in [`frontend/`](frontend/)) is a single clean page that POSTs
to `/civic/ask` and renders the grounded answer with its bill citations, or the
refusal when the records don't support one. It reads the API base URL from
`NEXT_PUBLIC_API_URL` (see `frontend/.env.local.example`, default
`http://localhost:8000`); the backend allows the `:3000` dev origin via CORS.

`POST /civic/ask` never crashes for the normal failure modes: an unreachable
civic database, an unreachable Ollama, a missing Anthropic key, or an
ungroundable question all return `refused: true` with a clear message rather than
an HTTP 500. Whitespace-only questions are rejected at validation.

## Retrieval quality (measured 2026-12-19)

The numbers below come from running docket's own retrieval functions over a gold set. The script is
[`evals/retrieval_eval.py`](evals/retrieval_eval.py). The questions are in
[`evals/gold.jsonl`](evals/gold.jsonl) and [`evals/out_of_scope.jsonl`](evals/out_of_scope.jsonl).
Per-question ranks and answers are saved to [`evals/results.json`](evals/results.json).

**Corpus.** 14,338 Philadelphia Matters (introduced 2012-03-08 to 2026-06-11) plus 400 Chicago
Matters, split into 83,502 chunks. All of it was ingested earlier by `ingest.run_ingest` with full
PDF text. Nothing was re-ingested for this run because `webapi.legistar.com` returned 403 to the
machine that ran the eval. Retrieval is unscoped (`jurisdiction=None`), the same default `/civic/ask`
uses.

**Gold set.** 32 questions, each labelled with the Legistar file number(s) whose record answers it.
18 are paraphrased and avoid the title's wording (e.g. "mini-casinos" for a "Category 4 licensed
facility"). 14 reuse a distinctive exact term such as a street address, a person's name or "OnePhilly".
No question copies a title. When several records answer the same question, for example re-introduced
resolutions with identical titles or the Mayor's transmittal letter for the same bill, all of them
are listed as gold and any one counts as a hit.

**Method.** Each arm pulls `CANDIDATE_K` = 20 chunks, as production does. Hybrid applies
`reciprocal_rank_fusion` with docket's weights (k = 60, lexical 1.0, dense 0.5). Chunk rankings are
collapsed to distinct records, keeping each record's first occurrence. hit@k asks whether a gold
record is among the top k records. MRR uses the rank of the first gold record, scored 0 if no gold
record was retrieved.

| Retriever (docket function) | hit@1 | hit@3 | hit@5 | hit@10 | MRR |
|---|---|---|---|---|---|
| Full-text only (`_lexical_candidates`) | 0.00 | 0.00 | 0.00 | 0.00 | 0.000 |
| Vector only (`_dense_candidates`, bge-small-en-v1.5) | 0.31 | 0.38 | 0.38 | 0.41 | 0.342 |
| Hybrid RRF (as in `retrieve()`) | 0.31 | 0.38 | 0.38 | 0.41 | 0.342 |

A gold record was among the 6 chunks `retrieve()` passes to the LLM for 12 of 32 questions (0.38).

**Refusal** (`answer_question`, local `llama3.1:8b` through Ollama, temperature 0):

- Out-of-scope questions correctly refused: **5/5**. Three were general knowledge and two asked
  about other cities' councils (NYC congestion pricing, Pittsburgh short-term rentals).
- In-scope gold questions that were refused anyway: **14/32**.
- In-scope answers that cited a gold record: **11/32**.

**What the numbers show**

1. **The full-text arm returns nothing for natural-language questions.** `plainto_tsquery` ANDs every
   remaining term, so a question like "bike lane on North 22nd Street between Spring Garden and
   Green" turns into `bike & lane & north & 22nd & … & green`. No single chunk contains every
   term. For all 32 questions the lexical arm returned zero candidates. Hybrid RRF therefore equals
   vector-only, and the lexical weighting in `retrieve()` currently does nothing for questions
   phrased this way.
2. **The vector arm loses most of its recall to the IVFFlat index.** The index has `lists = 100` and
   pgvector's default `ivfflat.probes = 1`, so each query searches about 1% of the index. Rerunning
   the same functions with `SET ivfflat.probes = 100` (exact search; `--probes 100`, output in
   [`evals/results_probes100.json`](evals/results_probes100.json)) gives hit@1 0.56, hit@3 0.78,
   hit@5 0.84, hit@10 0.88 and MRR 0.688. That is a diagnostic run, not current production
   behaviour.
3. **Refusals.** The model refused every off-topic question. It also refused 14 of the 32 answerable
   ones. In 13 of those 14, no gold record was among the retrieved candidates, so the refusal was
   the correct response to a retrieval miss. In the other one (q30) the gold record was ranked first
   and the model still refused.

**Caveats.** The gold set is small (32 questions, 5 out-of-scope) and was written by the project
author, who knew the corpus. One question moves hit@k by about 3 points. Questions were written
from the records, which tends to favour retrieval. Gold labels cover every answering record found by
title search, but a missed duplicate would count as a false miss. Refusal and citation results come
from a single run of one 8B local model. Retrieval results are deterministic for a fixed database.

Reproduce, with the civic DB loaded:

```bash
.venv/bin/python -m evals.retrieval_eval              # retrieval metrics
.venv/bin/python -m evals.retrieval_eval --refusal    # + refusal checks (needs Ollama)
.venv/bin/python -m evals.retrieval_eval --probes 100 --out /tmp/exact.json   # exact-vector diagnostic
```

## Tests

```bash
.venv/bin/python -m pytest -q
```

## Roadmap

- Multi-jurisdiction data model (path to other cities → national)
- Per-tenant auth and data isolation
- Insight digests and alerts (trends, new legislation on tracked topics)
- Background-job ingestion (scheduled refresh)

Built as a full-stack learning and portfolio project.

## License

MIT
