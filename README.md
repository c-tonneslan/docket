# Docket

Civic-intelligence platform. Ask plain-English questions about real local legislation and get answers that are **grounded in the source records** — with citations — or an honest "I can't ground that" when the data doesn't support an answer.

Currently covers **Philadelphia City Council** legislation (via the Legistar public API), with a roadmap toward additional jurisdictions and, eventually, national coverage.

## What it does

1. **Ingest** — pulls Philadelphia City Council matters from Legistar, extracts the full bill text from each Matter's PDF attachment (falling back to the title when a PDF is missing or unreadable), normalizes the messy real-world data (null fields, HTML in titles, transmittal boilerplate, duplicate/amended records), chunks it, and stores it in Postgres with vector embeddings.
2. **Hybrid retrieval** — combines dense (pgvector) and keyword (Postgres full-text) search, fused with Reciprocal Rank Fusion, to find the most relevant records.
3. **Cite-or-refuse answers** — a local LLM (via Ollama, $0) answers *only* from the retrieved records and must cite each claim to a real bill, or explicitly refuse. Every citation is independently verified against what was actually retrieved, so the model can't invent a source — and it reports a bill's status only from the record, so it never presents a pending bill as enacted law.

## Status

Working Philadelphia slice: full-text ingestion → hybrid retrieval → cited answers → web UI, on a $0 local stack (Postgres + pgvector + Ollama). **850 tests** (827 on the civic modules, 23 on the original tasks/auth/health API). See [`docs/CIVIC_CONTEXT.md`](docs/CIVIC_CONTEXT.md) for the full architecture, test inventory, and roadmap.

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
Per-question ranks, per-arm latency and answers are saved to [`evals/results.json`](evals/results.json).
The pre-fix run is kept in [`evals/results_before_fix.json`](evals/results_before_fix.json), and the
pre-fix exact-vector diagnostic (`--probes 100`) in [`evals/results_probes100.json`](evals/results_probes100.json).

**Corpus.** 14,338 Philadelphia Matters (introduced 2012-03-08 to 2026-06-11) plus 400 Chicago
Matters, split into 83,502 chunks. All of it was ingested earlier by `ingest.run_ingest` with full
PDF text. Nothing was re-ingested for these runs because `webapi.legistar.com` returned 403 to the
machine that ran the eval. Retrieval is unscoped (`jurisdiction=None`), the same default `/civic/ask`
uses. Postgres 16 with pgvector 0.8.3, in Docker with default settings (`shared_buffers` 128MB), on
an Apple-silicon Mac.

**Gold set.** 32 questions, each labelled with the Legistar file number(s) whose record answers it.
18 are paraphrased and avoid the title's wording (e.g. "mini-casinos" for a "Category 4 licensed
facility"). 14 reuse a distinctive exact term such as a street address, a person's name or "OnePhilly".
No question copies a title. When several records answer the same question, for example re-introduced
resolutions with identical titles or the Mayor's transmittal letter for the same bill, all of them
are listed as gold and any one counts as a hit.

**Method.** Each arm pulls `CANDIDATE_K` = 20 chunks, as production does. Hybrid applies
`reciprocal_rank_fusion` with docket's weights and k = 60. Chunk rankings are collapsed to distinct
records, keeping each record's first occurrence. hit@k asks whether a gold record is among the top k
records. MRR uses the rank of the first gold record, scored 0 if no gold record was retrieved.
Latency is the wall-clock time of each arm's SQL from Python (query embedding excluded), with warm
caches.

### Before and after the retrieval fixes

| Retriever (docket function) | | hit@1 | hit@3 | hit@5 | hit@10 | MRR |
|---|---|---|---|---|---|---|
| Full-text only (`_lexical_candidates`) | before | 0.00 | 0.00 | 0.00 | 0.00 | 0.000 |
| | **after** | 0.09 | 0.19 | 0.22 | 0.31 | 0.163 |
| Vector only (`_dense_candidates`, bge-small-en-v1.5) | before | 0.31 | 0.38 | 0.38 | 0.41 | 0.342 |
| | **after** | 0.56 | 0.78 | 0.84 | 0.88 | 0.689 |
| Hybrid RRF (as in `retrieve()`) | before | 0.31 | 0.38 | 0.38 | 0.41 | 0.342 |
| | **after** | 0.41 | 0.72 | 0.78 | 0.84 | 0.559 |

A gold record is now among the 6 chunks `retrieve()` passes to the LLM for 25 of 32 questions
(0.78), up from 12 of 32 (0.38). By question type, hybrid hit@5 is 1.00 on the 14 exact-term
questions (vector only: 0.93) and 0.61 on the 18 paraphrased ones (vector only: 0.78).

| Arm SQL latency, 32 gold questions | before: median / p95 | after: median / p95 |
|---|---|---|
| Vector (`ivfflat.probes` 1 → 40) | 5.5 / 10.8 ms | 32.7 / 45.2 ms |
| Full-text (AND, returned nothing → OR) | 0.6 / 1.2 ms | 26.4 / 56.6 ms |

Retrieval now adds about 60 ms at the median (about 100 ms at p95) to a request whose LLM step takes seconds.

### What changed

1. **Full-text arm: OR instead of AND.** `plainto_tsquery` ANDed every remaining term, so "bike lane
   on North 22nd Street between Spring Garden and Green" needed one chunk containing every word. The
   arm returned zero candidates for all 32 questions and hybrid collapsed to vector-only. Now
   `_lexical_tsquery` ORs the terms. It drops docket's civic stop-words ("bill", "ordinance",
   "council", ...) and leaves English stop-words to Postgres's `english` config, the same config
   that built the `tsv` column. Matches are ranked by `ts_rank_cd`. A plain OR made the arm slow,
   because common words such as "street" or "provide" match most of the table and every match must
   be ranked (median 324 ms, p95 1.4 s on held-out queries). So the SQL also drops stemmed terms
   that Postgres's own `ANALYZE` statistics say occur in more than 5% of chunks
   (`settings.lexical_max_df`), always keeping the rarest term. `ts_rank_cd` has no IDF, so those
   terms added noise to the ranking as well as cost.
2. **Vector arm: `ivfflat.probes` 1 → 40.** The IVFFlat index has `lists = 100` and pgvector's
   default is 1 probe, so each query searched about 1% of the index. `_dense_candidates` now sets
   `ivfflat.probes` for its own transaction (`set_config(..., true)`, so it never leaks to other
   users of a pooled connection) from `settings.ivfflat_probes` (env `IVFFLAT_PROBES`, default 40).
3. **Fusion: unweighted RRF.** `retrieve()` weighted lexical 1.0 and dense 0.5. With k = 60, that
   meant every lexical candidate (worst score 1/80) outranked every dense-only candidate (best score
   0.5/61). The weighting had never met real questions, because the lexical arm never returned
   anything for them. With both arms fixed and the old weights, hybrid scored hit@5 0.34 and MRR
   0.349, below the old baseline
   ([`evals/results_fixed_old_weights.json`](evals/results_fixed_old_weights.json)). Docket now uses
   the standard unweighted RRF from Cormack et al. This change was made after seeing that gold-set
   result, so it is not fully independent of the gold set. It is the textbook default, chosen for the
   structural reason above, and no other weights were tried.

### How the knobs were chosen (not on the gold set)

Tuning on 32 questions would overfit, so [`evals/tuning_sweep.py`](evals/tuning_sweep.py) never uses
them as queries. It takes a fixed pseudo-random sample of 300 Matter titles, with every gold record
excluded, and uses each title as a query. Output is in [`evals/tuning_sweep.json`](evals/tuning_sweep.json).

| `ivfflat.probes` | 1 | 5 | 10 | 20 | 30 | **40** | 50 | 100 |
|---|---|---|---|---|---|---|---|---|
| recall@20 vs exact search | 0.33 | 0.66 | 0.81 | 0.93 | 0.97 | **0.98** | 1.00 | 1.00 |
| median latency (ms) | 4.5 | 10.4 | 15.6 | 21.7 | 25.3 | **30.4** | 57.3 | 56.9 |

The rule, set before the gold set was rerun, was "the smallest probes with mean recall@20 ≥ 0.98".
That gives 40. At 50 and above, the Postgres planner stops using the index and does an exact
parallel sequential scan, which is why 50 and 100 cost the same. For reference only, after the choice
was made, the gold set at probes 10 / 20 / 50 gives vector-only hit@5 0.84 / 0.84 / 0.84 and MRR
0.650 / 0.674 / 0.688.

| Full-text cut-off (`lexical_max_df`) | none | 0.2 | 0.1 | **0.05** | 0.02 |
|---|---|---|---|---|---|
| median / p95 latency (ms) | 324 / 1426 | 325 / 1298 | 169 / 778 | **63 / 303** | 10 / 62 |
| known-item hit@5 (title finds its own record) | 0.57 | 0.58 | 0.61 | **0.62** | 0.57 |

0.05 had the best known-item hit rate and was 5× faster than no cut-off. The old AND query found
the title's record for 0.52 of the titles and returned nothing for 129 of 300. Known-item search with
titles is easy and favours full-text, so it is a coarse check that the cut-off is not discarding useful
terms. It does not rank the two arms against each other.

**The IVFFlat index looks badly trained.** Building a fresh `lists = 100` index on the same data (in
a rolled-back transaction, [`evals/tuning_sweep_ivfflat_rebuild.json`](evals/tuning_sweep_ivfflat_rebuild.json))
gives recall@20 0.56 at 1 probe, 0.94 at 10 and 0.99 at 40, at 3 / 6 / 16 ms. The existing index
was probably built by `db.init()` on an empty or small table, before ingest. IVFFlat centroids are
fixed at build time. An HNSW index (pgvector ≥ 0.5; [`evals/tuning_sweep_hnsw.json`](evals/tuning_sweep_hnsw.json))
reaches recall@20 0.94 at the default `ef_search` 40 and 0.99 at 160, in about 2 ms, after an
18-second build. Neither change is part of this fix, because both need a migration on the deployed
database. After a `REINDEX` the probes value should be re-tuned with `evals/tuning_sweep.py`.

### Refusal

`answer_question`, local `llama3.1:8b` through Ollama, temperature 0, single run:

| | before | after |
|---|---|---|
| Out-of-scope questions correctly refused | 5/5 | 5/5 |
| In-scope gold questions refused anyway | 14/32 | 1/32 |
| In-scope answers citing a gold record | 11/32 | 25/32 |

The drop in refusals follows retrieval: a gold record now reaches the model for 25 questions, and
the model cites one for all 25. Fewer refusals also means more chances to be wrong. For 6 of the
7 other questions the gold record was not in the context, and the model answered anyway, citing a
different real record. Those 6 answers were not graded for correctness. The one refusal (q31) had
no gold record in the context, so refusing was the right call.

### What the numbers show, and caveats

- **Vector search is the strong arm and full-text is weak on these questions.** Even fixed, full-text
  alone finds a gold record in the top 5 for only 7 of 32 questions. Hybrid beats vector-only on the
  exact-term questions (hit@5 1.00 vs 0.93) but loses on the paraphrased ones (0.61 vs 0.78), and
  overall it trails vector-only (hit@5 0.78 vs 0.84, MRR 0.559 vs 0.689). Postgres full-text ranking has no IDF and no length
  normalisation is applied. Better lexical ranking (for example BM25 through an extension) or fusion
  weights tuned on a larger held-out set might close the gap. Neither was tuned here, because
  32 questions are too few to do that honestly.
- The gold set is small (32 questions, 5 out-of-scope) and was written by the project author, who
  knew the corpus. One question moves hit@k by about 3 points. Questions were written from the
  records, which tends to favour retrieval. A missed duplicate record would count as a false miss.
- The probes and cut-off sweeps use titles as stand-in queries. Real questions are worded differently
  from titles, and ANN recall on them may be a little lower than on titles.
- The eval ran on pgvector 0.8.3, where the `ivfflat.probes` default is 1. pgvector 1.0.0 (the
  current `pgvector/pgvector:pg16` image, which CI uses) reports a default of -1. Docket now sets
  probes explicitly on every vector query, so it no longer depends on that default, but the
  before-fix numbers are specific to 0.8.3.
- Latency is from one machine with warm caches and nothing else running. The HF Space deployment
  will be slower in absolute terms.
- Refusal and citation numbers come from a single run of one 8B local model. Retrieval results are
  deterministic for a fixed database.

Reproduce, with the civic DB loaded:

```bash
.venv/bin/python -m evals.retrieval_eval              # retrieval metrics + latency
.venv/bin/python -m evals.retrieval_eval --refusal    # + refusal checks (needs Ollama)
.venv/bin/python -m evals.retrieval_eval --probes 100 --out /tmp/exact.json   # override probes
.venv/bin/python -m evals.tuning_sweep --out /tmp/sweep.json                  # held-out knob sweep
.venv/bin/python -m evals.tuning_sweep --index hnsw   # compare HNSW (rolled back afterwards)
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
