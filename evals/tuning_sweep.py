"""Choose retrieval knobs from sweeps on HELD-OUT queries, never the gold set.

Picks ``settings.ivfflat_probes`` (dense arm) and ``settings.lexical_max_df``
(lexical arm). The gold set (``gold.jsonl``) is only 32 questions, so tuning
either knob on it would overfit. This script never reads gold questions as
queries. Instead it samples Matter titles from the corpus (deterministically,
excluding every gold record) and uses each title as a query.

Dense: each title is embedded with ``embed_query`` exactly as a question would
be, and for each ``probes`` value we measure:

* recall@20 -- overlap between the IVFFlat top-20 (what ``_dense_candidates``
  returns) and the exact top-20 from a sequential scan;
* latency  -- wall-clock time of ``_dense_candidates`` (SQL only, embedding
  excluded), median and p95 over the sample.

Lexical: for the old arm (``plainto_tsquery``, AND, ``ts_rank``) and the new
one (OR + ``ts_rank_cd``) at several ``max_df`` cut-offs we measure latency,
how many queries return nothing, and known-item hit@5 (is the title's own
record among the top 5 distinct records). Titles appear almost verbatim in their
records, so known-item hit@5 is an easy, coarse quality check; its job is to
catch a cut-off that throws away useful terms, not to rank retrievers.

``--index ivfflat-rebuild`` / ``--index hnsw`` build a replacement index inside a
transaction that is rolled back at the end, so the database is left unchanged;
use them to compare against re-training the IVFFlat lists or switching to HNSW
(for HNSW the swept knob is ``hnsw.ef_search`` instead of probes).

Usage:
    CIVIC_DATABASE_URL=... .venv/bin/python -m evals.tuning_sweep [--n 300]
        [--index current|ivfflat-rebuild|hnsw] [--out evals/tuning_sweep.json]
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector

from app.civic import retrieval
from app.civic.embeddings import embed_query
from app.config import settings

HERE = Path(__file__).resolve().parent
K = retrieval.CANDIDATE_K


def pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def sample_titles(conn, n: int, exclude: set[str]) -> list[tuple[str, str]]:
    """(title, citation key) pairs, a fixed pseudo-random sample."""

    rows = conn.execute(
        """
        SELECT d.title, COALESCE(d.file_no, d.source_ref) FROM civic_documents d
        WHERE d.title IS NOT NULL AND length(d.title) >= 30
          AND NOT (COALESCE(d.file_no, d.source_ref) = ANY(%s))
        ORDER BY md5('docket-probes-sweep' || d.id::text)
        LIMIT %s;
        """,
        (sorted(exclude), n),
    ).fetchall()
    return [(r[0], r[1]) for r in rows]


def doc_ranking(conn, chunk_ids: list[int]) -> list[str]:
    if not chunk_ids:
        return []
    key = dict(conn.execute(
        "SELECT c.id, COALESCE(d.file_no, d.source_ref) FROM civic_chunks c "
        "JOIN civic_documents d ON d.id = c.document_id WHERE c.id = ANY(%s)",
        (chunk_ids,)).fetchall())
    out: list[str] = []
    for cid in chunk_ids:
        if key.get(cid) is not None and key[cid] not in out:
            out.append(key[cid])
    return out


def exact_top_k(conn, qvec) -> list[int]:
    # Session-level SET + RESET rather than SET LOCAL: everything here runs inside
    # one outer transaction, where SET LOCAL would outlive this call.
    conn.execute("SET enable_indexscan = off")
    try:
        rows = conn.execute(
            "SELECT id FROM civic_chunks WHERE embedding IS NOT NULL "
            "ORDER BY embedding <=> %s::vector LIMIT %s;",
            (qvec, K),
        ).fetchall()
    finally:
        conn.execute("RESET enable_indexscan")
    return [r[0] for r in rows]


def timed(fn, *a, **kw):
    t = time.perf_counter()
    out = fn(*a, **kw)
    return out, (time.perf_counter() - t) * 1000


def hnsw_candidates(conn, qvec, ef: int) -> list[int]:
    with conn.transaction():
        conn.execute("SELECT set_config('hnsw.ef_search', %s, true)", (str(ef),))
        rows = conn.execute(
            "SELECT id FROM civic_chunks WHERE embedding IS NOT NULL "
            "ORDER BY embedding <=> %s::vector LIMIT %s;",
            (qvec, K),
        ).fetchall()
    return [r[0] for r in rows]


def old_lexical(conn, q: str) -> list[int]:
    rows = conn.execute(
        "SELECT id FROM civic_chunks, plainto_tsquery('english', %s) AS q "
        "WHERE tsv @@ q ORDER BY ts_rank(tsv, q) DESC LIMIT %s;",
        (retrieval._content_terms(q), K),
    ).fetchall()
    return [r[0] for r in rows]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--index", choices=("current", "ivfflat-rebuild", "hnsw"), default="current")
    ap.add_argument("--knobs", default=None,
                    help="comma list (default probes 1,5,10,20,50,100; ef_search 20,40,80,160)")
    ap.add_argument("--max-df", default="1.0,0.2,0.1,0.05,0.02",
                    help="comma list of lexical max_df cut-offs to sweep")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    gold_ids = {g for line in (HERE / "gold.jsonl").read_text().splitlines() if line.strip()
                for g in json.loads(line)["gold_doc_ids"]}

    hnsw = args.index == "hnsw"
    knobs = [int(x) for x in args.knobs.split(",")] if args.knobs else (
        [20, 40, 80, 160] if hnsw else [1, 5, 10, 20, 30, 40, 50, 100])

    conn = psycopg.connect(settings.civic_database_url)
    register_vector(conn)
    sample = sample_titles(conn, args.n, gold_ids)
    titles = [t for t, _ in sample]
    keys = [k for _, k in sample]
    vecs = [embed_query(t) for t in titles]
    print(f"{len(titles)} held-out title queries (gold records excluded)")

    build_s = None
    if args.index != "current":
        # Build the alternative inside an open transaction; rolled back below.
        conn.execute("SET maintenance_work_mem = '512MB'")
        # A parallel build allocates in /dev/shm, which Docker caps at 64MB.
        conn.execute("SET max_parallel_maintenance_workers = 0")
        t = time.perf_counter()
        conn.execute("DROP INDEX civic_chunks_embedding_ivfflat")
        if hnsw:
            conn.execute("CREATE INDEX civic_chunks_embedding_alt ON civic_chunks "
                         "USING hnsw (embedding vector_cosine_ops)")
        else:
            conn.execute("CREATE INDEX civic_chunks_embedding_alt ON civic_chunks "
                         "USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100)")
        build_s = round(time.perf_counter() - t, 1)
        print(f"built {args.index} index in {build_s}s (will be rolled back)")

    exact = [exact_top_k(conn, v) for v in vecs]

    def ann(v, knob):
        if hnsw:
            return hnsw_candidates(conn, v, knob)
        return retrieval._dense_candidates(conn, v, K, probes=knob)

    for v in vecs[:50]:  # warm caches at the most expensive setting
        ann(v, knobs[-1])

    sweep = []
    for knob in knobs:
        recalls, ms = [], []
        for v, ex in zip(vecs, exact):
            ids, dt = timed(ann, v, knob)
            recalls.append(len(set(ids) & set(ex)) / max(1, len(ex)))
            ms.append(dt)
        row = {("ef_search" if hnsw else "probes"): knob,
               "recall_at_20": round(statistics.fmean(recalls), 4),
               "queries_with_full_recall": round(sum(r == 1.0 for r in recalls) / len(recalls), 4),
               "median_ms": round(statistics.median(ms), 2),
               "p95_ms": round(pct(ms, 0.95), 2)}
        sweep.append(row)
        print(row)

    lex = {}
    if args.index == "current":
        arms = [("old_and_plainto", lambda q: old_lexical(conn, q))]
        for df in (float(x) for x in args.max_df.split(",")):
            arms.append((f"or_ts_rank_cd_max_df_{df:g}",
                         lambda q, df=df: retrieval._lexical_candidates(conn, q, K, max_df=df)))
        for t in titles[:30]:  # warm the GIN index / heap pages
            retrieval._lexical_candidates(conn, t, K, max_df=1.0)
        for name, fn in arms:
            ms, empty, hits = [], 0, 0
            for t, key in zip(titles, keys):
                ids, dt = timed(fn, t)
                ms.append(dt)
                empty += not ids
                hits += key in doc_ranking(conn, ids)[:5]
            lex[name] = {"median_ms": round(statistics.median(ms), 2),
                         "p95_ms": round(pct(ms, 0.95), 2),
                         "max_ms": round(max(ms), 2),
                         "zero_result_queries": empty,
                         "known_item_hit_at_5": round(hits / len(titles), 4)}
            print(name, lex[name])

    conn.rollback()
    conn.close()

    if args.out:
        args.out.write_text(json.dumps({
            "index": args.index, "n_queries": len(titles), "k": K,
            "index_build_seconds": build_s, "sweep": sweep, "lexical_latency": lex,
        }, indent=2) + "\n")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
