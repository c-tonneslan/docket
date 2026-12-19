"""Measure docket's retrieval quality against a hand-written gold set.

Runs every gold question through docket's OWN retrieval code
(``app.civic.retrieval``) and reports document-level hit@1/3/5/10 and MRR for
three arms:

* ``lexical`` -- ``_lexical_candidates`` alone (Postgres full-text, OR tsquery
  ranked by ts_rank_cd)
* ``dense``   -- ``_dense_candidates`` alone (pgvector cosine, bge-small-en-v1.5)
* ``hybrid``  -- both, fused with ``reciprocal_rank_fusion`` using the same
  weights and candidate depth as ``retrieve()``

It also reports ``ctx@6``: whether a gold record is among the 6 chunks the
public ``retrieve()`` actually hands the LLM (``answer.TOP_K``).

Optional, needs a local Ollama (``--refusal``): runs the out-of-scope set (and
the gold set) through ``answer.answer_question`` and reports refusal rates.

Retrieval works on chunks; the gold set names records (Legistar file numbers).
Each arm's chunk ranking is collapsed to a document ranking by keeping the first
occurrence of each file number, so hit@k means "a gold record is among the top k
distinct records". Arms pull ``CANDIDATE_K`` (20) chunks, same as production, so
a ranking can hold fewer than 10 distinct records; anything not retrieved scores 0.

Per-query wall-clock latency of each arm's SQL (embedding excluded) is recorded
too. ``--probes N`` overrides ``settings.ivfflat_probes`` for the whole run,
including the ``retrieve()`` ctx@6 pass.

Usage:
    CIVIC_DATABASE_URL=postgresql://tf:tf@localhost:5432/civicscope \\
        .venv/bin/python -m evals.retrieval_eval [--refusal] [--probes N]
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from datetime import date
from pathlib import Path

import psycopg

from app.civic import retrieval
from app.civic.embeddings import MODEL_NAME, embed_query
from app.config import settings

HERE = Path(__file__).resolve().parent
KS = (1, 3, 5, 10)
ARMS = ("lexical", "dense", "hybrid")


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def file_nos_for(conn, chunk_ids: list[int]) -> dict[int, str]:
    """chunk id -> citation key (file_no, or source_ref when file_no is null)."""

    if not chunk_ids:
        return {}
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT c.id, COALESCE(d.file_no, d.source_ref)
            FROM civic_chunks c JOIN civic_documents d ON d.id = c.document_id
            WHERE c.id = ANY(%s);
            """,
            (chunk_ids,),
        )
        return dict(cur.fetchall())


def to_doc_ranking(chunk_ids: list[int], key: dict[int, str]) -> list[str]:
    seen: list[str] = []
    for cid in chunk_ids:
        doc = key.get(cid)
        if doc is not None and doc not in seen:
            seen.append(doc)
    return seen


def first_gold_rank(ranking: list[str], gold: set[str]) -> int | None:
    for i, doc in enumerate(ranking, start=1):
        if doc in gold:
            return i
    return None


def run_retrieval(gold: list[dict], jurisdiction: str | None) -> list[dict]:
    rows = []
    # A dedicated connection, not the app pool. ``_dense_candidates`` applies
    # ``settings.ivfflat_probes`` per transaction itself.
    with psycopg.connect(settings.civic_database_url) as conn:
        for item in gold:
            q = item["query"]
            qvec = embed_query(q)
            t0 = time.perf_counter()
            dense = retrieval._dense_candidates(conn, qvec, retrieval.CANDIDATE_K, jurisdiction)
            t1 = time.perf_counter()
            lexical = retrieval._lexical_candidates(conn, q, retrieval.CANDIDATE_K, jurisdiction)
            t2 = time.perf_counter()
            fused = [
                cid
                for cid, _ in retrieval.reciprocal_rank_fusion(
                    [dense, lexical],
                    weights=[retrieval.DENSE_WEIGHT, retrieval.LEXICAL_WEIGHT],
                )
            ]
            key = file_nos_for(conn, list({*dense, *lexical}))
            gold_ids = set(item["gold_doc_ids"])
            row = {"id": item["id"], "tags": item.get("tags", []), "query": q,
                   "gold": item["gold_doc_ids"],
                   "ms": {"dense": round((t1 - t0) * 1000, 2),
                          "lexical": round((t2 - t1) * 1000, 2)}}
            for arm, ids in (("lexical", lexical), ("dense", dense), ("hybrid", fused)):
                ranking = to_doc_ranking(ids, key)
                row[arm] = {"rank": first_gold_rank(ranking, gold_ids), "top5": ranking[:5],
                            "n_docs": len(ranking)}
            rows.append(row)
    return rows


def run_ctx(gold: list[dict], jurisdiction: str | None, top_k: int) -> dict[str, bool]:
    """Is a gold record among the chunks the PUBLIC retrieve() returns?"""

    out = {}
    for item in gold:
        chunks = retrieval.retrieve(item["query"], top_k=top_k, jurisdiction=jurisdiction)
        keys = {c.file_no or c.source_ref for c in chunks}
        out[item["id"]] = bool(keys & set(item["gold_doc_ids"]))
    return out


def summarize(rows: list[dict], arm: str) -> dict[str, float]:
    ranks = [r[arm]["rank"] for r in rows]
    s = {f"hit@{k}": sum(1 for x in ranks if x is not None and x <= k) / len(ranks) for k in KS}
    s["mrr"] = statistics.fmean(1.0 / x if x else 0.0 for x in ranks)
    return s


def latency_summary(rows: list[dict]) -> dict[str, dict[str, float]]:
    out = {}
    for arm in ("dense", "lexical"):
        ms = sorted(r["ms"][arm] for r in rows)
        out[arm] = {"median_ms": round(statistics.median(ms), 2),
                    "p95_ms": round(ms[min(len(ms) - 1, int(0.95 * len(ms)))], 2),
                    "max_ms": round(ms[-1], 2)}
    return out


def run_answers(items: list[dict], jurisdiction: str | None) -> list[dict]:
    from app.civic.answer import answer_question

    out = []
    for item in items:
        t = time.time()
        resp = answer_question(item["query"], jurisdiction=jurisdiction)
        cited = [c.file_no for c in resp.citations]
        out.append({
            "id": item["id"], "refused": resp.refused, "cited": cited,
            "gold_cited": bool(set(cited) & set(item.get("gold_doc_ids", []))),
            "answer": resp.answer, "seconds": round(time.time() - t, 1),
        })
    return out


def corpus_stats() -> dict:
    with psycopg.connect(settings.civic_database_url) as conn:
        docs = conn.execute(
            "SELECT jurisdiction, count(*), min(intro_date), max(intro_date) "
            "FROM civic_documents GROUP BY 1 ORDER BY 1"
        ).fetchall()
        chunks = conn.execute("SELECT count(*) FROM civic_chunks").fetchone()[0]
    return {
        "documents": {j: {"count": n, "intro_min": str(a), "intro_max": str(b)} for j, n, a, b in docs},
        "chunks": chunks,
    }


def fmt_table(summ: dict[str, dict[str, float]], ctx: float | None) -> str:
    lines = ["| Retriever | hit@1 | hit@3 | hit@5 | hit@10 | MRR |",
             "|---|---|---|---|---|---|"]
    names = {"lexical": "Full-text only (`_lexical_candidates`)",
             "dense": "Vector only (`_dense_candidates`)",
             "hybrid": "Hybrid RRF (as in `retrieve()`)"}
    for arm in ARMS:
        s = summ[arm]
        lines.append(f"| {names[arm]} | " + " | ".join(f"{s[f'hit@{k}']:.2f}" for k in KS)
                     + f" | {s['mrr']:.3f} |")
    out = "\n".join(lines)
    if ctx is not None:
        out += f"\n\nGold record inside the 6 chunks `retrieve()` sends the LLM: {ctx:.2f}"
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gold", type=Path, default=HERE / "gold.jsonl")
    ap.add_argument("--oos", type=Path, default=HERE / "out_of_scope.jsonl")
    ap.add_argument("--jurisdiction", default=None,
                    help="Legistar slug to scope retrieval (default: none, like /civic/ask)")
    ap.add_argument("--probes", type=int, default=None,
                    help="override settings.ivfflat_probes for this run (default: the setting)")
    ap.add_argument("--refusal", action="store_true",
                    help="also run answer_question (needs Ollama) on out-of-scope + gold questions")
    ap.add_argument("--out", type=Path, default=HERE / "results.json")
    args = ap.parse_args()

    if args.probes is not None:
        settings.ivfflat_probes = args.probes
    gold = load_jsonl(args.gold)
    run_retrieval(gold[:3], args.jurisdiction)  # warm-up: model load, DB cache
    rows = run_retrieval(gold, args.jurisdiction)
    summ = {arm: summarize(rows, arm) for arm in ARMS}
    by_tag = {}
    for tag in sorted({t for r in rows for t in r["tags"]}):
        sub = [r for r in rows if tag in r["tags"]]
        by_tag[tag] = {"n": len(sub), **{arm: summarize(sub, arm) for arm in ARMS}}

    ctx_rows = run_ctx(gold, args.jurisdiction, top_k=6)
    ctx = sum(ctx_rows.values()) / len(ctx_rows)
    latency = latency_summary(rows)

    result = {
        "date": date.today().isoformat(),
        "embedding_model": MODEL_NAME,
        "candidate_k": retrieval.CANDIDATE_K,
        "rrf": {"k": retrieval.RRF_K, "lexical_weight": retrieval.LEXICAL_WEIGHT,
                "dense_weight": retrieval.DENSE_WEIGHT},
        "jurisdiction": args.jurisdiction,
        "ivfflat_probes": settings.ivfflat_probes,
        "corpus": corpus_stats(),
        "n_questions": len(gold),
        "summary": summ,
        "by_tag": by_tag,
        "ctx_at_6": ctx,
        "latency": latency,
        "per_question": rows,
        "python": platform.python_version(),
    }

    print(f"{len(gold)} questions | corpus: {result['corpus']}")
    print(fmt_table(summ, ctx))
    print(f"\nivfflat.probes={settings.ivfflat_probes} | arm SQL latency (ms): {latency}")
    for tag, t in by_tag.items():
        print(f"\n[{tag}] n={t['n']}")
        print(fmt_table({a: t[a] for a in ARMS}, None))

    if args.refusal:
        oos = load_jsonl(args.oos)
        oos_ans = run_answers(oos, args.jurisdiction)
        gold_ans = run_answers(gold, args.jurisdiction)
        result["llm"] = {"provider": settings.llm_provider, "model": settings.ollama_model}
        result["out_of_scope"] = oos_ans
        result["gold_answers"] = gold_ans
        n_ref = sum(a["refused"] for a in oos_ans)
        n_false = sum(a["refused"] for a in gold_ans)
        n_cite = sum(a["gold_cited"] for a in gold_ans)
        print(f"\nOut-of-scope correctly refused: {n_ref}/{len(oos_ans)}")
        print(f"In-scope (gold) questions refused: {n_false}/{len(gold_ans)}")
        print(f"In-scope answers citing a gold record: {n_cite}/{len(gold_ans)}")

    args.out.write_text(json.dumps(result, indent=2, default=str) + "\n")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
