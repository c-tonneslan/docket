"""Hybrid retrieval over civic_chunks: dense (pgvector) + lexical (tsvector) + RRF.

The load-bearing search algorithm, adapted from AwardGuard's
``backend/app/core/retrieval.py``. In one breath:

    Pure semantic search (embeddings) is great at "this means the same thing" but
    can miss exact civic terms (a bill number, a body name). Pure lexical search
    (Postgres full-text) nails exact terms but is blind to paraphrase. We run
    BOTH over ``civic_chunks``, then combine the two rankings with Reciprocal Rank
    Fusion (RRF) — a simple, robust, score-scale-free merge.

Domain adaptation from AwardGuard: retrieve over ``civic_chunks`` (keyed by chunk
id) instead of ``sections``; hydrate results back to their parent
``civic_documents`` (file_no + title) so the answer layer can cite bills.

The ``reciprocal_rank_fusion`` function is PURE (lists in, list out) so it is
unit-tested with no DB / network / LLM — see tests/test_civic_rrf.py.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

from pgvector.psycopg import register_vector

from app.civic.db import get_conn
from app.civic.embeddings import embed_query
from app.config import settings


@dataclass
class RetrievedChunk:
    """A retrieved civic chunk joined to its parent document's citation fields.

    Distinct from ``CivicChunk`` (the ingest-side record): retrieval doesn't need
    the embedding on the way out, but DOES need the parent document's ``title`` so
    the answer layer can build a ``Citation`` (file_no + title) without a second
    round-trip.
    """

    chunk_id: int
    source_ref: str
    file_no: str | None
    title: str | None
    chunk_index: int
    text: str
    # Parent-document metadata carried through so the answer layer can show the
    # AUTHORITATIVE status/type/intro date in the grounding context. Without the
    # status the model has no way to rebut a false "the law that just passed"
    # premise about a bill that is actually still in committee.
    doc_type: str | None = None
    status: str | None = None
    intro_date: date | None = None

# RRF constant. k=60 is the value from the original Cormack et al. paper and the
# de-facto default; it dampens top-rank influence so no single list dominates.
# (Larger k => flatter per-rank contribution; smaller k => the #1 of each list
# dominates.)
RRF_K = 60

# How many candidates to pull from EACH retriever before fusing.
CANDIDATE_K = 20

# How many fused results to actually hand to the LLM as grounding context.
DEFAULT_TOP_K = 6

# Fusion weights (lexical, dense): classic, unweighted RRF.
#
# These used to be lexical 1.0 / dense 0.5, on the belief that the lexical arm was
# the high-precision one. Two things retired that (see the README eval section):
#   * the lexical arm was returning nothing for natural-language questions
#     (plainto_tsquery ANDs every term), so the weighting had never been tested
#     against real questions; once it returned candidates, the gold-set eval
#     showed it far weaker than the dense arm (hit@5 0.22 vs 0.84);
#   * at k=60 a 2:1 weighting means EVERY lexical candidate (worst: 1/(60+20) =
#     0.0125) outranks EVERY dense-only candidate (best: 0.5/(60+1) = 0.0082), so
#     the dense arm could only reorder items that lexical had already found.
# Equal weights are the default from Cormack et al. The switch was prompted by the
# gold-set result, but no other weights were tried; re-weighting should be done
# on a larger held-out set, not the 32 gold questions.
LEXICAL_WEIGHT = 1.0
DENSE_WEIGHT = 1.0


# ===========================================================================
# Pure fusion (unit-tested, no I/O)
# ===========================================================================


def reciprocal_rank_fusion(
    ranked_lists: list[list[int]],
    k: int = RRF_K,
    weights: list[float] | None = None,
) -> list[tuple[int, float]]:
    """Fuse several ranked lists of chunk ids into one ranking via (weighted) RRF.

    RRF score for a document d:

        score(d) = Σ_over_lists  w_list / (k + rank_in_list(d))

    where ``rank_in_list`` is the **1-based** position of d in that list (the top
    item is rank 1) and ``w_list`` is that list's weight. A document missing from a
    list contributes nothing from that list.

    Args:
        ranked_lists: e.g. ``[dense_ids, lexical_ids]``; each inner list is
            ordered best-first and contains chunk ids.
        k: the RRF damping constant (default 60).
        weights: optional per-list multipliers, positionally aligned with
            ``ranked_lists``. Defaults to 1.0 for every list (classic unweighted
            RRF), so a caller that trusts one retriever more can bias the fusion
            without the pure math changing for existing callers.

    Returns:
        ``[(chunk_id, fused_score), ...]`` ordered best-first.

    Determinism note: ties in fused score are broken by chunk id (ascending) so
    the output is stable and testable.
    """

    if weights is None:
        weights = [1.0] * len(ranked_lists)

    scores: dict[int, float] = {}

    # Walk each list; the position within the list IS the rank.
    for ranked, weight in zip(ranked_lists, weights):
        for index, chunk_id in enumerate(ranked):
            rank = index + 1  # 1-based: first element is rank 1
            scores[chunk_id] = scores.get(chunk_id, 0.0) + weight / (k + rank)

    # Sort by score desc, then chunk id asc for a deterministic tiebreak.
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


# ===========================================================================
# The two retrievers (DB-backed)
# ===========================================================================


def _dense_candidates(
    conn,
    query_vector: list[float],
    k: int,
    jurisdiction: str | None = None,
    probes: int | None = None,
) -> list[int]:
    """Top-k chunk ids by cosine distance (pgvector ``<=>`` operator).

    ``<=>`` is pgvector's cosine *distance* (smaller = more similar), so ascending
    order = best first. The bound query vector is a plain ``list[float]``; pgvector
    has no ``vector <=> double precision[]`` operator, so we cast the parameter with
    ``%s::vector`` to coerce the array literal to the vector type before the
    distance operator sees it.

    When ``jurisdiction`` is given, join the parent document (chunks carry no
    jurisdiction of their own) and restrict to that city; otherwise search the
    whole corpus with the original single-table query.

    ``probes`` (default ``settings.ivfflat_probes``) sets pgvector's
    ``ivfflat.probes`` for this query only: ``set_config(..., is_local => true)``
    inside ``conn.transaction()`` scopes it to the transaction, so it never leaks
    to other users of a pooled connection and works whether or not the connection
    is in autocommit mode. pgvector's default of 1 probe scans ~1/100th of the
    index and misses most true neighbours (see ``Settings.ivfflat_probes``).
    """

    if probes is None:
        probes = settings.ivfflat_probes
    register_vector(conn)
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("SELECT set_config('ivfflat.probes', %s, true);", (str(int(probes)),))
        if jurisdiction is None:
            cur.execute(
                """
                SELECT id
                FROM civic_chunks
                WHERE embedding IS NOT NULL
                ORDER BY embedding <=> %s::vector
                LIMIT %s;
                """,
                (query_vector, k),
            )
        else:
            cur.execute(
                """
                SELECT c.id
                FROM civic_chunks c
                JOIN civic_documents d ON d.id = c.document_id
                WHERE c.embedding IS NOT NULL AND d.jurisdiction = %s
                ORDER BY c.embedding <=> %s::vector
                LIMIT %s;
                """,
                (jurisdiction, query_vector, k),
            )
        return [row[0] for row in cur.fetchall()]


# Civic-generic terms that appear in nearly every record ("bill", "ordinance",
# "council") AND in the scaffolding of most questions ("what recent legislation
# concerning ..."). Standard English stop-words are already dropped by the
# ``'english'`` text-search config (``to_tsquery`` / ``plainto_tsquery``); these
# are the DOMAIN stop-words it can't know about. Left in the lexical query they
# match *everything* — a question about "convenience fees" otherwise ranks every
# procedural communication that merely contains the word "bill" above the actual
# fee ordinance. Stripping them lets the DISCRIMINATIVE topic words
# ("convenience", "fees", "zoning") drive the lexical rank. The dense (semantic) arm still sees the FULL query, so paraphrase recall is
# untouched — this only sharpens the lexical arm.
_DOMAIN_STOPWORDS = frozenset(
    {
        "legislation", "legislative", "legislature", "bill", "bills", "ordinance",
        "ordinances", "resolution", "resolutions", "council", "councilmember",
        "city", "philadelphia", "recent", "recently", "concern", "concerns",
        "concerning", "relate", "relates", "related", "relating", "honor",
        "honors", "honoring", "message", "transmit", "transmitting", "advise",
        "advising", "matter", "matters", "pass", "passed", "law", "laws",
        "committee", "propose", "proposed", "amend", "amending",
    }
)

# Word = a run of letters or digits (Unicode-aware). Digits are kept on purpose:
# a bill number ("260640") is one of the most discriminative things a question can
# contain. Underscores/punctuation are the separators.
_WORD_RE = re.compile(r"[^\W_]+")


def _content_terms(query: str) -> str:
    """Reduce a natural-language question to its discriminative topic words.

    Drops civic-generic terms (see ``_DOMAIN_STOPWORDS``) and returns the survivors
    space-joined for ``plainto_tsquery``. Used by the bill-listing topic filter
    (``bills.py``), where AND semantics are what we want; the retrieval lexical
    arm uses ``_lexical_tsquery`` (OR semantics) instead. If nothing survives — a
    question built only of generic terms — returns the original ``query``
    unchanged so the filter still runs rather than searching for an empty string.
    """

    terms = [w for w in _WORD_RE.findall(query.lower()) if w not in _DOMAIN_STOPWORDS]
    return " ".join(terms) if terms else query


def _lexical_tsquery(query: str) -> str | None:
    """Build an OR ``to_tsquery`` expression from a natural-language question.

    ``plainto_tsquery`` ANDs every term, so a full question ("which bill made
    drugstores keep overdose-reversal medication in stock ...") only matches a
    chunk that contains *every* word -- in practice none, so the lexical arm
    returned nothing for natural-language questions. Here the terms are ORed
    instead, and ``ts_rank_cd`` (cover density: more matched terms, closer
    together, rank higher) orders the matches, so a chunk that hits several of the
    discriminative words still floats to the top.

    Stop-word handling:
      * civic-generic words (``_DOMAIN_STOPWORDS``) are dropped here, so "bill" or
        "ordinance" can't match half the corpus;
      * ordinary English stop-words ("which", "the", "in") are left for
        Postgres's ``'english'`` config, which removes them the same way the
        ``tsv`` column was built, so indexing and querying can't disagree about
        what a stop-word is;
      * corpus-common words ("street", "shall", "provide") are dropped in SQL by
        document frequency -- see ``_LEXICAL_TSQUERY_CTE``.

    Terms are lower-cased, de-duplicated in order, and restricted to runs of
    letters/digits (``_WORD_RE``), so nothing tsquery treats as syntax
    (``& | ! ( ) : * '``) can reach the expression.

    Falls back to the civic-generic words themselves when nothing else survives
    (a question made only of generic words still searches something), and returns
    ``None`` when the query has no words at all -- the caller then skips the
    database round-trip.
    """

    words = list(dict.fromkeys(_WORD_RE.findall(query.lower())))
    terms = [w for w in words if w not in _DOMAIN_STOPWORDS] or words
    return " | ".join(terms) if terms else None


# Turns the OR expression from ``_lexical_tsquery`` into the tsquery actually
# searched, in one round-trip:
#   1. ``to_tsvector('english', ...)`` stems the terms and drops English stop-words
#      with the same config that built the ``tsv`` column;
#   2. lexemes that ANALYZE's statistics say occur in more than ``max_df`` of all
#      chunks (``pg_stats.most_common_elems`` for ``tsv``) are dropped -- they carry
#      almost no ranking signal (``ts_rank_cd`` has no IDF term, so a chunk full of
#      "street"/"shall"/"provide" would otherwise outrank the topical one), and
#      they are what makes an OR query match most of the table and rank slowly;
#   3. the rarest lexeme is always kept, so a question built only of common words
#      still searches something;
#   4. the survivors are ORed into a tsquery ``q`` (``NULL`` if nothing is left,
#      which matches no rows).
# Without statistics (a table never ANALYZEd) step 2 drops nothing.
_LEXICAL_TSQUERY_CTE = """
    WITH common AS (
        SELECT u.lexeme, u.freq
        FROM pg_stats s,
             unnest(s.most_common_elems::text::text[], s.most_common_elem_freqs)
                 AS u(lexeme, freq)
        WHERE s.schemaname = current_schema()
          AND s.tablename = 'civic_chunks' AND s.attname = 'tsv'
    ),
    terms AS (
        SELECT t.lexeme, COALESCE(c.freq, 0) AS freq,
               row_number() OVER (ORDER BY COALESCE(c.freq, 0), t.lexeme) AS rarity
        FROM unnest(to_tsvector('english', %s)) AS t
        LEFT JOIN common c ON c.lexeme = t.lexeme
    ),
    tsq AS (
        SELECT string_agg(quote_literal(lexeme), ' | ')::tsquery AS q
        FROM terms
        WHERE freq <= %s OR rarity = 1
    )
"""


def _lexical_candidates(
    conn,
    query: str,
    k: int,
    jurisdiction: str | None = None,
    max_df: float | None = None,
) -> list[int]:
    """Top-k chunk ids by full-text relevance (``ts_rank_cd`` over the tsv column).

    The question becomes an OR expression via ``_lexical_tsquery`` (see there for
    why not ``plainto_tsquery``), which ``_LEXICAL_TSQUERY_CTE`` stems and prunes
    of corpus-common lexemes (document frequency above ``max_df``, default
    ``settings.lexical_max_df``). ``ts_rank_cd`` (cover density) scores each
    matching chunk -- more query terms, closer together, rank higher -- hence
    DESC, with chunk id as a deterministic tiebreak. Rows that don't match at all
    are filtered by ``tsv @@ q`` so they never enter the lexical ranking. When
    ``jurisdiction`` is given, join the parent document and restrict to that city.
    """

    expr = _lexical_tsquery(query)
    if expr is None:
        return []
    if max_df is None:
        max_df = settings.lexical_max_df
    with conn.cursor() as cur:
        if jurisdiction is None:
            cur.execute(
                _LEXICAL_TSQUERY_CTE
                + """
                SELECT id
                FROM civic_chunks, tsq
                WHERE tsv @@ q
                ORDER BY ts_rank_cd(tsv, q) DESC, id
                LIMIT %s;
                """,
                (expr, max_df, k),
            )
        else:
            cur.execute(
                _LEXICAL_TSQUERY_CTE
                + """
                SELECT c.id
                FROM civic_chunks c
                JOIN civic_documents d ON d.id = c.document_id, tsq
                WHERE c.tsv @@ q AND d.jurisdiction = %s
                ORDER BY ts_rank_cd(c.tsv, q) DESC, c.id
                LIMIT %s;
                """,
                (expr, max_df, jurisdiction, k),
            )
        return [row[0] for row in cur.fetchall()]


def _fetch_chunks(conn, chunk_ids: list[int]) -> dict[int, RetrievedChunk]:
    """Hydrate chunk ids into records carrying their parent document's citation.

    Joins each chunk back to its parent ``civic_documents`` so the returned record
    carries the bill ``file_no`` and ``title`` the answer layer needs to cite.
    """

    if not chunk_ids:
        return {}
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT c.id, d.source_ref, d.file_no, d.title, c.chunk_index, c.text,
                   d.doc_type, d.status, d.intro_date
            FROM civic_chunks c
            JOIN civic_documents d ON d.id = c.document_id
            WHERE c.id = ANY(%s);
            """,
            (chunk_ids,),
        )
        return {
            row[0]: RetrievedChunk(
                chunk_id=row[0],
                source_ref=row[1],
                file_no=row[2],
                title=row[3],
                chunk_index=row[4],
                text=row[5],
                doc_type=row[6],
                status=row[7],
                intro_date=row[8],
            )
            for row in cur.fetchall()
        }


# ===========================================================================
# Public entry point
# ===========================================================================


def retrieve(
    query: str, top_k: int = DEFAULT_TOP_K, jurisdiction: str | None = None
) -> list[RetrievedChunk]:
    """Hybrid-retrieve the top_k most relevant civic chunks for a query.

    Flow:
        1. Embed the query once.
        2. Dense retriever -> ranked list of chunk ids.
        3. Lexical retriever -> ranked list of chunk ids.
        4. RRF-fuse the two rankings.
        5. Hydrate the top_k fused ids into RetrievedChunk records (in fused order),
           each carrying its parent document's file_no + title for citation.

    ``jurisdiction`` (a Legistar client slug) scopes both retrievers to one city;
    ``None`` searches the whole corpus.
    """

    query_vector = embed_query(query)

    with get_conn() as conn:
        dense_ids = _dense_candidates(conn, query_vector, CANDIDATE_K, jurisdiction)
        lexical_ids = _lexical_candidates(conn, query, CANDIDATE_K, jurisdiction)

        # Weights are positional (see LEXICAL_WEIGHT / DENSE_WEIGHT); order here
        # MUST match the weights order.
        fused = reciprocal_rank_fusion(
            [dense_ids, lexical_ids], weights=[DENSE_WEIGHT, LEXICAL_WEIGHT]
        )
        top_ids = [cid for cid, _score in fused[:top_k]]

        by_id = _fetch_chunks(conn, top_ids)

    # Preserve fused order; skip any id that somehow didn't hydrate.
    return [by_id[cid] for cid in top_ids if cid in by_id]
