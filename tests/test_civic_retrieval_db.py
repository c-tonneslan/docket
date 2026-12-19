"""Real-Postgres checks for the two retrievers -- SKIPS cleanly with no database.

The mock-cursor tests pin the SQL text; these prove the behaviour against a live
pgvector Postgres (CI runs one as a service):

* the lexical arm uses OR semantics -- a question whose words are only partly
  present in a chunk still finds it (``plainto_tsquery`` returned nothing);
* English stop-words are removed by ``to_tsquery('english', ...)``;
* ``ivfflat.probes`` set by ``_dense_candidates`` does not outlive its
  transaction.
"""

from __future__ import annotations

import pytest

from tests.test_civic_db import _postgres_available

pytestmark = pytest.mark.skipif(
    not _postgres_available(),
    reason="civic Postgres not reachable — skipping retrieval DB tests",
)

SOURCE_REF = "lexical-or-test-1"


@pytest.fixture
def seeded():
    civic_db = pytest.importorskip("app.civic.db")
    from pgvector.psycopg import register_vector

    from app.civic.schemas import CivicChunk, CivicDocument

    civic_db.init()
    doc = CivicDocument(
        source_ref=SOURCE_REF, doc_type="BILL", file_no="990777",
        title="Zyxquorble regulation", body_name="CITY COUNCIL", status="INTRODUCED",
        intro_date=None, url="https://example.test/990777", raw={"MatterId": SOURCE_REF},
    )
    chunk = CivicChunk(
        source_ref=SOURCE_REF, file_no="990777", chunk_index=0,
        text="An ordinance requiring every zyxquorble vendor to post a plimbazz notice.",
        embedding=[0.01] * civic_db.EMBEDDING_DIM,
    )
    with civic_db.get_conn() as conn:
        register_vector(conn)
        civic_db.upsert_document(conn, doc, [chunk])
        conn.commit()
        chunk_id = conn.execute(
            "SELECT c.id FROM civic_chunks c JOIN civic_documents d ON d.id = c.document_id "
            "WHERE d.source_ref = %s", (SOURCE_REF,)).fetchone()[0]
    try:
        yield civic_db, chunk_id
    finally:
        with civic_db.get_conn() as conn:
            conn.execute("DELETE FROM civic_documents WHERE source_ref = %s", (SOURCE_REF,))
            conn.commit()


def test_partial_term_match_is_found_with_or_semantics(seeded):
    from app.civic import retrieval

    civic_db, chunk_id = seeded
    # "frobnicate" and "wibblewobble" appear nowhere: AND semantics would return [].
    q = "Which bill makes a zyxquorble vendor frobnicate their wibblewobble?"
    with civic_db.get_conn() as conn:
        anded = conn.execute(
            "SELECT count(*) FROM civic_chunks WHERE tsv @@ plainto_tsquery('english', %s)",
            (retrieval._content_terms(q),)).fetchone()[0]
        ids = retrieval._lexical_candidates(conn, q, 20)
    assert anded == 0
    assert chunk_id in ids


def test_more_matched_terms_rank_first(seeded):
    from app.civic import retrieval

    civic_db, chunk_id = seeded
    with civic_db.get_conn() as conn:
        ids = retrieval._lexical_candidates(conn, "zyxquorble plimbazz notice", 20)
    assert ids and ids[0] == chunk_id


def test_english_stopwords_are_dropped_by_postgres(seeded):
    from app.civic import retrieval

    civic_db, _ = seeded
    expr = retrieval._lexical_tsquery("which of the zyxquorble rules is in it")
    with civic_db.get_conn() as conn:
        parsed = conn.execute("SELECT to_tsquery('english', %s)::text", (expr,)).fetchone()[0]
    assert parsed == "'zyxquorbl' | 'rule'"


def test_wordless_query_returns_nothing(seeded):
    from app.civic import retrieval

    civic_db, _ = seeded
    with civic_db.get_conn() as conn:
        assert retrieval._lexical_candidates(conn, "?!", 20) == []
        # Only English stop-words: Postgres reduces the tsquery to empty, no rows.
        assert retrieval._lexical_candidates(conn, "the of and", 20) == []


def test_probes_setting_does_not_leak_past_the_transaction(seeded):
    import psycopg

    from app.civic import retrieval
    from app.config import settings

    civic_db, chunk_id = seeded
    with psycopg.connect(settings.civic_database_url, autocommit=True) as conn:
        # Load pgvector in this session first so its GUC exists, then read the
        # session's value (the default differs across pgvector versions).
        conn.execute("SELECT '[1]'::vector")
        show = "SELECT current_setting('ivfflat.probes', true)"
        before = conn.execute(show).fetchone()[0]
        ids = retrieval._dense_candidates(conn, [0.01] * civic_db.EMBEDDING_DIM, 5, probes=37)
        after = conn.execute(show).fetchone()[0]
    assert chunk_id in ids
    assert before != "37"
    assert after == before


@pytest.fixture
def common_and_rare():
    """20 chunks share 'qqcommonterm'; one of them also has 'qqrareterm'. ANALYZEd."""

    civic_db = pytest.importorskip("app.civic.db")
    from pgvector.psycopg import register_vector

    from app.civic.schemas import CivicChunk, CivicDocument

    civic_db.init()
    refs = [f"lexical-df-test-{i}" for i in range(20)]
    with civic_db.get_conn() as conn:
        register_vector(conn)
        for i, ref in enumerate(refs):
            text = "qqcommonterm filler words" + (" qqrareterm" if i == 0 else "")
            doc = CivicDocument(
                source_ref=ref, doc_type="BILL", file_no=f"99{i:04d}", title="t",
                body_name=None, status=None, intro_date=None, url=None, raw={"MatterId": ref},
            )
            civic_db.upsert_document(conn, doc, [CivicChunk(
                source_ref=ref, file_no=f"99{i:04d}", chunk_index=0, text=text,
                embedding=[0.01] * civic_db.EMBEDDING_DIM)])
        conn.commit()
        conn.execute("ANALYZE civic_chunks")
        rare_id = conn.execute(
            "SELECT id FROM civic_chunks WHERE tsv @@ to_tsquery('english', 'qqrareterm')"
        ).fetchone()[0]
    try:
        yield civic_db, rare_id
    finally:
        with civic_db.get_conn() as conn:
            conn.execute("DELETE FROM civic_documents WHERE source_ref = ANY(%s)", (refs,))
            conn.commit()


def test_corpus_common_terms_are_pruned_by_document_frequency(common_and_rare):
    from app.civic import retrieval

    civic_db, rare_id = common_and_rare
    with civic_db.get_conn() as conn:
        freq = conn.execute(
            "SELECT u.f FROM pg_stats s, unnest(s.most_common_elems::text::text[], "
            "s.most_common_elem_freqs) u(e, f) WHERE s.tablename = 'civic_chunks' "
            "AND s.attname = 'tsv' AND u.e = 'qqcommonterm'").fetchone()
        if freq is None or freq[0] <= 0.5:
            pytest.skip("other rows in civic_chunks dilute the test lexeme's frequency")
        unpruned = retrieval._lexical_candidates(conn, "qqcommonterm qqrareterm", 50, max_df=1.0)
        pruned = retrieval._lexical_candidates(conn, "qqcommonterm qqrareterm", 50, max_df=0.5)
        # Only common terms: the rarest one is still searched.
        only_common = retrieval._lexical_candidates(conn, "qqcommonterm", 50, max_df=0.5)
    assert len(unpruned) == 20 and unpruned[0] == rare_id
    assert pruned == [rare_id]
    assert len(only_common) == 20
