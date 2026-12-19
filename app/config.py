from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    database_path: str = "tasks.db"

    # ------------------------------------------------------------------
    # Civic-intelligence slice (feat/civic-intel-slice).
    #
    # These are ADDITIVE to the existing tasks/auth config. They all carry
    # safe local defaults so the app still boots with zero configuration for
    # local development — the only fail-loud case is a true secret, and the
    # sole optional secret here (ingest_token) is handled by disabling the
    # /civic/ingest route (503) when unset rather than crashing at boot.
    # ------------------------------------------------------------------

    # Postgres + pgvector connection string for the civic corpus. Default
    # matches the pgvector service credentials in docker-compose.yml.
    civic_database_url: str = "postgresql://tf:tf@localhost:5432/civicscope"

    # How many IVFFlat lists the dense retriever scans per query (pgvector's
    # ``ivfflat.probes``). The index is built with lists=100; pgvector's default
    # of probes=1 scans ~1% of it and misses most true nearest neighbours.
    # Applied per transaction in ``retrieval._dense_candidates``. Chosen from a
    # recall-vs-latency sweep over held-out queries (evals/tuning_sweep.py), not
    # from the gold questions. Higher = better recall, slower; 100 = exact search.
    ivfflat_probes: int = 40

    # The lexical (full-text) arm ORs the question's terms, then drops any stemmed
    # term that occurs in more than this fraction of chunks (read from Postgres's
    # ANALYZE statistics for civic_chunks.tsv). Such terms ("street", "shall",
    # "provide") carry little signal and make an OR query match most of the table.
    # Chosen on held-out title queries (evals/tuning_sweep.py), not the gold set.
    lexical_max_df: float = 0.05

    # Local Ollama server + model for the cite-or-refuse synthesis step.
    # Runs fully local at $0 with no API key.
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:8b"

    # Which LLM backend writes the grounded answer: "ollama" (default, local,
    # $0) or "anthropic" (Claude API; would require an anthropic key).
    llm_provider: str = "ollama"

    # Optional Anthropic backend config, read by answer.py when
    # llm_provider="anthropic". Left None by default so the default local Ollama
    # path needs no key; when unset the anthropic branch degrades to a refusal
    # explaining the key is missing rather than crashing.
    anthropic_api_key: str | None = None
    anthropic_model: str = "claude-3-5-sonnet-latest"

    # Optional Groq backend (llm_provider="groq"). Groq's Chat Completions API is
    # OpenAI-compatible, free (no card), and fast — the $0 hosted option. Read by
    # answer.py; when the key is unset the groq branch degrades to a refusal.
    groq_api_key: str | None = None
    groq_model: str = "llama-3.3-70b-versatile"

    # Legistar Web API client slug for the scoped jurisdiction. This slice is
    # hardcoded to Philadelphia ("phila"), verified against the live API.
    legistar_client: str = "phila"

    # Shared secret gating POST /civic/ingest. OPTIONAL: when unset the ingest
    # route is disabled (503) so the expensive fetch/embed/upsert pipeline is
    # never exposed unauthenticated. When set, callers must send a matching
    # X-Ingest-Token header.
    ingest_token: str | None = None

    # Secret used to sign session tokens for civic user accounts. The default is a
    # development-only value; set AUTH_SECRET in any real deployment.
    auth_secret: str = "dev-only-change-me"

settings = Settings()
