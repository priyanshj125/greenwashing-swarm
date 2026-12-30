"""Environment-based configuration for GreenWatch AI. Secrets are never hardcoded."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv(env_path: Path) -> None:
    """Load simple KEY=VALUE lines from .env without overriding real environment variables."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


_load_dotenv(ROOT / ".env")


def _env_str(name: str, default: str) -> str:
    value = os.getenv(name)
    return default if value is None or value.strip() == "" else value.strip()


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return float(raw)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().casefold() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    # LLM configuration
    llm_mode: str
    llm_provider: str
    llm_model: str
    llm_api_key: str
    llm_base_url: str
    llm_temperature: float
    llm_max_tokens: int
    llm_timeout_seconds: float
    llm_transport_retries: int
    prompt_version: str

    # Embedding & retrieval
    embedding_backend: str
    embedding_model: str
    embedding_dim: int
    embedding_cache: bool
    retrieval_mode: str
    top_k: int
    candidate_k: int
    rrf_k: int
    use_reranker: bool
    graph_hops: int

    # Chunking & context
    chunk_strategy: str
    chunk_target_tokens: int
    chunk_max_tokens: int
    chunk_overlap_tokens: int
    max_context_tokens: int
    max_repair_attempts: int

    # Neo4j knowledge graph
    neo4j_mode: str
    neo4j_uri: str
    neo4j_user: str
    neo4j_password: str
    neo4j_database: str

    # Multi-source scraping, Tavily AI & LlamaIndex OCR
    scrape_mode: str
    scrape_timeout_seconds: float
    sec_user_agent: str
    tavily_api_key: str
    enable_ocr: bool
    llama_cloud_api_key: str
    use_llamaindex: bool

    # Privacy, guardrails & safety
    pii_masking_enabled: bool
    log_query_content: bool
    allow_failure_simulation: bool
    log_level: str
    max_query_length: int

    # Cost estimation (configurable placeholders)
    price_input_per_million: float
    price_output_per_million: float
    price_label: str
    scenario_analyses: int
    scenario_input_tokens: int
    scenario_output_tokens: int

    # Paths
    data_path: Path
    prompts_dir: Path
    results_dir: Path
    static_dir: Path

    @property
    def live_llm_configured(self) -> bool:
        return bool(self.llm_api_key)


def get_settings() -> Settings:
    return Settings(
        llm_mode=_env_str("LLM_MODE", "mock").casefold(),
        llm_provider=_env_str("LLM_PROVIDER", "openai_compatible"),
        llm_model=_env_str("LLM_MODEL", "gpt-4o-mini"),
        llm_api_key=_env_str("LLM_API_KEY", ""),
        llm_base_url=_env_str("LLM_BASE_URL", "https://api.openai.com/v1"),
        llm_temperature=_env_float("LLM_TEMPERATURE", 0.0),
        llm_max_tokens=_env_int("LLM_MAX_TOKENS", 1000),
        llm_timeout_seconds=_env_float("LLM_TIMEOUT_SECONDS", 30.0),
        llm_transport_retries=_env_int("LLM_TRANSPORT_RETRIES", 1),
        prompt_version=_env_str("PROMPT_VERSION", "v2"),
        embedding_backend=_env_str("EMBEDDING_BACKEND", "hashing").casefold(),
        embedding_model=_env_str("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        embedding_dim=_env_int("EMBEDDING_DIM", 384),
        embedding_cache=_env_bool("EMBEDDING_CACHE", True),
        retrieval_mode=_env_str("RETRIEVAL_MODE", "graph_hybrid").casefold(),
        top_k=_env_int("TOP_K", 6),
        candidate_k=_env_int("CANDIDATE_K", 14),
        rrf_k=_env_int("RRF_K", 60),
        use_reranker=_env_bool("USE_RERANKER", True),
        graph_hops=_env_int("GRAPH_HOPS", 2),
        chunk_strategy=_env_str("CHUNK_STRATEGY", "metadata_context").casefold(),
        chunk_target_tokens=_env_int("CHUNK_TARGET_TOKENS", 350),
        chunk_max_tokens=_env_int("CHUNK_MAX_TOKENS", 480),
        chunk_overlap_tokens=_env_int("CHUNK_OVERLAP_TOKENS", 45),
        max_context_tokens=_env_int("MAX_CONTEXT_TOKENS", 1800),
        max_repair_attempts=_env_int("MAX_REPAIR_ATTEMPTS", 1),
        neo4j_mode=_env_str("NEO4J_MODE", "auto").casefold(),
        neo4j_uri=_env_str("NEO4J_URI", "bolt://localhost:7687"),
        neo4j_user=_env_str("NEO4J_USER", "neo4j"),
        neo4j_password=_env_str("NEO4J_PASSWORD", ""),
        neo4j_database=_env_str("NEO4J_DATABASE", "neo4j"),
        scrape_mode=_env_str("SCRAPE_MODE", "demo").casefold(),
        scrape_timeout_seconds=_env_float("SCRAPE_TIMEOUT_SECONDS", 6.0),
        sec_user_agent=_env_str("SEC_USER_AGENT", "GreenWatchAI research@example.com"),
        tavily_api_key=_env_str("TAVILY_API_KEY", ""),
        enable_ocr=_env_bool("ENABLE_OCR", True),
        llama_cloud_api_key=_env_str("LLAMA_CLOUD_API_KEY", ""),
        use_llamaindex=_env_bool("USE_LLAMAINDEX", True),
        pii_masking_enabled=_env_bool("PII_MASKING_ENABLED", True),
        log_query_content=_env_bool("LOG_QUERY_CONTENT", False),
        allow_failure_simulation=_env_bool("ALLOW_FAILURE_SIMULATION", True),
        log_level=_env_str("LOG_LEVEL", "INFO"),
        max_query_length=_env_int("MAX_QUERY_LENGTH", 2000),
        price_input_per_million=_env_float("PRICE_INPUT_PER_MILLION", 0.15),
        price_output_per_million=_env_float("PRICE_OUTPUT_PER_MILLION", 0.60),
        price_label=_env_str("PRICE_LABEL", "illustrative_unverified_small_model_placeholder"),
        scenario_analyses=_env_int("SCENARIO_ANALYSES", 50000),
        scenario_input_tokens=_env_int("SCENARIO_INPUT_TOKENS", 2500),
        scenario_output_tokens=_env_int("SCENARIO_OUTPUT_TOKENS", 650),
        data_path=ROOT / "data" / "demo_companies.json",
        prompts_dir=ROOT / "prompts",
        results_dir=ROOT / "evaluation" / "results",
        static_dir=ROOT / "app" / "static",
    )
