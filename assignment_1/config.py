"""Application configuration loaded from the root .env file."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Config:
    llm_provider: str
    llm_model: str
    llm_api_key: str | None = field(repr=False)
    llm_base_url: str | None
    supervisor_provider: str
    supervisor_model: str
    supervisor_api_key: str | None = field(repr=False)
    supervisor_base_url: str | None
    target_word_count: int
    min_word_count: int
    max_word_count: int
    approval_score_threshold: int
    max_tool_calls: int
    max_search_results: int
    max_operational_retries: int
    request_timeout_seconds: int
    max_review_attempts: int
    langsmith_tracing: bool
    langsmith_project: str


def _resolve_provider(provider: str, model_override: str | None = None) -> tuple[str, str | None, str | None]:
    if provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise ValueError("Set OPENAI_API_KEY in .env")
        return model_override or os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip(), api_key, os.getenv("OPENAI_BASE_URL", "").strip() or None
    if provider == "openrouter":
        api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        if not api_key:
            raise ValueError("Set OPENROUTER_API_KEY in .env")
        return model_override or os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini").strip(), api_key, os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").strip()
    if provider == "gemini":
        api_key = (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or "").strip()
        if not api_key:
            raise ValueError("Set GOOGLE_API_KEY in .env")
        return model_override or os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip(), api_key, None
    if provider == "ollama":
        api_key = os.getenv("OLLAMA_API_KEY", "").strip() or None
        return model_override or os.getenv("OLLAMA_MODEL", "llama3.2").strip(), api_key, os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip()
    if provider == "groq":
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key:
            raise ValueError("Set GROQ_API_KEY in .env")
        return (
            model_override or os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip(),
            api_key,
            os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1").strip(),
        )
    raise ValueError("Set LLM_PROVIDER to openai, openrouter, gemini, ollama, or groq")


def load_config() -> Config:
    """Load and validate environment variables from the workspace .env file."""
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")

    if not os.getenv("TAVILY_API_KEY", "").strip():
        raise ValueError("Set TAVILY_API_KEY in .env")

    provider = os.getenv("LLM_PROVIDER", "openai").strip().lower()
    model, api_key, base_url = _resolve_provider(provider)
    sup_provider = os.getenv("SUPERVISOR_PROVIDER", "").strip().lower() or provider
    sup_model_override = os.getenv("SUPERVISOR_MODEL", "").strip() or None
    sup_model, sup_api_key, sup_base_url = _resolve_provider(sup_provider, sup_model_override)

    tracing_raw = os.getenv("LANGSMITH_TRACING", "no").strip().lower()
    langsmith_tracing = tracing_raw in ("yes", "true", "1")
    langsmith_project = os.getenv("LANGSMITH_PROJECT", "supervised-blog-generator").strip() or "supervised-blog-generator"
    langsmith_endpoint = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com").strip() or "https://api.smith.langchain.com"
    if langsmith_tracing:
        if not os.getenv("LANGSMITH_API_KEY", "").strip():
            raise ValueError("Set LANGSMITH_API_KEY in .env")
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGSMITH_PROJECT"] = langsmith_project
        os.environ["LANGSMITH_ENDPOINT"] = langsmith_endpoint
    else:
        os.environ["LANGSMITH_TRACING"] = "false"

    cfg = Config(
        llm_provider=provider,
        llm_model=model,
        llm_api_key=api_key,
        llm_base_url=base_url,
        supervisor_provider=sup_provider,
        supervisor_model=sup_model,
        supervisor_api_key=sup_api_key,
        supervisor_base_url=sup_base_url,
        target_word_count=int(os.getenv("TARGET_WORD_COUNT", "500")),
        min_word_count=int(os.getenv("MIN_WORD_COUNT", "450")),
        max_word_count=int(os.getenv("MAX_WORD_COUNT", "550")),
        approval_score_threshold=int(os.getenv("APPROVAL_SCORE_THRESHOLD", "80")),
        max_tool_calls=int(os.getenv("MAX_TOOL_CALLS_PER_ATTEMPT", "3")),
        max_search_results=int(os.getenv("MAX_SEARCH_RESULTS", "5")),
        max_operational_retries=int(os.getenv("MAX_OPERATIONAL_RETRIES", "1")),
        request_timeout_seconds=int(os.getenv("REQUEST_TIMEOUT_SECONDS", "60")),
        max_review_attempts=int(os.getenv("MAX_REVIEW_ATTEMPTS", "2")),
        langsmith_tracing=langsmith_tracing,
        langsmith_project=langsmith_project,
    )

    if not (
        0 < cfg.min_word_count <= cfg.target_word_count <= cfg.max_word_count
        and 1 <= cfg.approval_score_threshold <= 100
        and 1 <= cfg.max_tool_calls <= 10
        and 1 <= cfg.max_search_results <= 20
        and 0 <= cfg.max_operational_retries <= 3
        and cfg.request_timeout_seconds > 0
    ):
        raise ValueError("Invalid limits in .env")

    return cfg
