"""Minimal LLM factory for Gemini, Ollama, OpenAI/ChatGPT, and OpenRouter."""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

load_dotenv(Path(__file__).resolve().parent / ".env")


def get_llm(
    provider: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
) -> BaseChatModel:
    """Return a configured chat model for the selected provider."""
    selected = (provider or os.getenv("LLM_PROVIDER", "gemini")).strip().lower()
    temp = temperature if temperature is not None else float(os.getenv("LLM_TEMPERATURE", "0.2"))
    timeout = int(os.getenv("REQUEST_TIMEOUT_SECONDS", "60"))

    if selected == "gemini":
        return ChatGoogleGenerativeAI(
            model=model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            google_api_key=os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"),
            temperature=temp,
            timeout=timeout,
        )
    if selected == "ollama":
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip().rstrip("/")
        for suffix in ("/api", "/v1"):
            base_url = base_url.removesuffix(suffix)
        api_key = os.getenv("OLLAMA_API_KEY", "").strip()
        client_kwargs = {
            "timeout": timeout,
            **({"headers": {"Authorization": f"Bearer {api_key}"}} if api_key else {}),
        }
        return ChatOllama(
            model=model or os.getenv("OLLAMA_MODEL", "llama3.2"),
            base_url=base_url,
            temperature=temp,
            client_kwargs=client_kwargs,
        )
    if selected in {"openai", "chatgpt"}:
        return ChatOpenAI(
            model=model or os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_BASE_URL") or None,
            temperature=temp,
            timeout=timeout,
        )
    if selected == "openrouter":
        return ChatOpenAI(
            model=model or os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini"),
            api_key=os.getenv("OPENROUTER_API_KEY"),
            base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
            temperature=temp,
            timeout=timeout,
        )
    if selected == "groq":
        return ChatOpenAI(
            model=model or os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
            api_key=os.getenv("GROQ_API_KEY"),
            base_url=os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
            temperature=temp,
            timeout=timeout,
        )
    raise ValueError(f"Unsupported LLM provider: {selected}")
