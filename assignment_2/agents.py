"""Multi-provider streaming debate agents (Moderator, Pro, Con)."""

import json
import os
from pathlib import Path
import re
import time
from typing import Any, Callable

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from prompts import MEMORY_EXTRACTION_PROMPT, MODERATOR_MEMORY_PROMPT, MODERATOR_VERDICT_PROMPT, ROUND_PROMPTS
from schemas import DebateMemorySummary, MemoryDecision, TurnRecord

load_dotenv(Path(__file__).resolve().parent.parent / ".env")


def extract_chunk_text(chunk: Any) -> str:
    content = getattr(chunk, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(x if isinstance(x, str) else str(x.get("text", "")) for x in content if isinstance(x, (str, dict)) and (isinstance(x, str) or x.get("type") == "text"))
    return ""


def parse_winner(verdict: str) -> str | None:
    match = re.search(r"\*{0,2}Winner:\s*(Pro|Con)\*{0,2}", verdict, flags=re.IGNORECASE)
    return ("Pro" if match.group(1).lower() == "pro" else "Con") if match else None


def _resolve_provider(provider: str, model_override: str | None = None) -> tuple[str, str | None, str | None]:
    cfg = {
        "openai": ("OPENAI_API_KEY", "OPENAI_MODEL", "gpt-4o-mini", os.getenv("OPENAI_BASE_URL") or None),
        "openrouter": ("OPENROUTER_API_KEY", "OPENROUTER_MODEL", "openai/gpt-4o-mini", os.getenv("OPENROUTER_BASE_URL") or "https://openrouter.ai/api/v1"),
        "groq": ("GROQ_API_KEY", "GROQ_MODEL", "llama-3.3-70b-versatile", os.getenv("GROQ_BASE_URL") or "https://api.groq.com/openai/v1"),
        "gemini": ("GOOGLE_API_KEY", "GEMINI_MODEL", "gemini-2.5-flash", None),
        "ollama": ("OLLAMA_API_KEY", "OLLAMA_MODEL", "llama3.2", os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434"),
    }
    if provider not in cfg:
        raise ValueError(f"Unsupported LLM_PROVIDER: {provider}")
    key_env, model_env, default_model, base_url = cfg[provider]
    api_key = (os.getenv(key_env) or (os.getenv("GEMINI_API_KEY") if provider == "gemini" else "") or "").strip() or None
    if provider != "ollama" and not api_key:
        raise ValueError(f"Set {key_env} in .env")
    return (model_override or os.getenv(model_env, default_model)).strip(), api_key, base_url


def _build_llm(provider: str, model: str, api_key: str | None, base_url: str | None, temperature: float, timeout: int):
    if provider in ("openai", "openrouter", "groq"):
        kwargs: dict[str, Any] = {"model": model, "api_key": api_key, "base_url": base_url, "timeout": timeout, "max_retries": 0, "streaming": True}
        if provider in ("openai", "groq"):
            kwargs["stream_usage"] = True
        if not model.split("/")[-1].lower().startswith(("o1", "o3", "o4", "gpt-5", "gpt-6")):
            kwargs["temperature"] = temperature
        return ChatOpenAI(**kwargs)
    if provider == "gemini":
        return ChatGoogleGenerativeAI(model=model, google_api_key=api_key, temperature=temperature, timeout=timeout, max_retries=0, streaming=True)
    client_kwargs = {"timeout": timeout, **({"headers": {"Authorization": f"Bearer {api_key}"}} if api_key else {})}
    return ChatOllama(model=model, base_url=base_url, temperature=temperature, client_kwargs=client_kwargs)


def _format_transcript(transcript: list[TurnRecord]) -> str:
    return "\n\n".join(
        f"[{i}. {t['speaker'].upper()} — {t['round'].capitalize()} ({t['word_count']}w)]\n{t['text']}"
        for i, t in enumerate(transcript, start=1)
    ) or "(No arguments yet.)"


class DebateAgents:
    def __init__(self) -> None:
        self.provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
        self.model, api_key, base_url = _resolve_provider(self.provider)
        self.supervisor_provider = os.getenv("SUPERVISOR_PROVIDER", "").strip().lower() or self.provider
        sup_override = os.getenv("SUPERVISOR_MODEL", "").strip() or None
        self.supervisor_model, sup_key, sup_url = _resolve_provider(self.supervisor_provider, sup_override)
        timeout = int(os.getenv("REQUEST_TIMEOUT_SECONDS", "60"))
        self.retries = int(os.getenv("MAX_OPERATIONAL_RETRIES", "2"))
        self.debater_llm = _build_llm(self.provider, self.model, api_key, base_url, float(os.getenv("DEBATE_TEMPERATURE", "0.5")), timeout)
        self.supervisor_llm = _build_llm(self.supervisor_provider, self.supervisor_model, sup_key, sup_url, float(os.getenv("MODERATOR_TEMPERATURE", "0.2")), timeout)
        self.reset_usage()

    def reset_usage(self) -> None:
        self.usage = {"llm_calls": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

    def _record_usage(self, message: Any) -> None:
        self.usage["llm_calls"] += 1
        meta = getattr(message, "usage_metadata", None) or {}
        for k in ("input_tokens", "output_tokens", "total_tokens"):
            self.usage[k] += int(meta.get(k, 0) or 0)

    def _retry(self, fn: Callable[[], Any], on_retry: Callable[[str], None] | None = None) -> Any:
        for attempt in range(self.retries + 1):
            try:
                return fn()
            except Exception as exc:
                if attempt == self.retries:
                    raise
                msg = str(exc)
                if getattr(exc, "status_code", None) == 429 or "429" in msg or "rate limit" in msg.lower():
                    m = re.search(r"try again in\s+(\d+(?:\.\d+)?)\s*(ms|s)", msg, flags=re.IGNORECASE)
                    wait = (float(m.group(1)) / (1000 if m.group(2).lower() == "ms" else 1) + 1.5) if m else 5.0 * (attempt + 1)
                    wait = max(1.5, min(30.0, wait))
                    if on_retry:
                        on_retry(f"Rate limit reached; waiting {wait:.0f}s before retrying…")
                    time.sleep(wait)

    def _structured(self, system: str, schema: type, payload: dict, on_retry=None):
        llm = (
            self.supervisor_llm.with_structured_output(schema, method="function_calling", include_raw=True)
            if self.supervisor_provider == "openai"
            else self.supervisor_llm.with_structured_output(schema, include_raw=True)
        )
        err: str | None = None

        def run():
            nonlocal err
            body = {**payload, "validation_error": err} if err else payload
            res = llm.invoke([SystemMessage(content=system), HumanMessage(content=json.dumps(body, ensure_ascii=False))])
            self._record_usage(res.get("raw"))
            try:
                if res.get("parsing_error"):
                    raise res["parsing_error"]
                return schema.model_validate(res["parsed"])
            except Exception as exc:
                err = str(exc)
                raise

        return self._retry(run, on_retry=on_retry)

    def _stream(self, llm: Any, messages: list[Any], on_retry=None) -> str:
        def run() -> str:
            parts: list[str] = []
            usage_msg = None
            for c in llm.stream(messages):
                if getattr(c, "usage_metadata", None):
                    usage_msg = c
                parts.append(extract_chunk_text(c))
            self._record_usage(usage_msg)
            text = "".join(parts).strip()
            if not text:
                raise ValueError("LLM returned an empty response")
            return text

        return self._retry(run, on_retry=on_retry)

    def decide_memory(self, topic: str, total: int, recent_topics: list[str], on_retry=None) -> tuple[MemoryDecision, str | None]:
        try:
            d = self._structured(MODERATOR_MEMORY_PROMPT, MemoryDecision, {"new_topic": topic, "total_stored_debates": total, "recent_stored_topics": recent_topics[:20]}, on_retry)
            if total > 20 or (d.use_memory and not d.search_query.strip()):
                d = d.model_copy(update={"use_memory": True, "search_query": d.search_query.strip() or topic})
            return d, None
        except Exception as exc:
            return MemoryDecision(use_memory=True, search_query=topic, reason="Fallback lookup after decision error."), f"memory_decision fallback ({type(exc).__name__})"

    def generate_turn(self, speaker: str, round_name: str, topic: str, transcript: list[TurnRecord], limit: dict[str, int], hidden_context: str = "", on_retry=None) -> str:
        system = ROUND_PROMPTS[(speaker, round_name)].format(target=limit["target"], min_words=limit["min"], max_words=limit["max"])
        if hidden_context:
            system = f"{system}\n\n{hidden_context}"
        opp = "con" if speaker == "pro" else "pro"
        opp_turns = [t for t in transcript if t["speaker"] == opp]
        reply_hint = f"\n\nDirectly counter {opp.upper()}'s latest {opp_turns[-1]['round']} statement above." if opp_turns else ""
        prompt = f"Topic: {topic}\n\nTranscript:\n{_format_transcript(transcript)}{reply_hint}\n\nDeliver your {round_name} statement ({limit['min']}–{limit['max']} words; target ~{limit['target']})."
        return self._stream(self.debater_llm, [SystemMessage(content=system), HumanMessage(content=prompt)], on_retry)

    def generate_verdict(self, topic: str, transcript: list[TurnRecord], hidden_context: str = "", on_retry=None) -> str:
        system = f"{MODERATOR_VERDICT_PROMPT}\n\n{hidden_context}" if hidden_context else MODERATOR_VERDICT_PROMPT
        return self._stream(self.supervisor_llm, [SystemMessage(content=system), HumanMessage(content=f"Topic: {topic}\n\nFull Transcript:\n{_format_transcript(transcript)}\n\nDeliver your verdict.")], on_retry)

    def extract_memory_summary(self, topic: str, transcript: list[TurnRecord], verdict: str, on_retry=None) -> tuple[DebateMemorySummary, str | None]:
        declared = parse_winner(verdict)
        try:
            s = self._structured(MEMORY_EXTRACTION_PROMPT, DebateMemorySummary, {"topic": topic, "transcript": transcript, "verdict": verdict}, on_retry)
            return s.model_copy(update={"topic": topic.strip(), "winner": declared or s.winner}), None
        except Exception as exc:
            pro = [t["text"][:220].strip() for t in transcript if t["speaker"] == "pro"][:2] or ["Pro supported the topic."]
            con = [t["text"][:220].strip() for t in transcript if t["speaker"] == "con"][:2] or ["Con opposed the topic."]
            return DebateMemorySummary(topic=topic.strip(), pro_points=pro, con_points=con, winner=declared or "Pro", outcome_summary=verdict.strip().splitlines()[-1][:220]), f"memory_extraction fallback ({type(exc).__name__})"
