"""LLM workers and the bounded web-search loop. No graph routing here."""
import json
from urllib.parse import urlsplit

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch

from prompts import (ANALYST_PROMPT, RESEARCH_PROMPT, SEARCH_PROMPT,
                     SUPERVISOR_PROMPT, WRITER_PROMPT)
from schemas import (Analysis, BlogDraft, ResearchNotes, ReviewBatch, SearchQuery,
                     Source)


def _build_llm(provider: str, model: str, api_key: str | None, base_url: str | None, timeout: int):
    if provider in ("openai", "openrouter", "groq"):
        base_model = model.split("/")[-1].lower()
        temp = None if base_model.startswith(("o1", "o3", "o4", "gpt-5", "gpt-6")) else 0.2
        return ChatOpenAI(
            model=model,
            api_key=api_key,
            base_url=base_url,
            temperature=temp,
            timeout=timeout,
            max_retries=0,
        )
    if provider == "gemini":
        return ChatGoogleGenerativeAI(
            model=model,
            api_key=api_key,
            temperature=0.2,
            request_timeout=timeout,
            retries=0,
        )
    if provider == "ollama":
        client_kwargs = {"timeout": timeout}
        if api_key:
            client_kwargs["headers"] = {"Authorization": f"Bearer {api_key}"}
        return ChatOllama(
            model=model,
            base_url=base_url,
            temperature=0.2,
            client_kwargs=client_kwargs,
        )
    raise ValueError(f"Unsupported LLM provider: {provider}")


class Agents:
    def __init__(self, provider: str, model: str, api_key: str | None = None,
                 base_url: str | None = None, max_search_results=5, max_tool_calls=3,
                 operational_retries=1, timeout=60, target=500, minimum=450,
                 maximum=550, threshold=80, supervisor_provider: str | None = None,
                 supervisor_model: str | None = None, supervisor_api_key: str | None = None,
                 supervisor_base_url: str | None = None):
        self.provider = provider
        self.llm = _build_llm(provider, model, api_key, base_url, timeout)
        self.supervisor_provider = supervisor_provider or provider
        self.supervisor_llm = (
            self.llm
            if self.supervisor_provider == provider and (supervisor_model is None or supervisor_model == model)
            else _build_llm(
                self.supervisor_provider,
                supervisor_model or model,
                supervisor_api_key if supervisor_api_key is not None else api_key,
                supervisor_base_url if supervisor_base_url is not None else base_url,
                timeout,
            )
        )
        self.search = TavilySearch(max_results=max_search_results, include_answer=False,
                                   include_raw_content=False, search_depth="basic")
        self.max_search_results = max_search_results
        self.max_tool_calls = max_tool_calls
        self.operational_retries = operational_retries
        self.limits = {"target": target, "min": minimum, "max": maximum}
        self.threshold = threshold
        self.usage = {"llm_calls": 0, "search_calls": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

    def _record_usage(self, ai):
        self.usage["llm_calls"] += 1
        meta = getattr(ai, "usage_metadata", None) or {}
        self.usage["input_tokens"] += meta.get("input_tokens", 0)
        self.usage["output_tokens"] += meta.get("output_tokens", 0)
        self.usage["total_tokens"] += meta.get("total_tokens", 0)

    def retry(self, action):
        """Operational retry, separate from a quality review."""
        for attempt in range(self.operational_retries + 1):
            try:
                return action()
            except Exception:
                if attempt == self.operational_retries:
                    raise

    def structured(self, system, schema, data, validate=None, llm=None, provider=None):
        # LCEL: prompt | model with structured output
        prompt = ChatPromptTemplate.from_messages([("system", system), ("human", "{data}")])
        active_llm = llm or self.llm
        active_provider = provider or self.provider
        structured_llm = (
            active_llm.with_structured_output(schema, method="function_calling", include_raw=True)
            if active_provider == "openai"
            else active_llm.with_structured_output(schema, include_raw=True)
        )
        chain = prompt | structured_llm
        last_error = None

        def invoke():
            nonlocal last_error
            payload = {**data, "validation_error": last_error} if last_error else data
            response = chain.invoke({"data": json.dumps(payload, ensure_ascii=False)})
            self._record_usage(response.get("raw"))
            try:
                if response.get("parsing_error"):
                    raise response["parsing_error"]
                result = schema.model_validate(response["parsed"])
                if validate:
                    validate(result)
            except ValueError as exc:
                last_error = str(exc)
                raise
            return result.model_dump()
        return self.retry(invoke)

    def researcher(self, topic, previous=None, feedback=""):
        # Native tool calling: model chooses queries; Python controls execution.
        messages = [SystemMessage(content=SEARCH_PROMPT), HumanMessage(content=json.dumps({
            "topic": topic, "previous": previous, "feedback": feedback}))]
        evidence = {s["url"]: s for s in (previous or {}).get("sources", [])}
        calls = 0
        errors = []
        while calls < self.max_tool_calls:
            if self.provider == "openai":
                bound = self.llm.bind_tools(
                    [SearchQuery],
                    tool_choice="required" if calls == 0 else "auto",
                    parallel_tool_calls=False,
                )
            elif self.provider in ("openrouter", "groq"):
                bound = self.llm.bind_tools([SearchQuery], tool_choice="auto")
            else:
                bound = self.llm.bind_tools(
                    [SearchQuery],
                    tool_choice="any" if calls == 0 else "auto",
                )
            ai = self.retry(lambda: bound.invoke(messages))
            self._record_usage(ai)
            if not ai.tool_calls:
                break
            messages.append(ai)
            for call in ai.tool_calls:
                snippets = []
                if calls >= self.max_tool_calls:
                    message = "Search budget exhausted."
                else:
                    calls += 1  # Failed searches also consume the tool budget.
                    try:
                        if call["name"] != "SearchQuery":
                            raise ValueError("Unexpected tool")
                        query = SearchQuery.model_validate(call["args"]).query
                        self.usage["search_calls"] += 1
                        raw = self.search.invoke({"query": query})
                        if isinstance(raw, str):
                            raw = json.loads(raw)
                        for row in raw["results"][:self.max_search_results]:
                            url = row.get("url", "")
                            parsed = urlsplit(url)
                            if parsed.scheme not in ("http", "https") or not parsed.netloc:
                                continue
                            source = Source(title=row.get("title") or url, url=url,
                                            content=(row.get("content") or "")[:700])
                            if not source.content.strip():
                                continue
                            evidence[url] = source.model_dump()
                            snippets.append(source.model_dump())
                        message = json.dumps(snippets)
                    except Exception as exc:
                        errors.append(type(exc).__name__)
                        message = "Search failed; try a different query if budget remains."
                messages.append(ToolMessage(content=message, tool_call_id=call["id"]))
        if not evidence:
            raise ValueError("No usable Tavily evidence")

        def validate(notes):
            if any(f.source_url not in evidence for f in notes.key_facts):
                raise ValueError("Research cited a URL absent from actual search results")
        notes = self.structured(RESEARCH_PROMPT, ResearchNotes, {
            "topic": topic, "evidence": list(evidence.values()), "previous": previous,
            "feedback": feedback, "search_errors": errors}, validate)
        return {"notes": notes, "sources": list(evidence.values()), "tool_calls": calls,
                "search_errors": errors}

    @staticmethod
    def _compact_research(research: dict) -> dict:
        return {
            "notes": research["notes"],
            "sources": [{"title": s["title"], "url": s["url"]} for s in research["sources"]],
        }

    def analyst(self, topic, research, previous=None, feedback=""):
        allowed = {s["url"] for s in research["sources"]}

        def validate(result):
            if any(url not in allowed for section in result.outline for url in section.source_urls):
                raise ValueError("Outline cites an unknown URL")
        return self.structured(ANALYST_PROMPT, Analysis, {
            "topic": topic, "research": self._compact_research(research), "previous": previous,
            "feedback": feedback, "word_limits": self.limits}, validate)

    def writer(self, topic, research, analysis, previous=None, feedback=""):
        allowed = {s["url"] for s in research["sources"]}

        def validate(draft):
            invented = sorted(draft.linked_urls - allowed)
            if invented:
                raise ValueError(f"Blog contains invented or unknown reference URLs: {invented}")
            linked_not_in_sources = sorted(draft.linked_urls - set(draft.sources_used))
            sources_not_linked = sorted(set(draft.sources_used) - draft.linked_urls)
            if linked_not_in_sources or sources_not_linked:
                raise ValueError(
                    "Blog contains missing or inconsistent reference URLs "
                    f"(linked_not_in_sources_used={linked_not_in_sources}, "
                    f"sources_used_not_linked_in_content={sources_not_linked})"
                )
        return self.structured(WRITER_PROMPT, BlogDraft, {
            "topic": topic, "research": self._compact_research(research), "analysis": analysis,
            "previous": previous, "feedback": feedback, "word_limits": self.limits}, validate)

    def supervisor(self, topic, artifacts, stages):
        checks = {}
        if "analysis" in artifacts:
            n = sum(s["target_words"] for s in artifacts["analysis"]["outline"])
            checks["analysis"] = n
        if "writing" in artifacts:
            checks["writing"] = BlogDraft.model_validate(artifacts["writing"]).word_count

        def validate(batch):
            names = [r.stage for r in batch.reviews]
            if sorted(names) != sorted(stages):
                raise ValueError("Supervisor did not review exactly the requested stages")
        compact_artifacts = {
            k: (self._compact_research(v) if k == "research" else v)
            for k, v in artifacts.items()
        }
        batch = self.structured(SUPERVISOR_PROMPT, ReviewBatch, {
            "topic": topic, "stages": stages, "artifacts": compact_artifacts,
            "word_limits": self.limits, "approval_threshold": self.threshold,
            "python_word_counts": checks}, validate,
            llm=self.supervisor_llm, provider=self.supervisor_provider)
        result = {}
        for review in batch["reviews"]:
            stage = review["stage"]
            n = checks.get(stage)
            if n is not None and not self.limits["min"] <= n <= self.limits["max"]:
                issue = f"Word count {n} is outside {self.limits['min']}–{self.limits['max']}."
                review["blocking_issues"].append(issue)
            review["approved"] = (review["approved"] and review["score"] >= self.threshold
                                  and not review["blocking_issues"])
            if not review["approved"]:
                review["feedback"] = "; ".join(filter(None, [review["feedback"],
                    *review["blocking_issues"], "Improve quality against the rubric."]))
            result[stage] = review
        return result
