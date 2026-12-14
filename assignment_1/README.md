# Assignment 1 — Supervised Multi-Agent Blog Generator

A six-module Python project using LangGraph, LangChain, and Tavily. The initial Researcher → Analyst → Writer sequence runs without quality reviews, then the Supervisor evaluates all three outputs together (deferred review) and resolves any rejected stage within the configured review budget.

## Setup (Windows PowerShell, Python 3.11+)

From the workspace root:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.sample .env
```

Edit `.env` at the workspace root (do not commit `.env`) and set:
- `TAVILY_API_KEY` (required for web research)
- `LLM_PROVIDER` (`openai`, `openrouter`, `gemini`, `ollama`, or `groq`) and its corresponding API key / model
- Optional: `SUPERVISOR_PROVIDER` and `SUPERVISOR_MODEL` to run the Supervisor on a different provider/model than the worker agents
- Optional: `LANGSMITH_TRACING=yes`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`, and `LANGSMITH_ENDPOINT` for LangSmith tracing

## Running

Run the default topic:

```powershell
.\venv\Scripts\python.exe assignment_1\main.py
```

Or specify a custom topic:

```powershell
.\venv\Scripts\python.exe assignment_1\main.py "When to use a multi-agent workflow"
```

## Outputs

Each run creates a dedicated folder at `assignment_1/outputs/<YYYYMMDD_HHMMSS>_<id>/`:

- **On success:**
  - `blog.md` — Final Markdown blog (`# Title` + body)
  - `quality_report.json` — Run status, provider/model metadata, word count, selected attempts, review counts, LLM/search call & token usage, per-attempt review scores/feedback, and workflow notes
  - `output_agent.json` — Selected attempt numbers, final selected outputs, and all stage attempts/retries (`research`, `analysis`, `writing`)
- **On failure:**
  - `error.json` — `status`, `error_type`, `status_code`, sanitized `error` message, and `provider_error` (when returned by the API)
  - `output_agent.json` — Any stage attempts completed before the failure

## Files

| File | Responsibility |
|---|---|
| `config.py` | Loads and validates `.env` settings for LLM/Supervisor providers, Tavily, limits, and LangSmith |
| `schemas.py` | Pydantic request, worker output, and Supervisor contracts; shared `BlogState` |
| `prompts.py` | Role-specific system prompts and fixed scoring rubrics |
| `agents.py` | Multi-provider LLM builder (`openai`, `openrouter`, `gemini`, `ollama`, `groq`), structured-output chains with validation-error retry feedback, bounded Tavily tool loop, and token/call usage tracking |
| `workflow.py` | LangGraph nodes, conditional routing, candidate history, dependency-aware resolution, and `output_agent.json` persistence |
| `main.py` | CLI entry point, per-run output directory setup, `blog.md` / `quality_report.json` / `error.json` output |

## Review rules

```mermaid
flowchart TD
    S([START]) --> R[Researcher]
    R --> A[Analyst]
    A --> W[Writer]
    W --> V[Supervisor reviews all three]
    V -->|All approved| F[Finalize]
    V -->|Any rejected| RR[Resolve research]
    RR --> RA[Resolve analysis]
    RA --> RW[Resolve writing]
    RW --> F
    F --> E([END])
```

- Default: two **scored reviews** per agent (`MAX_REVIEW_ATTEMPTS=2`), including the initial batched review and at most one revision review. Operational retries (`MAX_OPERATIONAL_RETRIES`) are separate.
- Approved candidates are preferred; otherwise the highest-scoring compatible candidate is selected (ties favor the earlier attempt).
- If selected research changes, analysis and writing are rebuilt; if selected analysis changes, writing is rebuilt.
- If a downstream operational failure leaves no compatible reviewed candidate, the initial coherent reviewed chain is restored and marked `best_effort`.
- All selected stages approved: `approved`. Any quality fallback: `best_effort`. Unrecovered operational failure: `failed`.
- Python deterministically checks source URL membership, body word count (`MIN_WORD_COUNT`–`MAX_WORD_COUNT`), and outline word allocation. `MAX_TOOL_CALLS_PER_ATTEMPT` caps Tavily tool invocations per research attempt.

Official implementation references: [LangGraph Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api), [Tavily integration](https://docs.langchain.com/oss/python/integrations/tools/tavily_search).
