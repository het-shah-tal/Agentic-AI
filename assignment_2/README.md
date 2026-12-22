# Assignment 2 — Real-Time Multi-Agent Debate Chatbot with Memory

A compact Python CLI chatbot built with **LangGraph**, **LangChain**, and **ChromaDB**. A **Moderator** agent runs a structured Opening → Rebuttal → Closing → Verdict debate between **Pro** and **Con** agents, streams status lines and tokens live, declares a winner, and stores summaries in ChromaDB so related future debates evolve instead of repeating arguments.

Reuses **Assignment 1** (supervisor graph, `.env` providers, per-run artifacts), **Topic 11** (ChromaDB + `llm.py` `get_embeddings()`), and **Topic 13** (`InMemorySaver` + `thread_id`).

## Setup & Run

Uses the workspace `venv` and root `.env` (no `TAVILY_API_KEY` needed):
- `LLM_PROVIDER` (and its key/model) for Pro & Con
- Optional: `SUPERVISOR_PROVIDER` / `SUPERVISOR_MODEL` for Moderator (defaults to `LLM_PROVIDER`; note `meta/muse-ember-1.1:free` on OpenRouter currently returns 404 — set a working model in `.env` or leave both blank)
- Optional: `EMBEDDING_PROVIDER` (defaults to `LLM_PROVIDER`)

```powershell
# Interactive chatbot (/memory, /clear, exit)
.\venv\Scripts\python.exe assignment_2\main.py

# Single-topic two-debate memory demo
.\venv\Scripts\python.exe assignment_2\main.py "Should AI be used in hiring?"
.\venv\Scripts\python.exe assignment_2\main.py "Should AI replace recruiters?"
```

## Flow

```mermaid
flowchart TD
    S([START]) --> M[moderator]
    M -->|"use_memory=True"| RM[retrieve_memory]
    RM --> M
    M -->|"opening / rebuttal / closing"| P[pro]
    M -->|"opening / rebuttal / closing"| C[con]
    P --> M
    C --> M
    M -->|"6 turns done"| V[verdict]
    V --> SM[save_memory]
    SM --> E([END])
```

- **Opening:** Pro (~200w) → Con (~200w)
- **Rebuttal:** Pro (~100w) → Con (~100w), directly countering opponent's claims
- **Closing:** Pro (~50–100w) → Con (~50–100w)
- **Verdict:** Moderator summary, `/40` rubric table, winner (`Pro`/`Con`), justification → saved to `database/debate_chroma_db`

## Files

| File | Responsibility |
|---|---|
| `schemas.py` | Pydantic contracts, `DebateState`, `WORD_LIMITS`, `TURN_SCHEDULE` |
| `prompts.py` | Moderator, Pro, Con, and memory extraction prompts |
| `memory.py` | Persistent ChromaDB store (`hnsw:space=cosine`) and hidden-context formatter |
| `agents.py` | Multi-provider streaming LLMs, 429 retry backoff, memory decision/extraction |
| `workflow.py` | LangGraph supervisor loop, `InMemorySaver`, `get_stream_writer()`, v2 streaming |
| `main.py` | Minimal CLI chatbot saving `debate.md` and `report.json` under `outputs/` |

## Self-Check

- **How does the Moderator decide whose turn it is?** Every turn returns to `moderator`. Before Turn 1 it checks whether to route to `retrieve_memory`; then it indexes `len(state["transcript"])` into `TURN_SCHEDULE` (or `"verdict"` after 6 turns) and routes via `add_conditional_edges`.
- **How do you stop agents repeating past arguments?** `save_memory` persists key Pro/Con points and the outcome in ChromaDB. Related future debates retrieve them into Pro/Con system prompts as hidden context forbidding both repetition and explicit meta-references.
- **Which stream mode gives tokens vs. node updates?** `stream_mode=["updates", "messages", "custom"], version="v2"`: `messages` streams tokens (filtered to `pro`, `con`, `verdict`), `updates` emits `{node: state_delta}` after each node, and `custom` pushes status lines via `get_stream_writer()`.
