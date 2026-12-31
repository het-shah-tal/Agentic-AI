# Topic Overview: Agentic RAG

---

## 1. Agentic RAG Graph (LangGraph)
```text
START ─► decide ─┬─ direct ───► direct_answer ─► END
                 └─ retrieve ─► retrieve (top-20) ─► rerank (top-5) ─► grade_and_compress
                                   ▲                                         │
                                   └────── rewrite (max 2 retries) ◄─ not relevant
                                                                             │ relevant / max retries
                                                                             ▼
                                                                          generate ─► END
```

## 2. Key Techniques
- **Adaptive Routing (`decide`):** Skips retrieval for greetings or simple general questions; only hits the vector store when needed.
- **Reranking (`top-20 -> top-5`):** Vector similarity is fast for recall (`k=20`), while a cross-encoder reranker (**FlashRank**) scores query–chunk pairs together for high precision (`top-5`).
- **Grading & Query Rewriting (Multi-Step Retrieval):** If the top-5 docs don't answer the question, the agent rewrites the query with clearer domain terms and retries (capped at 2 retries).
- **Context Compression:** Extracts only the relevant sentences (preserving `[filename | p.X]` tags) before final generation to cut noise and token usage.
