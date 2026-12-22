# Topic Overview: Build First RAG Application

---

## 1. Retrieval Pipeline
```text
Question ─► Embed ─► Vector Search (Chroma, top-k) ─► Format Context ─► Grounded Prompt ─► LLM ─► Answer + Citations
```
- Reuses Topic 11's persisted Chroma index (`chroma_db`) so documents don't need to be re-embedded on every run.

## 2. Context Injection
- Retrieved chunks are formatted with their metadata (`[source | p.page]`) and placed inside `<context>...</context>` delimiters before the user's question.

## 3. Grounding
- System instructions restrict the LLM to **only** the injected `<context>`.
- If the answer isn't present in the retrieved chunks, the model must respond with `"I don't know based on the provided documents."` instead of hallucinating.

## 4. Citations
- Every retrieved chunk carries `source` and `page` metadata from Topic 10/11.
- The app both instructs the LLM to cite inline `(filename, p.X)` and prints the deduplicated source list alongside the answer.
