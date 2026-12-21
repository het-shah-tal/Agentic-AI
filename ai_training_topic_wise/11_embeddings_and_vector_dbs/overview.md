# Topic Overview: Embeddings & Vector Databases

---

## 1. Embeddings & Similarity Search
- **Embeddings:** Convert text chunks into dense numeric vectors so semantically similar text lands close together in vector space.
- **Similarity search:** Embeds the user query and returns the top-$k$ nearest chunks using distance/cosine similarity scores.

## 2. Chroma vs FAISS
| Store | Strength | Persistence |
|---|---|---|
| **Chroma** | Built-in metadata filtering + easy disk persistence (`persist_directory`) | Persisted to local SQLite/Parquet folder |
| **FAISS** | Ultra-fast C++ vector index for in-memory similarity search | In-memory (can also `save_local()` / `load_local()`) |

## 3. Similarity vs MMR (Maximal Marginal Relevance)
- **Similarity (`similarity_search`):** Picks the top-$k$ closest chunks—even if all 3 come from the same paragraph and repeat the same info.
- **MMR (`max_marginal_relevance_search`):** Balances **relevance** to the query with **diversity** across results (`lambda_mult`), reducing redundant chunks.

## 4. Hybrid Search (`EnsembleRetriever`: BM25 + Vector)
- **Dense vectors** excel at semantic meaning (*"remote work rules"* -> *"telecommuting policy"*).
- **BM25 (keyword)** excels at exact terms like error codes (`ERR_VPN_403`), IDs, and product names (`Cisco AnyConnect v5.1`).
- **`EnsembleRetriever`** merges both ranked lists (via Reciprocal Rank Fusion) so neither meaning nor exact keywords get missed.
