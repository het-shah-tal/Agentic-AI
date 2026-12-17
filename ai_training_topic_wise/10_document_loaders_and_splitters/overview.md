# Topic Overview: Document Loaders & Splitters

---

## 1. Document Loaders
Loaders turn raw sources into LangChain `Document(page_content=..., metadata=...)` objects:

- **PDF:** `PyPDFLoader` (`langchain_community`) reads page-by-page with 0-based `page` metadata. **Alternate (modern):** `PyMuPDF4LLMLoader` (`langchain_pymupdf4llm`) since `langchain_community` is deprecated.
- **Markdown:** `Document(page_content=Path.read_text(...))` for zero-dependency loading, or `UnstructuredMarkdownLoader` (`langchain_community`) / `TextLoader` for loader-based ingestion.
- **Web Pages:** `WebBaseLoader` (`langchain_community`) fetches URLs and extracts text from HTML.

## 2. Recursive Chunking (`RecursiveCharacterTextSplitter`)
- Splits hierarchically (`\n\n` → `\n` → `" "` → `""`) to keep paragraphs and sentences intact.
- `chunk_size` caps max characters; `chunk_overlap` repeats boundary text to preserve context.

## 3. Chunking Strategies Compared
| Config | Behavior | Trade-off |
|---|---|---|
| **500 / 50** | Smaller, focused chunks | High retrieval precision; less surrounding context |
| **1000 / 200** | Larger chunks with wider overlap | More context; can dilute similarity scores |
| **Markdown-Header** | Splits on `#`, `##`, `###` into metadata | Preserves structure; pair with size cap for long sections |

## 4. Metadata Enrichment
- Attaching `source`, 1-based `page`, and `chunk_id` enables citations, metadata filtering, and debugging.

## 5. Which Config to Pick for RAG (5-Line Note)
1. Pick **500/50 recursive** (paired with **Markdown-header splitting** for `.md` docs).
2. 500-char chunks keep embeddings focused on a single idea, improving retrieval precision.
3. A 50-char overlap preserves sentence continuity across boundaries without bloating index size.
4. 1000/200 adds more context per chunk, but can dilute similarity scores on specific queries.
5. Enriching `source`, `page`, and `chunk_id` metadata makes citations and filtering reliable.
