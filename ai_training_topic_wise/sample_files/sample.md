# Retrieval-Augmented Generation (RAG) Guide

## Document Loading
Document loaders ingest raw data from PDFs, Markdown files, and web pages into standardized LangChain `Document` objects containing `page_content` and `metadata`.

## Chunking Strategies
Splitting documents into smaller chunks ensures embeddings stay focused and fit within LLM context limits.

### Recursive Character Splitting
`RecursiveCharacterTextSplitter` tries paragraph breaks, then newlines, then spaces before falling back to raw character splits. Choosing `chunk_size` and `chunk_overlap` balances retrieval precision against surrounding context.

### Markdown Header Splitting
`MarkdownHeaderTextSplitter` splits on `#`, `##`, and `###` headings and attaches the header hierarchy to each chunk's metadata, preserving semantic section boundaries.

## Metadata Enrichment
Adding fields such as `source`, `page`, and `chunk_id` enables citation tracking, filtered retrieval, and easier debugging in vector databases.
