"""Document Loaders & Splitters (KISS Hands-On).

Covers:
- Loading 1 PDF (PyPDFLoader) + 1 Markdown file
- Splitting with 3 configs: 500/50, 1000/200, and MarkdownHeaderTextSplitter
- Metadata enrichment: source, page, chunk_id
- Printing chunk count + average chunk length per config
"""

from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from langchain_pymupdf4llm import PyMuPDF4LLMLoader

DATA_DIR = Path(__file__).resolve().parent.parent / "sample_files"
PDF_PATH = DATA_DIR / "work_from_home_policy_clean.pdf"
MD_PATH = DATA_DIR / "sample.md"

RAG_NOTE = """RAG Config Pick (5-line note):
1. I pick the 500/50 recursive config (paired with Markdown-header splitting for .md docs).
2. 500-char chunks keep embeddings focused on a single idea, improving retrieval precision.
3. A 50-char overlap preserves sentence continuity across boundaries without bloating index size.
4. 1000/200 adds more context per chunk, but can dilute similarity scores on specific queries.
5. Enriching source, page, and chunk_id metadata makes citations and filtering reliable."""


def load_documents() -> tuple[list[Document], Document]:
    """Load the sample PDF (page by page) and Markdown file."""
    
    loader = PyMuPDF4LLMLoader(str(PDF_PATH))
    pdf_docs = loader.load()
    """
    Another method: 
    from langchain_community.document_loaders import UnstructuredMarkdownLoader
    loader = UnstructuredMarkdownLoader(MD_PATH)
    documents = loader.load()
    """
    md_doc = Document(
        page_content=MD_PATH.read_text(encoding="utf-8"),
        metadata={"source": MD_PATH.name, "page": 1},
    )
    return pdf_docs, md_doc


def enrich_metadata(chunks: list[Document], config_name: str) -> list[Document]:
    """Ensure every chunk has source, 1-based page, and unique chunk_id metadata."""
    for idx, chunk in enumerate(chunks, start=1):
        raw_source = str(chunk.metadata.get("source", MD_PATH.name))
        chunk.metadata["source"] = Path(raw_source).name
        raw_page = chunk.metadata.get("page", 0)
        # PyPDFLoader uses 0-based page numbers; normalize to 1-based
        chunk.metadata["page"] = int(raw_page) + 1 if raw_source.endswith(".pdf") else int(raw_page)
        chunk.metadata["chunk_id"] = f"{config_name}_{idx}"
    return chunks


def split_markdown_header_config(pdf_docs: list[Document], md_doc: Document) -> list[Document]:
    """Split Markdown by headers (#, ##, ###) and PDF with 500/50 recursive splitter."""
    md_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")]
    )
    md_chunks = md_splitter.split_text(md_doc.page_content)
    for chunk in md_chunks:
        chunk.metadata.update({"source": md_doc.metadata["source"], "page": 1})

    pdf_chunks = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50).split_documents(
        pdf_docs
    )
    return md_chunks + pdf_chunks


def get_chunks_with_metadata(chunks: list[Document]) -> list[dict]:
    """Return each chunk's page_content together with its metadata."""
    return [
        {"page_content": chunk.page_content, "metadata": dict(chunk.metadata)}
        for chunk in chunks[:5]
    ]


def summarize(name: str, chunks: list[Document]) -> None:
    """Print chunk count, average length, and sample metadata."""
    avg_len = sum(len(c.page_content) for c in chunks) / len(chunks) if chunks else 0.0
    print(f"[{name}] chunks={len(chunks)} | avg_len={avg_len:.1f} chars")
    if chunks:
        print(f"  sample metadata: {chunks[0].metadata}")


if __name__ == "__main__":
    pdf_docs, md_doc = load_documents()
    all_docs = pdf_docs + [md_doc]

    configs = {
        "recursive_500_50": RecursiveCharacterTextSplitter(
            chunk_size=500, chunk_overlap=50
        ).split_documents(all_docs),
        "recursive_1000_200": RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=200
        ).split_documents(all_docs),
        "markdown_header": split_markdown_header_config(pdf_docs, md_doc),
    }

    for name, chunks in configs.items():
        enriched = enrich_metadata(chunks, name)
        summarize(name, enriched)

    print(f"\n{RAG_NOTE}")
