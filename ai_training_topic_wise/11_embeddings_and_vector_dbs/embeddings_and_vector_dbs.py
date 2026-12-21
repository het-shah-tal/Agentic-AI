"""Embeddings & Vector Databases (KISS Hands-On).

Covers:
1. Embedding Topic 10 chunks into Chroma (persisted to disk) AND FAISS
2. Running 5 test queries with top-3 chunks (score + source/page)
3. Comparing Similarity search vs MMR for 1 query
4. Bonus: Hybrid search (BM25 + Vector via EnsembleRetriever) for a keyword-heavy query
"""

import hashlib
import sys
from pathlib import Path

from langchain_chroma import Chroma
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

ROOT_DIR = Path(__file__).resolve().parents[2]
TOPIC_10_DIR = Path(__file__).resolve().parents[1] / "10_document_loaders_and_splitters"
DB_DIR = ROOT_DIR / "database"
CHROMA_DIR = DB_DIR / "chroma_db"
FAISS_DIR = DB_DIR / "faiss_index"

sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(TOPIC_10_DIR))
from document_loaders_and_splitters import enrich_metadata, load_documents
from llm import get_embeddings


def load_topic10_chunks() -> list[Document]:
    """Load Topic 10 documents and split with the 500/50 RAG config."""
    pdf_docs, md_doc = load_documents()
    chunks = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50).split_documents(
        pdf_docs + [md_doc]
    )
    # Add one keyword-heavy IT support chunk for the hybrid search bonus demo
    chunks.append(
        Document(
            page_content="Troubleshooting ERR_VPN_403 on Cisco AnyConnect v5.1: reset MFA token and reconnect.",
            metadata={"source": "it_runbook.md", "page": 1},
        )
    )
    return enrich_metadata(chunks, "rag_500_50")


def print_scored_results(label: str, results: list[tuple[Document, float]]) -> None:
    print(f"  [{label}]")
    for rank, (doc, score) in enumerate(results, start=1):
        src = doc.metadata.get("source")
        page = doc.metadata.get("page")
        snippet = doc.page_content
        # snippet = doc.page_content.replace("\n", " ")[:75]
        print(f"    {rank}. score={score:.4f} | {src} (p.{page}) | {snippet}...")


def _doc_id(chunk: Document) -> str:
    src = chunk.metadata.get("source", "")
    page = chunk.metadata.get("page", "")
    return hashlib.sha256(f"{src}:{page}:{chunk.page_content}".encode("utf-8")).hexdigest()[:16]


def run_demo() -> None:
    chunks = load_topic10_chunks()
    embeddings = get_embeddings()
    print(f"Loaded {len(chunks)} chunks. Embedding model: {type(embeddings).__name__}")

    # 1. Load existing Chroma & FAISS and embed only newly added chunks
    DB_DIR.mkdir(parents=True, exist_ok=True)
    chunk_ids = [_doc_id(c) for c in chunks]
    if (CHROMA_DIR / "chroma.sqlite3").exists():
        chroma_db = Chroma(persist_directory=str(CHROMA_DIR), embedding_function=embeddings)
        existing_ids = set(chroma_db.get(include=[])["ids"])
        new_items = [(c, cid) for c, cid in zip(chunks, chunk_ids) if cid not in existing_ids]
        if new_items:
            chroma_db.add_documents([c for c, _ in new_items], ids=[cid for _, cid in new_items])
        print(f"Loaded Chroma DB ({len(new_items)} new chunks embedded): {CHROMA_DIR}")
    else:
        chroma_db = Chroma.from_documents(
            chunks, embeddings, ids=chunk_ids, persist_directory=str(CHROMA_DIR)
        )
        print(f"Persisted Chroma DB ({len(chunks)} chunks embedded): {CHROMA_DIR}")

    if (FAISS_DIR / "index.faiss").exists():
        faiss_db = FAISS.load_local(str(FAISS_DIR), embeddings, allow_dangerous_deserialization=True)
        existing_ids = set(faiss_db.index_to_docstore_id.values())
        new_items = [(c, cid) for c, cid in zip(chunks, chunk_ids) if cid not in existing_ids]
        if new_items:
            faiss_db.add_documents([c for c, _ in new_items], ids=[cid for _, cid in new_items])
            faiss_db.save_local(str(FAISS_DIR))
        print(f"Loaded FAISS index ({len(new_items)} new chunks embedded): {FAISS_DIR}\n")
    else:
        faiss_db = FAISS.from_documents(chunks, embeddings, ids=chunk_ids)
        faiss_db.save_local(str(FAISS_DIR))
        print(f"Persisted FAISS index ({len(chunks)} chunks embedded): {FAISS_DIR}\n")

    # 2. Run 5 test queries, show top-3 chunks with scores + source/page
    queries = [
        "Who is eligible for work from home?",
        "What are the core working hours and availability rules?",
        "How does equipment or internet reimbursement work?",
        "How does RecursiveCharacterTextSplitter split text?",
        "Why add source and page metadata to chunks?",
    ]
    print("=== 5 Test Queries (Top-3 from Chroma & FAISS) ===")
    for q in queries:
        print(f"\nQuery: {q}")
        print_scored_results("Chroma", chroma_db.similarity_search_with_score(q, k=3))
        print_scored_results("FAISS", faiss_db.similarity_search_with_score(q, k=3))

    # 3. Compare similarity vs MMR for 1 query
    mmr_query = "work from home policy guidelines"
    print(f"\n=== Similarity vs MMR ({mmr_query!r}) ===")
    sim_docs = chroma_db.similarity_search(mmr_query, k=3)
    mmr_docs = chroma_db.max_marginal_relevance_search(mmr_query, k=3, fetch_k=10, lambda_mult=0.5)
    print("  Similarity:", [(d.metadata["chunk_id"], d.metadata["source"], f"p.{d.metadata['page']}", "Data:", d.page_content) for d in sim_docs])
    print("  MMR       :", [(d.metadata["chunk_id"], d.metadata["source"], f"p.{d.metadata['page']}", "Data:", d.page_content) for d in mmr_docs])

    # 4. Bonus: BM25 + Vector (EnsembleRetriever) hybrid search for a keyword-heavy query
    keyword_query = "ERR_VPN_403 Cisco AnyConnect v5.1"
    bm25 = BM25Retriever.from_documents(chunks, k=3)
    vector = chroma_db.as_retriever(search_kwargs={"k": 3})
    hybrid = EnsembleRetriever(retrievers=[bm25, vector], weights=[0.5, 0.5])

    print(f"\n=== Bonus: Hybrid Search ({keyword_query!r}) ===")
    for rank, doc in enumerate(hybrid.invoke(keyword_query)[:3], start=1):
        print(f"  {rank}. {doc.metadata['source']} (p.{doc.metadata['page']}) | {doc.page_content[:80]}")


if __name__ == "__main__":
    run_demo()
