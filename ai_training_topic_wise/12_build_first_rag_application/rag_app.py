"""Build First RAG Application

Covers:
1. Retrieval pipeline over Topic 11's persisted Chroma index
2. Context injection with source/page metadata
3. Grounding ("I don't know" when not in docs)
4. Citations (file name + page)
"""

import argparse
import sys
from pathlib import Path

from chromadb.errors import InvalidArgumentError
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

ROOT_DIR = Path(__file__).resolve().parents[2]
TOPIC_11_DIR = Path(__file__).resolve().parents[1] / "11_embeddings_and_vector_dbs"
CHROMA_DIR = TOPIC_11_DIR / "chroma_db"

sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(TOPIC_11_DIR))
from embeddings_and_vector_dbs import load_topic10_chunks
from llm import get_embeddings, get_llm

RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strictly grounded Q&A assistant.\n"
            "Rules:\n"
            "1. Answer ONLY using the provided <context>.\n"
            "2. Cite sources inline as (filename, p.X) using the metadata in <context>.\n"
            "3. If the answer is not in <context>, reply exactly: "
            "\"I don't know based on the provided documents.\"",
        ),
        ("human", "<context>\n{context}\n</context>\n\nQuestion: {question}"),
    ]
)

DEMO_QUESTIONS = [
    "What happens if an employee needs equipment or internet support?",
    "What does RecursiveCharacterTextSplitter do?",
    "How do you fix ERR_VPN_403 on Cisco AnyConnect?",
    "What is the company's stock price today?",  # Out-of-scope question
]


def load_vectorstore() -> Chroma:
    """Load Topic 11's Chroma index, rebuilding if missing or embedding dimensions changed."""
    embeddings = get_embeddings()
    if CHROMA_DIR.exists() and any(CHROMA_DIR.iterdir()):
        db = Chroma(persist_directory=str(CHROMA_DIR), embedding_function=embeddings)
        try:
            db.similarity_search("dimension check", k=1)
            return db
        except InvalidArgumentError:
            print("Embedding dimension mismatch in chroma_db; rebuilding index...")
            db.delete_collection()
    return Chroma.from_documents(
        load_topic10_chunks(), embeddings, persist_directory=str(CHROMA_DIR)
    )


def format_context(docs: list[Document]) -> str:
    """Inject source and page metadata into each retrieved chunk."""
    blocks = []
    for doc in docs:
        src = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        blocks.append(f"[{src} | p.{page}]\n{doc.page_content}")
    return "\n\n".join(blocks)


def ask_rag(db: Chroma, question: str, k: int = 3) -> tuple[str, list[str]]:
    """Retrieve top-k chunks, inject context, and return grounded answer + citations."""
    docs = db.similarity_search(question, k=k)
    chain = RAG_PROMPT | get_llm() | StrOutputParser()
    answer = chain.invoke({"context": format_context(docs), "question": question})
    citations = [
        f"{d.metadata.get('source', 'unknown')} (p.{d.metadata.get('page', '?')}) | {d.page_content.replace(chr(10), ' ')[:50]!r}"
        for d in docs
    ]
    return answer, citations


def main() -> None:
    parser = argparse.ArgumentParser(description="Simple grounded RAG CLI over Topic 11 index.")
    parser.add_argument("--demo", action="store_true", help="Run 5 built-in Q&A examples.")
    args = parser.parse_args()

    db = load_vectorstore()

    if args.demo:
        for idx, q in enumerate(DEMO_QUESTIONS, start=1):
            answer, citations = ask_rag(db, q)
            print(f"\nQ{idx}: {q}\nA{idx}: {answer}\nSources: {', '.join(dict.fromkeys(citations))}")
        return

    print("RAG Q&A CLI ready (type 'exit' to quit).")
    while True:
        q = input("\nQuestion: ").strip()
        if not q or q.lower() in {"exit", "quit"}:
            break
        answer, citations = ask_rag(db, q)
        print(f"Answer: {answer}")
        print(f"Sources: {', '.join(dict.fromkeys(citations))}")


if __name__ == "__main__":
    main()
