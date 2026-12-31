"""Agentic RAG Demo (LangGraph Upgrade over Topic 12).

Covers:
1. LangGraph StateGraph: decide (retrieve vs direct) -> retrieve (top-20) -> rerank (top-5) -> grade & compress -> rewrite (max 2 retries) -> generate
2. Reranking with FlashRank (with offline lexical fallback)
3. Query rewriting + multi-step retrieval loop (max 2 retries)
4. Context compression + grounded citations
5. Before vs After comparison against naive Topic 12 single-shot RAG
"""

import logging
import sys
from pathlib import Path
from typing import Literal, TypedDict

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpx2").setLevel(logging.WARNING)

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parents[2]
TOPIC_11_DIR = Path(__file__).resolve().parents[1] / "11_embeddings_and_vector_dbs"
TOPIC_12_DIR = Path(__file__).resolve().parents[1] / "12_build_first_rag_application"

for p in (ROOT_DIR, TOPIC_11_DIR, TOPIC_12_DIR):
    sys.path.insert(0, str(p))

from llm import get_llm
from rag_app import ask_rag, load_vectorstore


class RouteDecision(BaseModel):
    route: Literal["retrieve", "direct"] = Field(
        description="Use 'retrieve' for policy, RAG, chunking, or IT questions; 'direct' for greetings or general math/trivia."
    )


class GradeAndCompress(BaseModel):
    relevant: bool = Field(description="True if retrieved docs help answer the question.")
    compressed_context: str = Field(
        description="Only the key facts needed to answer, keeping [filename | p.X] citations."
    )


class RAGState(TypedDict):
    question: str
    search_query: str
    route: str
    docs: list[Document]
    compressed_context: str
    relevant: bool
    retries: int
    answer: str
    citations: list[str]


llm = get_llm()
db = load_vectorstore()
_ranker = None


def _get_ranker():
    global _ranker
    if _ranker is None:
        from flashrank import Ranker

        _ranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2")
    return _ranker


def decide_node(state: RAGState) -> dict:
    """Agent decides whether to retrieve from vector DB or answer directly."""
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Route the user query: 'retrieve' if it may relate to company WFH policy, "
                "IT runbooks/VPN, or LangChain/RAG docs; otherwise 'direct'.",
            ),
            ("human", "{question}"),
        ]
    )
    decision = (prompt | llm.with_structured_output(RouteDecision)).invoke(
        {"question": state["question"]}
    )
    print(f"  [decide] route={decision.route}")
    return {"route": decision.route, "search_query": state["question"], "retries": 0}


def direct_answer_node(state: RAGState) -> dict:
    """Answer directly without retrieval."""
    ans = (ChatPromptTemplate.from_template("{question}") | llm | StrOutputParser()).invoke(
        {"question": state["question"]}
    )
    return {"answer": ans, "citations": []}


def retrieve_node(state: RAGState) -> dict:
    """Retrieve top-20 candidate chunks for reranking."""
    query = state["search_query"]
    total = db._collection.count()
    k = min(20, total) if total else 5
    docs = db.similarity_search(query, k=k)
    print(f"  [retrieve] query={query!r} -> fetched {len(docs)} docs")
    return {"docs": docs}


def rerank_node(state: RAGState) -> dict:
    """Rerank top-20 candidates down to top-5 using FlashRank (with lexical fallback)."""
    docs = state["docs"]
    query = state["search_query"]
    try:
        from flashrank import RerankRequest

        passages = [{"id": i, "text": d.page_content} for i, d in enumerate(docs)]
        ranked = _get_ranker().rerank(RerankRequest(query=query, passages=passages))
        top_docs = [docs[item["id"]] for item in ranked[:5]]
        method = "FlashRank"
    except Exception:
        # Offline fallback if FlashRank model cannot be downloaded
        q_words = set(query.lower().split())
        scored = sorted(
            docs,
            key=lambda d: len(q_words & set(d.page_content.lower().split())),
            reverse=True,
        )
        top_docs = scored[:5]
        method = "lexical-fallback"

    print(f"  [rerank:{method}] kept top {len(top_docs)} docs")
    return {"docs": top_docs}


def grade_and_compress_node(state: RAGState) -> dict:
    """Grade relevance of top-5 docs and compress context down to relevant facts."""
    formatted = "\n\n".join(
        f"[{d.metadata.get('source', 'unknown')} | p.{d.metadata.get('page', '?')}]\n{d.page_content}"
        for d in state["docs"]
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Check if the documents contain evidence to answer the question. "
                "If yes, set relevant=true and extract ONLY the relevant sentences with their "
                "[filename | p.X] tags (context compression). If not, set relevant=false and compressed_context=''.",
            ),
            ("human", "Question: {question}\n\nDocuments:\n{docs}"),
        ]
    )
    result = (prompt | llm.with_structured_output(GradeAndCompress)).invoke(
        {"question": state["question"], "docs": formatted}
    )
    print(f"  [grade] relevant={result.relevant} (retries={state['retries']})")
    citations = [
        f"{d.metadata.get('source', 'unknown')} (p.{d.metadata.get('page', '?')})"
        for d in state["docs"]
    ]
    return {
        "relevant": result.relevant,
        "compressed_context": result.compressed_context,
        "citations": citations if result.relevant else [],
    }


def rewrite_node(state: RAGState) -> dict:
    """Rewrite query for better retrieval on the next step."""
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Rewrite this search query with clearer keywords/synonyms for vector search "
                "over WFH policies, IT VPN runbooks, and RAG docs. Return ONLY the new query.",
            ),
            ("human", "Original: {question}\nPrevious query: {search_query}"),
        ]
    )
    new_query = (prompt | llm | StrOutputParser()).invoke(
        {"question": state["question"], "search_query": state["search_query"]}
    ).strip()
    next_retry = state["retries"] + 1
    print(f"  [rewrite #{next_retry}] {new_query!r}")
    return {"search_query": new_query, "retries": next_retry}


def generate_node(state: RAGState) -> dict:
    """Generate final grounded answer with inline citations."""
    if not state.get("relevant") or not state.get("compressed_context"):
        return {
            "answer": "I don't know based on the provided documents.",
            "citations": [],
        }

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Answer ONLY from <context>. Cite sources inline as (filename, p.X).",
            ),
            ("human", "<context>\n{context}\n</context>\n\nQuestion: {question}"),
        ]
    )
    answer = (prompt | llm | StrOutputParser()).invoke(
        {"context": state["compressed_context"], "question": state["question"]}
    )
    return {"answer": answer}


def route_after_decide(state: RAGState) -> str:
    return "retrieve" if state["route"] == "retrieve" else "direct_answer"


def route_after_grade(state: RAGState) -> str:
    if state["relevant"] or state["retries"] >= 2:
        return "generate"
    return "rewrite"


def build_graph():
    graph = StateGraph(RAGState)
    graph.add_node("decide", decide_node)
    graph.add_node("direct_answer", direct_answer_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("rerank", rerank_node)
    graph.add_node("grade_and_compress", grade_and_compress_node)
    graph.add_node("rewrite", rewrite_node)
    graph.add_node("generate", generate_node)

    graph.add_edge(START, "decide")
    graph.add_conditional_edges("decide", route_after_decide)
    graph.add_edge("direct_answer", END)
    graph.add_edge("retrieve", "rerank")
    graph.add_edge("rerank", "grade_and_compress")
    graph.add_conditional_edges("grade_and_compress", route_after_grade)
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("generate", END)
    return graph.compile()


if __name__ == "__main__":
    app = build_graph()

    print("=== 1) Direct Route (No Retrieval) ===")
    res1 = app.invoke({"question": "Hi! What is 12 * 8?"})
    print("Answer:", res1["answer"])

    # Vague/colloquial query where naive top-3 struggles vs Agentic RAG (rewrite + top-20->5 rerank)
    tricky_q = "What should I do if my home net drops or login throws 403?"
    print(f"\n=== 2) Before vs After Comparison ({tricky_q!r}) ===")
    before_ans, before_cites = ask_rag(db, tricky_q, k=3)
    print(f"[BEFORE - Naive Topic 12 (top-3)]\nAnswer: {before_ans}\nSources: {', '.join(dict.fromkeys(before_cites))}")

    print("\n[AFTER - Agentic RAG (top-20 -> rerank top-5 -> compress/rewrite)]")
    after_res = app.invoke({"question": tricky_q})
    print(
        f"Answer: {after_res['answer']}\n"
        f"Sources: {', '.join(dict.fromkeys(after_res['citations']))}"
    )

    print("\n=== 3) Out-of-Scope (Max 2 Rewrites -> Grounded Fallback) ===")
    res3 = app.invoke({"question": "What is the CEO's personal phone number?"})
    print("Answer:", res3["answer"])
