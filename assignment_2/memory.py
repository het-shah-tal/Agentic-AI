"""Persistent ChromaDB vector memory for cross-debate context (Topic 11 pattern)."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

from langchain_chroma import Chroma
from langchain_core.documents import Document

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from llm import get_embeddings
from schemas import DebateMemorySummary

DEFAULT_MEMORY_DIR = WORKSPACE_ROOT / "database" / "debate_chroma_db"


class DebateMemoryStore:
    """Chroma-backed semantic store of completed debates."""

    def __init__(self, persist_dir: Path = DEFAULT_MEMORY_DIR, collection: str = "debate_memory") -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        provider = os.getenv("EMBEDDING_PROVIDER", "").strip().lower() or None
        self.db = Chroma(
            collection_name=collection,
            persist_directory=str(self.persist_dir),
            embedding_function=get_embeddings(provider=provider),
            collection_metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        return len(self.db.get(include=[])["ids"])

    def list_debates(self, limit: int = 20) -> list[dict]:
        raw = self.db.get(include=["metadatas"])
        items = [
            {
                "debate_id": m.get("debate_id", doc_id),
                "topic": m.get("topic", ""),
                "winner": m.get("winner", ""),
                "outcome_summary": m.get("outcome_summary", ""),
                "pro_points": json.loads(m.get("pro_points_json", "[]")),
                "con_points": json.loads(m.get("con_points_json", "[]")),
                "created_at": m.get("created_at", ""),
            }
            for doc_id, m in zip(raw.get("ids", []), raw.get("metadatas", []))
            if m
        ]
        items.sort(key=lambda d: d["created_at"], reverse=True)
        return items[:limit]

    def retrieve(self, query: str, top_k: int = 3, min_similarity: float = 0.45) -> list[dict]:
        total = self.count()
        if total == 0 or not query.strip():
            return []
        hits: list[dict] = []
        for doc, distance in self.db.similarity_search_with_score(query, k=min(top_k, total)):
            similarity = float(max(-1.0, min(1.0, 1.0 - float(distance))))
            if similarity < min_similarity:
                continue
            m = doc.metadata or {}
            hits.append(
                {
                    "debate_id": str(m.get("debate_id", "")),
                    "topic": str(m.get("topic", "")),
                    "winner": str(m.get("winner", "")),
                    "outcome_summary": str(m.get("outcome_summary", "")),
                    "pro_points": json.loads(m.get("pro_points_json", "[]")),
                    "con_points": json.loads(m.get("con_points_json", "[]")),
                    "similarity": float(round(similarity, 4)),
                }
            )
        return sorted(hits, key=lambda item: item["similarity"], reverse=True)

    def save(self, summary: DebateMemorySummary) -> dict:
        debate_id = f"debate_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}_{uuid4().hex[:6]}"
        created_at = datetime.now(timezone.utc).isoformat()
        pro_txt = "\n".join(f"- {p}" for p in summary.pro_points)
        con_txt = "\n".join(f"- {c}" for c in summary.con_points)
        content = f"Topic: {summary.topic}\nPro:\n{pro_txt}\nCon:\n{con_txt}\nWinner: {summary.winner}\n{summary.outcome_summary}"
        meta = {
            "debate_id": debate_id,
            "topic": summary.topic,
            "winner": summary.winner,
            "outcome_summary": summary.outcome_summary,
            "pro_points_json": json.dumps(summary.pro_points, ensure_ascii=False),
            "con_points_json": json.dumps(summary.con_points, ensure_ascii=False),
            "created_at": created_at,
        }
        self.db.add_documents([Document(page_content=content, metadata=meta)], ids=[debate_id])
        return {"debate_id": debate_id, **summary.model_dump(), "created_at": created_at}

    def clear(self) -> int:
        ids = self.db.get(include=[])["ids"]
        if ids:
            self.db.delete(ids=ids)
        return len(ids)

    @staticmethod
    def format_hidden_context(retrieved: list[dict], role: str) -> str:
        if not retrieved:
            return ""
        if role == "moderator":
            lines = ["HIDDEN CONTEXT (do NOT mention memory/past debates): Prior covered arguments to judge originality against:"]
            for r in retrieved:
                lines += [f"- Prior topic: {r['topic']} (sim={r['similarity']:.2f})"]
                lines += [f"  - Pro: {p}" for p in r.get("pro_points", [])]
                lines += [f"  - Con: {c}" for c in r.get("con_points", [])]
            return "\n".join(lines)
        own_key, opp_key = ("pro_points", "con_points") if role == "pro" else ("con_points", "pro_points")
        label = "Pro" if role == "pro" else "Con"
        own_pts = "\n".join(f"- {p}" for r in retrieved for p in r.get(own_key, [])) or "- (none)"
        opp_pts = "\n".join(f"- {p}" for r in retrieved for p in r.get(opp_key, [])) or "- (none)"
        return (
            f"HIDDEN INTERNAL CONTEXT — DO NOT REFERENCE EXPLICITLY:\n"
            f"Already-covered {label} angles (DO NOT repeat or paraphrase as main points):\n{own_pts}\n"
            f"Known opposing angles (anticipate without repeating verbatim):\n{opp_pts}\n"
            f"Pivot to deeper, fresh {label} arguments without mentioning prior debates or memory."
        )
