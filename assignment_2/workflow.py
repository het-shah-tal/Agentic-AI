"""LangGraph Supervisor debate workflow with live streaming and dual memory."""

from collections.abc import Iterator
import os
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph

from agents import DebateAgents, parse_winner
from memory import DebateMemoryStore
from schemas import TURN_SCHEDULE, WORD_LIMITS, DebateState, TurnRecord, count_words

SPOKEN_NODES = frozenset({"pro", "con", "verdict"})
STATUS_LINES = {
    ("opening", "pro"): "Pro Agent is presenting opening arguments…",
    ("opening", "con"): "Con Agent is responding with opening arguments…",
    ("rebuttal", "pro"): "Pro Agent is rebutting…",
    ("rebuttal", "con"): "Con Agent is countering…",
    ("closing", "pro"): "Pro Agent is delivering closing remarks…",
    ("closing", "con"): "Con Agent is delivering closing remarks…",
    ("verdict", "verdict"): "Moderator is evaluating both sides…",
}


class DebateWorkflow:
    def __init__(self, agents: DebateAgents, memory_store: DebateMemoryStore) -> None:
        self.agents = agents
        self.memory = memory_store
        self.top_k = int(os.getenv("DEBATE_MEMORY_TOP_K", "3"))
        self.min_sim = float(os.getenv("DEBATE_MEMORY_MIN_SIMILARITY", "0.45"))
        self.graph = self._build()

    def _moderator(self, state: DebateState) -> dict[str, Any]:
        writer = get_stream_writer()
        on_retry = lambda msg: writer({"event": "status", "message": msg})
        notes = list(state.get("notes", []))

        if not state.get("memory_checked"):
            total = self.memory.count()
            if total == 0:
                decision = {"use_memory": False, "search_query": "", "reason": "No past debates stored yet."}
                writer({"event": "status", "message": "Moderator checked memory (0 past debates stored yet)."})
            else:
                writer({"event": "status", "message": f"Moderator is deciding whether to consult memory ({total} past debate(s))…"})
                topics = [d["topic"] for d in self.memory.list_debates(limit=20) if d["topic"]]
                dec_obj, note = self.agents.decide_memory(state["topic"], total, topics, on_retry)
                if note:
                    notes.append(note)
                decision = dec_obj.model_dump()
                if dec_obj.use_memory:
                    return {"memory_decision": decision, "next_speaker": "retrieve_memory", "notes": notes}
                writer({"event": "memory_info", "used": False, "reason": dec_obj.reason})

            round_name, speaker = TURN_SCHEDULE[0]
            writer({"event": "status", "message": STATUS_LINES[(round_name, speaker)]})
            return {"memory_decision": decision, "memory_checked": True, "retrieved_memory": [], "round": round_name, "next_speaker": speaker, "notes": notes}

        idx = len(state.get("transcript", []))
        round_name, speaker = TURN_SCHEDULE[idx] if idx < len(TURN_SCHEDULE) else ("verdict", "verdict")
        writer({"event": "status", "message": STATUS_LINES[(round_name, speaker)]})
        return {"round": round_name, "next_speaker": speaker}

    def _retrieve_memory(self, state: DebateState) -> dict[str, Any]:
        writer = get_stream_writer()
        decision = state.get("memory_decision", {})
        query = decision.get("search_query") or state["topic"]
        hits = self.memory.retrieve(query, top_k=self.top_k, min_similarity=self.min_sim)
        writer({"event": "memory_info", "used": bool(hits), "hits": [{"topic": r["topic"], "similarity": r["similarity"]} for r in hits], "reason": decision.get("reason", "")})
        return {"memory_checked": True, "retrieved_memory": hits}

    def _debater(self, state: DebateState, speaker: str) -> dict[str, Any]:
        writer = get_stream_writer()
        round_name = state["round"]
        limit = state["word_limits"][round_name]
        hidden = DebateMemoryStore.format_hidden_context(state.get("retrieved_memory", []), role=speaker)
        writer({"event": "turn_start", "round": round_name, "speaker": speaker, "target": limit["target"]})
        text = self.agents.generate_turn(speaker, round_name, state["topic"], state.get("transcript", []), limit, hidden, lambda msg: writer({"event": "status", "message": msg}))
        wc = count_words(text)
        record: TurnRecord = {"speaker": speaker, "round": round_name, "text": text, "word_count": wc, "target_words": limit["target"]}  # type: ignore[typeddict-item]
        writer({"event": "turn_end", "speaker": speaker, "word_count": wc, "min": limit["min"], "max": limit["max"]})
        return {"transcript": [*state.get("transcript", []), record]}

    def _verdict(self, state: DebateState) -> dict[str, Any]:
        writer = get_stream_writer()
        hidden = DebateMemoryStore.format_hidden_context(state.get("retrieved_memory", []), role="moderator")
        writer({"event": "turn_start", "round": "verdict", "speaker": "verdict", "target": 200})
        verdict = self.agents.generate_verdict(state["topic"], state.get("transcript", []), hidden, lambda msg: writer({"event": "status", "message": msg}))
        winner = parse_winner(verdict) or "Unknown"
        writer({"event": "turn_end", "speaker": "verdict", "word_count": count_words(verdict), "winner": winner})
        return {"verdict": verdict, "winner": winner}

    def _save_memory(self, state: DebateState) -> dict[str, Any]:
        writer = get_stream_writer()
        writer({"event": "status", "message": "Moderator is saving debate summary to vector memory…"})
        notes = list(state.get("notes", []))
        summary, note = self.agents.extract_memory_summary(state["topic"], state.get("transcript", []), state.get("verdict", ""), lambda msg: writer({"event": "status", "message": msg}))
        if note:
            notes.append(note)
        saved = self.memory.save(summary)
        writer({"event": "memory_saved", "debate_id": saved["debate_id"], "winner": saved["winner"], "total": self.memory.count()})
        return {"winner": saved["winner"], "saved_memory": saved, "notes": notes, "next_speaker": "end"}

    def _build(self):
        g = StateGraph(DebateState)
        g.add_node("moderator", self._moderator)
        g.add_node("retrieve_memory", self._retrieve_memory)
        g.add_node("pro", lambda s: self._debater(s, "pro"))
        g.add_node("con", lambda s: self._debater(s, "con"))
        g.add_node("verdict", self._verdict)
        g.add_node("save_memory", self._save_memory)
        g.add_edge(START, "moderator")
        g.add_conditional_edges("moderator", lambda s: s["next_speaker"], {n: n for n in ("retrieve_memory", "pro", "con", "verdict")})
        for node in ("retrieve_memory", "pro", "con"):
            g.add_edge(node, "moderator")
        g.add_edge("verdict", "save_memory")
        g.add_edge("save_memory", END)
        return g.compile(checkpointer=InMemorySaver())

    def stream_debate(self, topic: str, thread_id: str) -> Iterator[dict[str, Any]]:
        initial: DebateState = {
            "topic": topic.strip(), "round": "opening", "next_speaker": "pro",
            "transcript": [], "word_limits": WORD_LIMITS, "memory_checked": False,
            "memory_decision": {}, "retrieved_memory": [], "verdict": "", "winner": "",
            "saved_memory": {}, "notes": [],
        }
        return self.graph.stream(initial, config={"configurable": {"thread_id": thread_id}}, stream_mode=["updates", "messages", "custom"], version="v2")

    def get_state(self, thread_id: str) -> DebateState:
        return dict(self.graph.get_state({"configurable": {"thread_id": thread_id}}).values)  # type: ignore[return-value]
