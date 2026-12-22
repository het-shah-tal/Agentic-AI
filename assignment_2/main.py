"""Real-time streaming CLI chatbot for Assignment 2: Multi-Agent Debate with Memory."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import sys
from uuid import uuid4

from agents import DebateAgents, extract_chunk_text
from memory import DebateMemoryStore
from schemas import DebateState
from workflow import SPOKEN_NODES, DebateWorkflow

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")

OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"
LABELS = {"pro": "PRO AGENT", "con": "CON AGENT", "verdict": "MODERATOR VERDICT"}


def _save_outputs(run_dir: Path, state: DebateState, agents: DebateAgents) -> None:
    lines = [f"# Debate: {state['topic']}", "", f"- **Winner:** {state.get('winner', '')}", ""]
    last_round = ""
    for t in state.get("transcript", []):
        if t["round"] != last_round:
            last_round = t["round"]
            lines += [f"## {last_round.capitalize()} Round", ""]
        lines += [f"### {'Pro' if t['speaker'] == 'pro' else 'Con'} Agent ({t['word_count']} words)", "", t["text"], ""]
    lines += ["## Moderator Decision", "", state.get("verdict", ""), ""]
    (run_dir / "debate.md").write_text("\n".join(lines), encoding="utf-8")
    report = {
        "topic": state["topic"], "winner": state.get("winner", ""),
        "provider": agents.provider, "model": agents.model,
        "supervisor_provider": agents.supervisor_provider, "supervisor_model": agents.supervisor_model,
        "memory_decision": state.get("memory_decision", {}),
        "retrieved_memory": state.get("retrieved_memory", []),
        "saved_memory": state.get("saved_memory", {}),
        "word_counts": [{k: t[k] for k in ("round", "speaker", "word_count", "target_words")} for t in state.get("transcript", [])],
        "usage": agents.usage,
        "notes": state.get("notes", []),
    }
    (run_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


def run_debate(topic: str, agents: DebateAgents, workflow: DebateWorkflow, memory: DebateMemoryStore) -> int:
    run_id = f"{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:6]}"
    run_dir = OUTPUTS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    agents.reset_usage()
    print(f"\n=== Live Debate: {topic} ===\nDebaters: {agents.provider}/{agents.model} | Moderator: {agents.supervisor_provider}/{agents.supervisor_model}")
    last_round = ""
    has_tokens = False
    try:
        for chunk in workflow.stream_debate(topic, thread_id=run_id):
            ctype, data = chunk["type"], chunk["data"]
            if ctype == "custom":
                ev = data.get("event")
                if ev == "status":
                    print(f"\n● {data['message']}", flush=True)
                elif ev == "memory_info":
                    if data["used"]:
                        refs = ", ".join(f"'{h['topic']}' (sim={h['similarity']:.2f})" for h in data["hits"])
                        print(f"  ↳ Loaded hidden context: {refs}", flush=True)
                    else:
                        print(f"  ↳ Memory skipped: {data.get('reason', 'no close match')}", flush=True)
                elif ev == "turn_start":
                    if data["round"] != last_round and data["round"] in ("opening", "rebuttal", "closing"):
                        last_round = data["round"]
                        print(f"\n--- {last_round.upper()} ROUND ---", flush=True)
                    note = f" (~{data['target']} words)" if data["speaker"] in ("pro", "con") else ""
                    print(f"\n{LABELS[data['speaker']]}{note}:", flush=True)
                    has_tokens = False
                elif ev == "turn_end":
                    if has_tokens:
                        print(flush=True)
                    detail = f"declared winner: {data['winner']}" if data["speaker"] == "verdict" else f"target {data['min']}–{data['max']}"
                    print(f"  ({data['word_count']} words; {detail})", flush=True)
                elif ev == "memory_saved":
                    print(f"  ↳ Archived {data['debate_id']} (winner={data['winner']}, total={data['total']})", flush=True)
            elif ctype == "messages":
                msg, meta = data
                if meta.get("langgraph_node") in SPOKEN_NODES and (tok := extract_chunk_text(msg)):
                    print(tok, end="", flush=True)
                    has_tokens = True

        state = workflow.get_state(run_id)
        _save_outputs(run_dir, state, agents)
        print(f"\nWinner: {state.get('winner', '')} | Total saved debates: {memory.count()} | Saved: outputs/{run_id}/")
        return 0
    except Exception as exc:
        detail = re.sub(r"(sk-|tvly-|AIza|gsk_)[A-Za-z0-9_-]+", r"\1***", str(exc)).strip() or type(exc).__name__
        (run_dir / "error.json").write_text(json.dumps({"status": "failed", "topic": topic, "error_type": type(exc).__name__, "error": detail}, indent=2), encoding="utf-8")
        print(f"\nDebate failed ({type(exc).__name__}): {detail}\nSee outputs/{run_id}/error.json")
        return 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Real-time multi-agent debate chatbot with Chroma memory.")
    parser.add_argument("topic", nargs="?", help="Optional single debate topic (omit for interactive mode).")
    args = parser.parse_args()
    memory = DebateMemoryStore()
    agents = DebateAgents()
    workflow = DebateWorkflow(agents, memory)
    if args.topic:
        return run_debate(args.topic.strip(), agents, workflow, memory)
    print(f"Multi-Agent Debate Chatbot | Memory: {memory.count()} saved | Commands: /memory, /clear, exit")
    while True:
        try:
            raw = input("\nDebate topic> ").strip()
        except (EOFError, KeyboardInterrupt):
            return 0
        if not raw:
            continue
        if raw.lower() in ("exit", "quit", "/exit", "/quit"):
            return 0
        if raw.lower() == "/memory":
            debates = memory.list_debates()
            print("\n".join(f"- {d['topic']} (Winner: {d['winner']})\n  Pro: {'; '.join(d['pro_points'][:2])}\n  Con: {'; '.join(d['con_points'][:2])}" for d in debates) or "Memory is empty.")
        elif raw.lower() == "/clear":
            print(f"Cleared {memory.clear()} saved debate(s).")
        else:
            run_debate(raw, agents, workflow, memory)


if __name__ == "__main__":
    raise SystemExit(main())
