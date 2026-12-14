"""Command-line entry point for the supervised blog generator."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import re
from uuid import uuid4

from agents import Agents
from config import load_config
from schemas import BlogDraft, BlogRequest
from workflow import Workflow

TOPIC = "When to Use an Agent as a Tool vs. an Agent as a Sub-Agent"


def main():
    parser = argparse.ArgumentParser(description="Generate a supervised blog with Tavily and OpenAI.")
    parser.add_argument("topic", nargs="?", default=TOPIC)
    args = parser.parse_args()
    run_id = f"{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:6]}"
    run_dir = Path(__file__).resolve().parent / "outputs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    try:
        request = BlogRequest(topic=args.topic)
        cfg = load_config()
        agents = Agents(
            cfg.llm_provider,
            cfg.llm_model,
            cfg.llm_api_key,
            cfg.llm_base_url,
            cfg.max_search_results,
            cfg.max_tool_calls,
            cfg.max_operational_retries,
            cfg.request_timeout_seconds,
            cfg.target_word_count,
            cfg.min_word_count,
            cfg.max_word_count,
            cfg.approval_score_threshold,
            supervisor_provider=cfg.supervisor_provider,
            supervisor_model=cfg.supervisor_model,
            supervisor_api_key=cfg.supervisor_api_key,
            supervisor_base_url=cfg.supervisor_base_url,
        )
        workflow = Workflow(agents, cfg.max_review_attempts, run_dir=run_dir)
        state = workflow.run(request)
        blog = BlogDraft.model_validate(workflow.artifacts(state)["writing"])
        quality_report = {
            "status": state["status"],
            "topic": request.topic,
            "provider": cfg.llm_provider,
            "model": cfg.llm_model,
            "supervisor_provider": cfg.supervisor_provider,
            "supervisor_model": cfg.supervisor_model,
            "word_count": blog.word_count,
            "selected": state["selected"],
            "review_counts": state["review_counts"],
            "usage": agents.usage,
            "stages": {
                stage: [
                    {k: v for k, v in attempt.items() if k != "output"}
                    for attempt in attempts
                ]
                for stage, attempts in state["history"].items()
            },
            "notes": state["notes"],
        }
        (run_dir / "blog.md").write_text(f"# {blog.title}\n\n{blog.content}\n", encoding="utf-8")
        (run_dir / "quality_report.json").write_text(
            json.dumps(quality_report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"\nStatus: {state['status']} | Words: {blog.word_count}")
        print(f"Saved outputs to outputs/{run_id}/")
        return 0
    except Exception as exc:
        def _redact(text: str) -> str:
            return re.sub(r"(sk-|tvly-|AIza)[A-Za-z0-9_-]+", r"\1***", text).strip()

        detail = _redact(str(exc))
        status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
        body = getattr(exc, "body", None)
        error_payload = {
            "status": "failed",
            "error_type": type(exc).__name__,
            "status_code": status_code,
            "error": detail or type(exc).__name__,
        }
        if isinstance(body, dict):
            error_payload["provider_error"] = _redact(json.dumps(body, ensure_ascii=False))
        (run_dir / "error.json").write_text(
            json.dumps(error_payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"Generation failed ({type(exc).__name__}): {error_payload['error']}. See outputs/{run_id}/error.json.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
