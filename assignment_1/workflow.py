"""Deferred-review LangGraph workflow orchestration."""

from copy import deepcopy
import json
from pathlib import Path

from schemas import BlogRequest, BlogState, STAGES


def select_best(candidates):
    """Only reviewed, usable, dependency-compatible candidates are passed here."""
    return max(candidates, key=lambda a: (a["approved"], a["score"], -a["number"]))


class Workflow:
    def __init__(self, agents, max_reviews=2, run_dir=None):
        if not 1 <= max_reviews <= 5:
            raise ValueError("MAX_REVIEW_ATTEMPTS must be between 1 and 5")
        self.agents = agents
        self.max_reviews = max_reviews
        self.run_dir = Path(run_dir) if run_dir else None

    def _save_agent_outputs(self, state):
        if not self.run_dir:
            return
        payload = {
            "selected": state["selected"],
            "selected_outputs": self.artifacts(state),
            "attempts": state["history"],
        }
        (self.run_dir / "output_agent.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    @staticmethod
    def artifacts(state):
        return {
            stage: next(a["output"] for a in state["history"][stage] if a["number"] == number)
            for stage, number in state["selected"].items()
        }

    @staticmethod
    def dependencies(state, stage):
        return {s: state["selected"][s] for s in STAGES[: STAGES.index(stage)]}

    def generate(self, state, stage, previous=None, feedback=""):
        topic = state["request"]["topic"]
        artifacts = self.artifacts(state)
        if stage == "research":
            output = self.agents.researcher(topic, previous, feedback)
        elif stage == "analysis":
            output = self.agents.analyst(topic, artifacts["research"], previous, feedback)
        else:
            output = self.agents.writer(
                topic, artifacts["research"], artifacts["analysis"], previous, feedback
            )
        attempt = {
            "number": len(state["history"][stage]) + 1,
            "output": output,
            "depends_on": self.dependencies(state, stage),
            "score": None,
            "approved": False,
            "feedback": "",
            "blocking_issues": [],
        }
        state["history"][stage].append(attempt)
        self._save_agent_outputs(state)
        return attempt

    def initial(self, state, stage):
        state = deepcopy(state)
        candidate = self.generate(state, stage)
        state["selected"][stage] = candidate["number"]
        print(f"{stage}: first output ready")
        return state

    def record_review(self, state, stage, candidate, verdict):
        candidate.update(
            {key: verdict[key] for key in ("score", "approved", "feedback", "blocking_issues")}
        )
        state["review_counts"][stage] += 1
        self._save_agent_outputs(state)
        print(
            f"{stage}: review {state['review_counts'][stage]}, score={candidate['score']}, "
            f"approved={candidate['approved']}"
        )

    def review_all(self, state):
        state = deepcopy(state)
        verdicts = self.agents.supervisor(state["request"]["topic"], self.artifacts(state), list(STAGES))
        for stage in STAGES:
            self.record_review(state, stage, state["history"][stage][0], verdicts[stage])
        return state

    def resolve(self, state, stage):
        """Resolve one stage only after its upstream choices have been finalized."""
        state = deepcopy(state)
        if state["status"] != "running":
            return state
        dependencies = self.dependencies(state, stage)
        history = state["history"][stage]

        def compatible():
            return [a for a in history if a["score"] is not None and a["depends_on"] == dependencies]

        candidates = compatible()
        if candidates and select_best(candidates)["approved"]:
            state["selected"][stage] = select_best(candidates)["number"]
            return state

        while state["review_counts"][stage] < self.max_reviews:
            previous = select_best(candidates) if candidates else history[-1]
            feedback = previous["feedback"]
            stale = previous["depends_on"] != dependencies
            if stale:
                feedback += "\nUpstream changed; rebuild against the newly selected inputs."
            try:
                # A stale artifact is not used as a drafting template.
                candidate = self.generate(state, stage, None if stale else previous["output"], feedback)
                artifacts = self.artifacts(state)
                review_context = {s: artifacts[s] for s in dependencies}
                review_context[stage] = candidate["output"]
                verdict = self.agents.supervisor(state["request"]["topic"], review_context, [stage])[stage]
                self.record_review(state, stage, candidate, verdict)
            except Exception as exc:
                state["notes"].append(f"{stage}: revision/re-review failed ({type(exc).__name__}).")
                break
            candidates = compatible()
            if candidate["approved"]:
                break

        candidates = compatible()
        if candidates:
            best = select_best(candidates)
            state["selected"][stage] = best["number"]
            if not best["approved"]:
                state["notes"].append(
                    f"{stage}: using best-effort attempt {best['number']} (score {best['score']})."
                )
        else:
            # Initial three artifacts form a coherent, reviewed chain. Never combine
            # a stale draft with different upstream research just to keep a high score.
            state["selected"] = {s: 1 for s in STAGES}
            state["status"] = "best_effort"
            state["notes"].append(
                f"{stage}: no compatible reviewed revision; restored the initial coherent chain."
            )
        return state

    def finalize(self, state):
        state = deepcopy(state)
        if state["status"] == "running":
            selected = [
                next(a for a in state["history"][s] if a["number"] == state["selected"][s])
                for s in STAGES
            ]
            state["status"] = "approved" if all(a["approved"] for a in selected) else "best_effort"
        self._save_agent_outputs(state)
        return state

    def build(self):
        from langgraph.graph import END, START, StateGraph

        graph = StateGraph(BlogState)
        for stage in STAGES:
            graph.add_node(stage, lambda state, s=stage: self.initial(state, s))
            graph.add_node(f"resolve_{stage}", lambda state, s=stage: self.resolve(state, s))
        graph.add_node("supervisor", self.review_all)
        graph.add_node("finalize", self.finalize)
        graph.add_edge(START, "research")
        graph.add_edge("research", "analysis")
        graph.add_edge("analysis", "writing")
        graph.add_edge("writing", "supervisor")
        graph.add_conditional_edges(
            "supervisor",
            lambda state: (
                "finalize"
                if all(state["history"][s][0]["approved"] for s in STAGES)
                else "resolve_research"
            ),
            {"finalize": "finalize", "resolve_research": "resolve_research"},
        )
        graph.add_edge("resolve_research", "resolve_analysis")
        graph.add_edge("resolve_analysis", "resolve_writing")
        graph.add_edge("resolve_writing", "finalize")
        graph.add_edge("finalize", END)
        return graph.compile()

    def run(self, request: BlogRequest):
        if request.reference_urls or request.reference_text:
            raise ValueError("URL/text reference ingestion is reserved for Phase 2.")
        initial = {
            "request": request.model_dump(),
            "history": {s: [] for s in STAGES},
            "selected": {},
            "review_counts": {s: 0 for s in STAGES},
            "notes": [],
            "status": "running",
        }
        return self.build().invoke(
            initial,
            config={
                "run_name": self.run_dir.name if self.run_dir else "blog-generator",
                "metadata": {"topic": request.topic},
            },
        )
