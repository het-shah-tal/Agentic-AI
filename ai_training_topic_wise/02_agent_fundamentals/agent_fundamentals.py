"""Agent Fundamental.

Builds a minimal agent using plain Python functions (no @tool or bind_tools):
    Input -> decide (LLM) -> call function -> reflect/repeat -> return result

Covers:
1. Agent loop vs single prompt
2. Planning/deciding vs execution
3. Calling plain Python tools based on LLM output
4. Short-term memory (conversation message list)
5. Reflection & retry (feeding errors back to the LLM)
"""

import json
import sys
from pathlib import Path

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, AIMessage

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from llm import get_llm

llm = get_llm()


def add_numbers(a: float, b: float) -> float:
    return float(a) + float(b)


def get_weather(city: str) -> str:
    data = {"tokyo": "22C, Clear", "london": "14C, Cloudy", "pune": "29C, Sunny"}
    key = city.strip().lower()
    if key not in data:
        raise ValueError(f"Unknown city '{city}'. Supported: Tokyo, London, Pune.")
    return f"{city.title()}: {data[key]}"


TOOLS = {
    "add_numbers": add_numbers,
    "get_weather": get_weather,
}

SYSTEM_PROMPT = """You are a helpful agent. At each step, respond with ONLY valid JSON:
- To call a tool: {"action": "<tool_name>", "args": {...}}
  Available tools:
  - add_numbers(a, b): add two numbers
  - get_weather(city): get weather for Tokyo, London, or Pune
- When ready to answer: {"action": "final", "answer": "<your response>"}
If a tool returns an error, reflect on it and retry with a valid fallback or explain clearly."""


def _parse_json(text: str) -> dict:
    cleaned = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    return json.loads(cleaned)


def run_agent(
    user_input: str,
    memory: list[BaseMessage] | None = None,
    max_steps: int = 5,
) -> tuple[str, list[BaseMessage]]:
    """Run a minimal Input -> decide -> call tool -> return result loop."""
    if memory is None:
        memory = [SystemMessage(content=SYSTEM_PROMPT)]

    memory.append(HumanMessage(content=user_input))

    for step in range(1, max_steps + 1):
        reply = str(llm.invoke(memory).content)
        memory.append(AIMessage(content=reply))

        try:
            decision = _parse_json(reply)
        except json.JSONDecodeError as exc:
            # Reflection: tell the LLM its output wasn't valid JSON so it can retry
            memory.append(HumanMessage(content=f"Invalid JSON ({exc}). Reply with valid JSON only."))
            continue

        action = decision.get("action")
        if action == "final":
            return str(decision.get("answer", "")), memory

        args = decision.get("args", {})
        print(f"  [step {step}] calling '{action}' with {args}")
        try:
            if action not in TOOLS:
                raise ValueError(f"Unknown tool '{action}'.")
            observation = TOOLS[action](**args)
        except Exception as exc:
            # Reflection: send the error back so the agent can recover or retry
            observation = f"Error: {exc}"

        memory.append(HumanMessage(content=f"Observation: {observation}"))

    return "Stopped: reached max_steps without a final answer.", memory


if __name__ == "__main__":
    print("1) Simple Agent (decide -> call tool -> return result):")
    answer, chat_memory = run_agent("Add 15 and 27, and check the weather in Tokyo.")
    print("Answer:", answer)

    print("\n2) Short-Term Memory (follow-up using prior messages):")
    answer, chat_memory = run_agent("Which city did I just ask about?", memory=chat_memory)
    print("Answer:", answer)

    print("\n3) Reflection & Retry (handling a tool error):")
    answer, _ = run_agent("Check the weather in Mars, or fall back to Pune if unavailable.")
    print("Answer:", answer)
