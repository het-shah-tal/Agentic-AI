# Topic Overview: Agent Fundamentals

---

## 1. Agent vs Prompt vs Workflow
| Concept | Control Flow | Best For |
|---|---|---|
| **Prompt** | Single LLM call (`input -> output`) | One-shot Q&A, summarizing, formatting |
| **Workflow** | Fixed, developer-defined steps (`A -> B -> C`) | Predictable pipelines (e.g., draft -> critique -> save) |
| **Agent** | Dynamic, LLM-decided loop (`Input -> decide -> call tool -> repeat/return`) | Open-ended tasks where the next action depends on intermediate results |

## 2. Planning vs Execution
- **Planning:** Breaking a goal into steps or deciding *which* action/tool to take next.
- **Execution:** Running the chosen tool, API, or sub-task and observing the result.
- **In practice:** Simple agents interleave both in a loop (ReAct style: reason -> act -> observe). Complex agents plan upfront, then execute step by step.

## 3. Tool Use
- **What it is:** Giving the LLM a list of available actions/functions and letting it request one when needed.
- **How it works:** The LLM does **not** run code directly—it outputs a structured decision (e.g., JSON specifying the function name and arguments). Your Python loop runs the function and feeds the `Observation` back to the LLM.

## 4. Short-Term vs Long-Term Memory
- **Short-term memory:** The active message list (`SystemMessage`, `HumanMessage`, `AIMessage`, `ToolMessage`) passed within one conversation/session.
- **Long-term memory:** Persistent knowledge stored outside the context window (e.g., database, JSON file, or vector store) and retrieved across sessions.

## 5. Reflection & Retries
- **Why it matters:** Tools fail (bad arguments, missing data, timeouts).
- **Reflection:** Feeding the error message back to the LLM (`ToolMessage`) lets it inspect what went wrong and **retry** with corrected arguments or choose a fallback.
- **Guardrail:** Always cap loops with `max_steps` so an agent cannot retry forever.

## 6. Simple Agent Loop (`agent_fundamentals.py`)
```text
User Input
   │
   ▼
LLM decides (tool or final)
   ├── action == "final" ─► Return final answer
   └── action == <tool>  ─► Run Python function ─► Append Observation ─► Loop back to LLM
```
