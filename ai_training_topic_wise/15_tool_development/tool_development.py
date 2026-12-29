"""Tool Development: REST API, Read-Only SQL, Internal JSON, and Async Tools.

Covers:
1. Async REST API tool (httpx.AsyncClient with timeout + error handling)
2. Read-only SQLite tool (explicitly blocks INSERT/UPDATE/DELETE/DROP)
3. Mock internal-system tool (reads tickets.json)
4. Async agent loop running 3 queries (including 1 failing API call handled gracefully)
"""

import asyncio
import json
import re
import sqlite3
import sys
import threading
from pathlib import Path

import httpx
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

ROOT_DIR = Path(__file__).resolve().parents[2]
TICKETS_PATH = Path(__file__).resolve().parent / "tickets.json"

sys.path.insert(0, str(ROOT_DIR))
from llm import get_llm

BLOCKED_SQL = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|PRAGMA)\b",
    re.IGNORECASE,
)


def _init_db() -> sqlite3.Connection:
    # check_same_thread=False allows sync tool calls offloaded to a worker thread by ainvoke()
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.execute("CREATE TABLE orders (id INTEGER, customer TEXT, total REAL, status TEXT)")
    conn.executemany(
        "INSERT INTO orders VALUES (?, ?, ?, ?)",
        [
            (1, "Acme Corp", 1200.0, "paid"),
            (2, "Beta Labs", 450.0, "pending"),
            (3, "Nova Inc", 890.0, "paid"),
        ],
    )
    return conn


_DB = _init_db()
_DB_LOCK = threading.Lock()


@tool
async def fetch_github_repo(repo: str) -> str:
    """Fetch public GitHub repository metadata asynchronously (e.g., 'langchain-ai/langchain')."""
    url = f"https://api.github.com/repos/{repo.strip()}"
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(url, headers={"Accept": "application/vnd.github+json"})
            resp.raise_for_status()
            data = resp.json()
            return json.dumps(
                {
                    "full_name": data.get("full_name"),
                    "stars": data.get("stargazers_count"),
                    "language": data.get("language"),
                }
            )
    except httpx.TimeoutException:
        return f"APIError: Request to {url} timed out after 5s."
    except httpx.HTTPStatusError as exc:
        return f"APIError: HTTP {exc.response.status_code} for repo '{repo}'."
    except httpx.RequestError as exc:
        return f"APIError: Network failure ({type(exc).__name__}): {exc}"


@tool
def query_orders_sql(sql: str) -> str:
    """Run a read-only SELECT query on table: orders(id, customer, total, status)."""
    cleaned = sql.strip().rstrip(";")
    if BLOCKED_SQL.search(cleaned) or not cleaned.lower().startswith("select"):
        return "SQLError: Read-only tool—only SELECT queries are allowed (writes/DDL blocked)."
    if ";" in cleaned:
        return "SQLError: Multiple SQL statements are not allowed."
    try:
        with _DB_LOCK:
            rows = _DB.execute(cleaned).fetchall()
        return str(rows)
    except sqlite3.Error as exc:
        return f"SQLError: {exc}"


@tool
def get_ticket_status(ticket_id: str) -> str:
    """Look up an internal IT support ticket by ID (e.g., 'INC-101') from tickets.json."""
    tickets = json.loads(TICKETS_PATH.read_text(encoding="utf-8"))
    key = ticket_id.strip().upper()
    if key not in tickets:
        return f"TicketError: Ticket '{key}' not found."
    return json.dumps({"ticket_id": key, **tickets[key]})


TOOLS = [fetch_github_repo, query_orders_sql, get_ticket_status]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}
llm_with_tools = get_llm().bind_tools(TOOLS)

SYSTEM_PROMPT = (
    "You are a helpful operations assistant with 3 tools: fetch_github_repo, "
    "query_orders_sql, and get_ticket_status. Always handle tool errors gracefully "
    "and explain clearly if an API call or query fails."
)


async def run_agent(query: str, max_steps: int = 5) -> str:
    """Run an async tool-calling agent loop."""
    messages: list[BaseMessage] = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=query),
    ]

    for step in range(1, max_steps + 1):
        ai_msg = await llm_with_tools.ainvoke(messages)
        messages.append(ai_msg)

        if not ai_msg.tool_calls:
            return str(ai_msg.content)

        for call in ai_msg.tool_calls:
            name, args = call["name"], call["args"]
            print(f"  [step {step}] {name}({args})")
            try:
                # ainvoke works uniformly for both async and sync @tool functions
                result = await TOOLS_BY_NAME[name].ainvoke(args)
            except Exception as exc:
                result = f"ToolError: {exc}"
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

    return "Stopped: reached max_steps."


async def main() -> None:
    queries = [
        "List all paid orders from the database, and check internal ticket INC-101.",
        "Fetch GitHub stats for 'langchain-ai/langchain' and check ticket INC-102.",
        "Fetch GitHub repo info for 'langchain-ai/nonexistent-repo-404-test' and report the result.",
    ]
    for idx, q in enumerate(queries, start=1):
        print(f"\n=== Query {idx}: {q} ===")
        print("Answer:", await run_agent(q))


if __name__ == "__main__":
    asyncio.run(main())
