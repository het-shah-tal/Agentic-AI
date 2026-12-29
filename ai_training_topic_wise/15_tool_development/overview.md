# Topic Overview: Tool Development

---

## 1. Async REST API Tools (`httpx.AsyncClient`)
- **Non-blocking I/O:** Defining `@tool async def ...` lets the agent await HTTP calls (`await tool.ainvoke(...)`) without freezing the event loop.
- **Timeouts & Error Handling:** Always set `timeout=5.0` and catch `TimeoutException`, `HTTPStatusError` (e.g., 404/500), and `RequestError`, returning a readable `APIError` string instead of crashing the agent.

## 2. Read-Only SQL Tools (SQLite)
- **Guardrails first:** Enforce both a `SELECT`-only prefix check and a keyword blocklist (`INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `CREATE`, `REPLACE`, `PRAGMA`, `ATTACH`), plus reject multi-statement `;` queries.
- **Return errors safely:** Catch `sqlite3.Error` and return `SQLError` so the LLM can adjust invalid column/table names and retry.

## 3. Internal-System Tools (`tickets.json`)
- Wrap internal data sources (ticketing, CRM, HR, config files) behind narrow, read-only functions like `get_ticket_status(ticket_id)` so the LLM never touches raw file paths or credentials directly.

## 4. Uniform Sync + Async Execution
- LangChain's `await tool.ainvoke(args)` works on **both** `async def` and regular `def` tools, keeping the agent loop clean.
