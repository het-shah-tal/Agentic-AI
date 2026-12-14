# Topic Overview: Output Parsers & Structured Output

References:
- [LangChain Docs - Structured Output](https://docs.langchain.com/oss/python/langchain/structured-output)
- [LangChain OpenTutorial - 03 OutputParser](https://langchain-opentutorial.gitbook.io/langchain-opentutorial/03-outputparser)

---

## 1. Why Structured Output?
LLMs naturally return free-form text. Downstream code (APIs, databases, agents) needs predictable types (`dict`, `int`, `list`, Pydantic objects) instead of brittle string splitting.

## 2. Pydantic Models
- **What it is:** Python classes inheriting from `pydantic.BaseModel` with type hints and `Field(...)` metadata.
- **Role in LangChain:** Defines both the **schema** (field names, types, descriptions) sent to the LLM and the **runtime validator** that parses the response into a typed Python object.

## 3. JSON Schema
- **What it is:** A standard JSON specification (`type`, `properties`, `required`) describing the shape of a JSON object.
- **When to use it:** Useful when schemas are generated dynamically at runtime or shared across non-Python services without defining a Pydantic class.

## 4. Output Parsers vs `with_structured_output()`
| Approach | How It Works | Returns |
|---|---|---|
| **`PydanticOutputParser`** | Injects `get_format_instructions()` into the prompt, then parses & validates the text response | Pydantic model instance |
| **`JsonOutputParser`** | Injects JSON format instructions and parses the response into JSON | Python `dict` |
| **`llm.with_structured_output(Schema)`** | Uses the model provider's native structured output / tool-calling mode (no manual format instructions needed) | Pydantic model or `dict` (for JSON Schema) |

- **Rule of thumb:** Prefer `llm.with_structured_output(...)` when your provider supports it; fall back to `PydanticOutputParser` / `JsonOutputParser` when you need prompt-level control.

## 5. Validation
- Pydantic enforces types and constraints (e.g., `Field(ge=1, le=5)`).
- If the LLM (or caller) produces invalid data—like `rating=10` or a missing required field—Pydantic raises `ValidationError` (or LangChain raises `OutputParserException`), letting you catch, log, or retry safely.
