# Topic Overview: Prompt Templates & Chat Prompt Templates

Reference: [LangChain OpenTutorial - PromptTemplate](https://langchain-opentutorial.gitbook.io/langchain-opentutorial/02-prompt/01-prompttemplate)

---

## 1. `PromptTemplate` & `partial_variables`
- **What it is:** A reusable string template with `{variable}` placeholders instead of hardcoded f-strings.
- **Why it matters:** Separates prompt structure from runtime inputs and plugs directly into LCEL chains (`prompt | llm | parser`).
- **`partial_variables`:** Pre-fills variables ahead of time—either static values or dynamic callables (like today's date via `lambda: ...`).

## 2. `ChatPromptTemplate` & System Prompts
- **What it is:** Builds structured message lists using role tuples: `("system", ...)`, `("human", ...)`, `("ai", ...)`.
- **System prompts:** Set global rules, tone, constraints, and output format before the user speaks.
- **`MessagesPlaceholder`:** Reserves a slot in the message list to inject variable-length chat history (`HumanMessage` / `AIMessage` objects) at runtime.

## 3. Role Prompting
- **What it is:** Assigning a specific persona or expertise in the system prompt (e.g., *"concise backend mentor"* vs. *"kindergarten teacher"*).
- **Key takeaway:** Role prompting shifts vocabulary, depth, and framing without changing the user's question.

## 4. Few-Shot Prompting
- **What it is:** Showing the model 2–5 input/output examples before asking it to handle a new input.
- **In LangChain:** Use `FewShotChatMessagePromptTemplate` with `("human", ...)` and `("ai", ...)` pairs inside a `ChatPromptTemplate`.
- **Key takeaway:** Examples are the fastest way to enforce strict formatting, classification labels, or tone without writing long rules.

## 5. Prompt Engineering Patterns
- **Persona + Constraints + Output Format:** Combine *who* the model is, *what not to do / limits*, and *exact structure* (e.g., 2 bullet points).
- **Delimiters (`<text>...</text>`):** Wrap untrusted or raw input in tags so the model treats it as data, not instructions (reduces prompt injection).
- **Chain-of-Thought:** Ask for step-by-step reasoning before the final answer on multi-step logic/math tasks.
- **Critique-and-Refine:** Chain a second prompt to review and improve an initial draft.
