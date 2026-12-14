"""Output Parsers & Structured Output.

Covers:
1. PydanticOutputParser (format instructions + LCEL parsing)
2. JsonOutputParser (raw dict output)
3. llm.with_structured_output() with Pydantic & JSON Schema
4. Validation with Pydantic Field constraints & ValidationError handling
"""

import sys
from pathlib import Path

from langchain_core.output_parsers import JsonOutputParser, PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from llm import get_llm

llm = get_llm()


class BookReview(BaseModel):
    """Structured schema for a book review."""

    title: str = Field(description="Book title")
    rating: int = Field(ge=1, le=5, description="Book language complexity rating from 1 to 5. 1 means less complex, 5 means highest complex")
    summary: str = Field(description="One-sentence summary")


def pydantic_parser_demo() -> None:
    """Use PydanticOutputParser with format instructions injected into the prompt."""
    parser = PydanticOutputParser(pydantic_object=BookReview)
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "Return a book review.\n{format_instructions}"),
            ("human", "Book: {book}"),
        ]
    ).partial(format_instructions=parser.get_format_instructions())

    result: BookReview = (prompt | llm | parser).invoke({"book": "Clean Code"})
    print("1) PydanticOutputParser:", result)


def json_parser_demo() -> None:
    """Use JsonOutputParser to get a plain Python dict."""
    parser = JsonOutputParser(pydantic_object=BookReview)
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "Return valid JSON.\n{format_instructions}"),
            ("human", "Book: {book}"),
        ]
    ).partial(format_instructions=parser.get_format_instructions())

    result: dict = (prompt | llm | parser).invoke({"book": "The Pragmatic Programmer"})
    print("\n2) JsonOutputParser:", result)


def structured_output_pydantic_demo() -> None:
    """Modern approach: llm.with_structured_output(PydanticModel)."""
    structured_llm = llm.with_structured_output(BookReview)
    result: BookReview = structured_llm.invoke("Review the book 'Atomic Habits' in 1 sentence.")
    print("\n3) with_structured_output (Pydantic):", result)


def structured_output_json_schema_demo() -> None:
    """Use llm.with_structured_output() with an explicit JSON Schema dict."""
    schema = {
        "title": "MovieInfo",
        "description": "Basic movie details",
        "type": "object",
        "properties": {
            "title": {"type": "string", "description": "Movie title"},
            "year": {"type": "integer", "description": "Release year"},
        },
        "required": ["title", "year"],
    }
    structured_llm = llm.with_structured_output(schema)
    result = structured_llm.invoke("Give details for the movie Inception.")
    print("\n4) with_structured_output (JSON Schema):", result)


def validation_demo() -> None:
    """Demonstrate Pydantic validation catching out-of-range values."""
    print("\n5) Validation Demo:")
    try:
        BookReview(title="Test Book", rating=10, summary="Invalid rating > 5.")
    except ValidationError as exc:
        print("Caught ValidationError:", exc.errors()[0]["msg"])


if __name__ == "__main__":
    pydantic_parser_demo()
    json_parser_demo()
    structured_output_pydantic_demo()
    structured_output_json_schema_demo()
    validation_demo()
