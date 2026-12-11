"""Structured AI query processor using the OpenAI Chat Completions API."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import NoReturn

from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    AuthenticationError,
    OpenAI,
)
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator


MAX_QUESTION_LENGTH = 4_000
MAX_COMPLETION_TOKENS = 700


class QueryRequest(BaseModel):
    """A validated user question."""

    question: str = Field(max_length=MAX_QUESTION_LENGTH)

    @field_validator("question", mode="before")
    @classmethod
    def validate_question(cls, value: object) -> str:
        if not isinstance(value, str):
            raise ValueError("Question must be text.")

        question = value.strip()
        if not question:
            raise ValueError("Question cannot be empty or whitespace-only.")
        return question


class QueryResponse(BaseModel):
    """The structured answer returned by the model."""

    model_config = ConfigDict(extra="forbid")

    topic: str
    answer: str
    key_points: list[str]


class ModelOutputError(ValueError):
    """Raised when the model response cannot be validated."""


def parse_query_response(raw_json: str) -> QueryResponse:
    """Parse and validate a model response as structured JSON."""
    try:
        return QueryResponse.model_validate_json(raw_json)
    except ValidationError as exc:
        raise ModelOutputError(
            "The model response is invalid JSON or does not match the required "
            f"structure: {exc}"
        ) from exc


def build_messages(question: str) -> list[dict[str, str]]:
    """Build the only messages sent for this request."""
    return [
        {
            "role": "system",
            "content": (
                "You answer the user's question and return only a JSON object with "
                "exactly these fields: topic (string), answer (string), and "
                "key_points (an array of strings). Do not add Markdown or any "
                "text outside the JSON object."
            ),
        },
        {"role": "user", "content": question},
    ]


def create_client() -> OpenAI:
    """Create an OpenAI client after checking required configuration."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or not api_key.strip():
        raise RuntimeError(
            "OPENAI_API_KEY is missing. Add it to a local .env file "
            "(see .env.example)."
        )
    return OpenAI(api_key=api_key)


def process_query(question: str) -> QueryResponse:
    """Validate input, call the model, and validate its structured response."""
    request = QueryRequest(question=question)
    client = create_client()
    model = os.getenv("OPENAI_MODEL", "gpt-6-luna").strip() or "gpt-6-luna"

    try:
        completion = client.chat.completions.create(
            model=model,
            messages=build_messages(request.question),
            response_format={"type": "json_object"},
            max_completion_tokens=MAX_COMPLETION_TOKENS,
        )
    except AuthenticationError as exc:
        raise RuntimeError(
            "OpenAI authentication failed. Check OPENAI_API_KEY."
        ) from exc
    except APIConnectionError as exc:
        raise RuntimeError(
            "Could not connect to OpenAI. Check your network connection."
        ) from exc
    except APIStatusError as exc:
        raise RuntimeError(
            f"OpenAI API request failed with status {exc.status_code}: "
            f"{exc.message}"
        ) from exc
    except APIError as exc:
        raise RuntimeError(f"OpenAI API request failed: {exc}") from exc

    raw_response = completion.choices[0].message.content
    if raw_response is None:
        raise RuntimeError("OpenAI returned an empty response.")

    return parse_query_response(raw_response)


def display_result(result: QueryResponse) -> None:
    """Display a validated response in a readable format."""
    print("\nValidated response")
    print(f"Topic: {result.topic}")
    print(f"Answer: {result.answer}")
    print("Key points:")
    for point in result.key_points:
        print(f"- {point}")


def fail(message: str) -> NoReturn:
    """Print a user-facing error and exit."""
    print(f"Error: {message}", file=sys.stderr)
    raise SystemExit(1)


def main() -> None:
    load_dotenv(Path(__file__).resolve().parent / ".env")

    try:
        question = input("Enter your question: ")
        result = process_query(question)
    except ValidationError as exc:
        fail(f"Invalid question: {exc.errors(include_url=False)[0]['msg']}")
    except ModelOutputError as exc:
        fail(f"Invalid model output: {exc}")
    except RuntimeError as exc:
        fail(str(exc))

    display_result(result)


if __name__ == "__main__":
    main()
