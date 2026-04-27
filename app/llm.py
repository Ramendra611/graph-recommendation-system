"""LLM-backed explanation generation with a deterministic fallback."""

import json
import os
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()

DEFAULT_EXPLANATION_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")


def format_reason_locally(movie_title: str, paths: list[dict[str, Any]]) -> str:
    """Create a readable explanation without calling an LLM.

    This keeps the API useful in local development when OPENAI_API_KEY is not
    configured or the OpenAI request fails.
    """

    if not paths:
        return f"{movie_title} was recommended because it is connected to your graph activity."

    fragments: list[str] = []
    for reason in paths[:4]:
        reason_type = reason.get("type")
        details = reason.get("details", {})

        if reason_type == "shared_genre":
            fragments.append(
                f"it shares the {details.get('genre')} genre with "
                f"{details.get('liked_movie')}, which you liked"
            )
        elif reason_type == "same_director":
            fragments.append(
                f"it is directed by {details.get('director')}, who also directed "
                f"{details.get('liked_movie')}"
            )
        elif reason_type == "same_actor":
            fragments.append(
                f"it features {details.get('actor')}, who also appears in "
                f"{details.get('liked_movie')}"
            )
        elif reason_type == "similar_user":
            fragments.append(
                f"{details.get('similar_user')} liked both "
                f"{details.get('liked_movie')} and this movie"
            )

    if not fragments:
        return f"{movie_title} has multiple graph connections to movies you liked."

    return f"{movie_title} is recommended because " + "; ".join(fragments) + "."


def explain_recommendation(movie_title: str, paths: list[dict[str, Any]]) -> str:
    """Convert graph reasoning paths into a natural language explanation.

    The function uses the OpenAI Responses API when OPENAI_API_KEY is present.
    It falls back to local formatting if credentials are absent or if the API
    request fails, so recommendations remain available in every environment.
    """

    if not os.getenv("OPENAI_API_KEY"):
        return format_reason_locally(movie_title, paths)

    client = OpenAI()
    prompt = {
        "movie": movie_title,
        "reasoning_paths": paths,
        "task": (
            "Write one concise recommendation explanation for an end user. "
            "Mention the strongest graph signals and avoid technical jargon."
        ),
    }

    try:
        response = client.responses.create(
            model=DEFAULT_EXPLANATION_MODEL,
            instructions=(
                "You explain graph-based movie recommendations in plain English. "
                "Be specific, concise, and truthful to the supplied paths only."
            ),
            input=json.dumps(prompt, ensure_ascii=False),
            max_output_tokens=160,
        )
        return response.output_text.strip()
    except Exception:
        return format_reason_locally(movie_title, paths)
