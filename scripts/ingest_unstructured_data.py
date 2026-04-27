"""Create a knowledge graph from unstructured movie articles using an LLM.

The script starts from article-like prose, asks an LLM to extract structured
entities, validates that extraction with Pydantic, then writes the resulting
knowledge graph to Neo4j.

Run from the project root:
    python scripts/ingest_unstructured_data.py --dry-run
    python scripts/ingest_unstructured_data.py

Required:
    OPENAI_API_KEY must be set in .env or the shell.
"""

import hashlib
import json
import os
import sys
from typing import Any, Literal

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, ConfigDict, field_validator


UNSTRUCTURED_ARTICLES = [
    """
    Streaming Notebook: Inception is a 2010 Movie directed by Christopher Nolan.
    It stars Leonardo DiCaprio and Joseph Gordon-Levitt. Viewers usually tag it
    as Sci-Fi and Thriller because the story moves through dream layers and
    high-stakes heist tension.
    """,
    """
    Weekend Picks: Interstellar is a 2014 Movie directed by Christopher Nolan.
    Matthew McConaughey and Anne Hathaway star in the film. The catalog team
    describes it as Sci-Fi, Drama, and Adventure.
    """,
    """
    Indian Cinema Guide: 3 Idiots is a 2009 Movie directed by Rajkumar Hirani.
    The cast includes Aamir Khan, Madhavan, and Sharman Joshi. The article
    calls it Comedy and Drama, with an emotional college-life story.
    """,
    """
    Sports Drama Roundup: Dangal is a 2016 Movie directed by Nitesh Tiwari.
    Aamir Khan, Fatima Sana Shaikh, and Sanya Malhotra star in this Biography,
    Sports, and Drama title about wrestling and family ambition.
    """,
    """
    Classic Indian Films: Lagaan is a 2001 Movie directed by Ashutosh Gowariker.
    It stars Aamir Khan and Gracy Singh. Critics often list its genres as
    Historical, Sports, and Drama.
    """,
    """
    Music Stories: Gully Boy is a 2019 Movie directed by Zoya Akhtar. Ranveer
    Singh and Alia Bhatt star in the title, which blends Drama and Music through
    Mumbai hip-hop culture.
    """,
    """
    Crime Series Watchlist: Sacred Games is a 2018 TV Show directed by Anurag
    Kashyap. It stars Saif Ali Khan, Nawazuddin Siddiqui, and Radhika Apte.
    Reviewers describe the show as Crime, Thriller, and Drama.
    """,
    """
    Investigative TV Notes: Delhi Crime is a 2019 TV Show directed by Richie
    Mehta. Shefali Shah, Rasika Dugal, and Rajesh Tailang star in the series.
    It is commonly categorized as Crime and Drama.
    """,
    """
    Comfort Viewing: Panchayat is a 2020 TV Show directed by Deepak Kumar
    Mishra. The cast includes Jitendra Kumar, Neena Gupta, and Raghubir Yadav.
    The show is known for Comedy and Drama set around village administration.
    """,
    """
    User Activity Digest: Asha liked Inception and 3 Idiots. Ben liked
    Interstellar and Dangal. Carla liked Sacred Games and Delhi Crime. Dev
    liked Gully Boy and Panchayat. Meera liked Lagaan and Dangal.
    """,
]


class LLMTitle(BaseModel):
    """Title facts extracted directly from unstructured text by the LLM."""

    model_config = ConfigDict(extra="forbid")

    title: str
    year: int
    content_type: Literal["Movie", "TV Show"]
    director: str
    actors: list[str]
    genres: list[str]

    @field_validator("title", "director")
    @classmethod
    def clean_text(cls, value: str) -> str:
        """Trim extracted scalar strings."""

        return value.strip()

    @field_validator("actors", "genres")
    @classmethod
    def clean_list(cls, values: list[str]) -> list[str]:
        """Trim, deduplicate, and drop empty list values."""

        cleaned: list[str] = []
        seen: set[str] = set()
        for value in values:
            normalized = value.strip()
            key = normalized.lower()
            if normalized and key not in seen:
                cleaned.append(normalized)
                seen.add(key)
        return cleaned


class LLMUserPreference(BaseModel):
    """User preference facts extracted directly from unstructured text."""

    model_config = ConfigDict(extra="forbid")

    user_name: str
    liked_titles: list[str]

    @field_validator("user_name")
    @classmethod
    def clean_user_name(cls, value: str) -> str:
        """Trim extracted user names."""

        return value.strip()

    @field_validator("liked_titles")
    @classmethod
    def clean_liked_titles(cls, values: list[str]) -> list[str]:
        """Trim and deduplicate liked title names."""

        cleaned: list[str] = []
        seen: set[str] = set()
        for value in values:
            normalized = value.strip()
            key = normalized.lower()
            if normalized and key not in seen:
                cleaned.append(normalized)
                seen.add(key)
        return cleaned


class LLMExtraction(BaseModel):
    """Complete LLM extraction payload before graph IDs are assigned."""

    model_config = ConfigDict(extra="forbid")

    titles: list[LLMTitle]
    user_preferences: list[LLMUserPreference]


class ExtractedTitle(LLMTitle):
    """Movie or TV show ready to be written to Neo4j."""

    id: str


class ExtractedUser(BaseModel):
    """User node ready to be written to Neo4j."""

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str


class ExtractedLike(BaseModel):
    """User-to-title relationship ready to be written to Neo4j."""

    model_config = ConfigDict(extra="forbid")

    user_id: str
    movie_id: str


class GraphExtraction(BaseModel):
    """Validated graph-shaped extraction used by the ingestion step."""

    model_config = ConfigDict(extra="forbid")

    titles: list[ExtractedTitle]
    users: list[ExtractedUser]
    likes: list[ExtractedLike]


def stable_id(prefix: str, value: str) -> str:
    """Create a repeatable short ID for extracted graph entities."""

    digest = hashlib.sha1(value.lower().encode("utf-8")).hexdigest()[:10]
    return f"{prefix}_{digest}"


def compact_articles(articles: list[str]) -> str:
    """Combine source documents into one compact extraction prompt."""

    return "\n\n".join(
        f"ARTICLE {index}: {' '.join(article.split())}"
        for index, article in enumerate(articles, start=1)
    )


def require_openai_key() -> None:
    """Fail early with a helpful message when LLM extraction cannot run."""

    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY is required for LLM-based unstructured ingestion. "
            "Add it to .env or export it in your shell."
        )


def extract_with_llm(articles: list[str]) -> LLMExtraction:
    """Use OpenAI to extract structured entities from unstructured prose."""

    require_openai_key()

    client = OpenAI()
    model = os.getenv(
        "OPENAI_EXTRACTION_MODEL",
        os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
    )
    source_text = compact_articles(articles)

    response = client.responses.create(
        model=model,
        instructions=(
            "Extract a movie recommendation knowledge graph from the supplied "
            "articles. Only use facts explicitly present in the text. Return "
            "titles with title, year, content_type, director, actors, and "
            "genres. Return user preferences with user_name and liked_titles. "
            "Do not invent missing facts."
        ),
        input=source_text,
        text={
            "format": {
                "type": "json_schema",
                "name": "movie_graph_extraction",
                "schema": LLMExtraction.model_json_schema(),
                "strict": True,
            }
        },
    )

    return LLMExtraction.model_validate_json(response.output_text)


def build_graph_extraction(extraction: LLMExtraction) -> GraphExtraction:
    """Resolve extracted names into stable graph IDs and relationship records."""

    titles_by_name: dict[str, ExtractedTitle] = {}
    for title in extraction.titles:
        title_id = stable_id("m", title.title)
        titles_by_name[title.title.lower()] = ExtractedTitle(
            id=title_id,
            **title.model_dump(),
        )

    users_by_name: dict[str, ExtractedUser] = {}
    likes_by_key: dict[tuple[str, str], ExtractedLike] = {}

    for preference in extraction.user_preferences:
        user_id = stable_id("u", preference.user_name)
        users_by_name[preference.user_name.lower()] = ExtractedUser(
            id=user_id,
            name=preference.user_name,
        )

        for liked_title in preference.liked_titles:
            title = titles_by_name.get(liked_title.lower())
            if not title:
                continue
            likes_by_key[(user_id, title.id)] = ExtractedLike(
                user_id=user_id,
                movie_id=title.id,
            )

    return GraphExtraction(
        titles=list(titles_by_name.values()),
        users=list(users_by_name.values()),
        likes=list(likes_by_key.values()),
    )


CONSTRAINTS = [
    "CREATE CONSTRAINT user_id IF NOT EXISTS FOR (u:User) REQUIRE u.id IS UNIQUE",
    "CREATE CONSTRAINT movie_id IF NOT EXISTS FOR (m:Movie) REQUIRE m.id IS UNIQUE",
    "CREATE CONSTRAINT genre_name IF NOT EXISTS FOR (g:Genre) REQUIRE g.name IS UNIQUE",
    "CREATE CONSTRAINT actor_name IF NOT EXISTS FOR (a:Actor) REQUIRE a.name IS UNIQUE",
    "CREATE CONSTRAINT director_name IF NOT EXISTS FOR (d:Director) REQUIRE d.name IS UNIQUE",
]


def clear_graph(tx: Any) -> None:
    """Delete existing demo data so the generated graph is deterministic."""

    tx.run("MATCH (n) DETACH DELETE n")


def create_constraints(tx: Any) -> None:
    """Create uniqueness constraints for graph entities."""

    for query in CONSTRAINTS:
        tx.run(query)


def ingest_users(tx: Any, users: list[ExtractedUser]) -> None:
    """Create User nodes extracted from unstructured activity text."""

    tx.run(
        """
        UNWIND $users AS user
        MERGE (u:User {id: user.id})
        SET u.name = user.name
        """,
        users=[user.model_dump() for user in users],
    )


def ingest_titles(tx: Any, titles: list[ExtractedTitle]) -> None:
    """Create content, entity, and relationship nodes from extracted facts."""

    tx.run(
        """
        UNWIND $titles AS title
        MERGE (m:Movie {id: title.id})
        SET m.title = title.title,
            m.year = title.year,
            m.content_type = title.content_type,
            m.source = "llm_unstructured_articles"

        MERGE (d:Director {name: title.director})
        MERGE (m)-[:DIRECTED_BY]->(d)

        WITH m, title
        UNWIND title.genres AS genre_name
        MERGE (g:Genre {name: genre_name})
        MERGE (m)-[:BELONGS_TO_GENRE]->(g)

        WITH m, title
        UNWIND title.actors AS actor_name
        MERGE (a:Actor {name: actor_name})
        MERGE (a)-[:ACTED_IN]->(m)
        """,
        titles=[title.model_dump() for title in titles],
    )


def ingest_likes(tx: Any, likes: list[ExtractedLike]) -> None:
    """Create LIKES relationships extracted from unstructured activity text."""

    tx.run(
        """
        UNWIND $likes AS like
        MATCH (u:User {id: like.user_id})
        MATCH (m:Movie {id: like.movie_id})
        MERGE (u)-[:LIKES]->(m)
        """,
        likes=[like.model_dump() for like in likes],
    )


def main() -> None:
    """Extract entities with an LLM and load the resulting graph into Neo4j."""

    load_dotenv()
    graph = build_graph_extraction(extract_with_llm(UNSTRUCTURED_ARTICLES))

    if "--dry-run" in sys.argv:
        print(json.dumps(graph.model_dump(), indent=2))
        return

    from neo4j import GraphDatabase

    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    user = os.getenv("NEO4J_USER", "neo4j")
    password = os.getenv("NEO4J_PASSWORD", "password")
    database = os.getenv("NEO4J_DATABASE", "neo4j")

    driver = GraphDatabase.driver(uri, auth=(user, password))
    with driver:
        driver.verify_connectivity()
        with driver.session(database=database) as session:
            session.execute_write(clear_graph)
            session.execute_write(create_constraints)
            session.execute_write(ingest_titles, graph.titles)
            session.execute_write(ingest_users, graph.users)
            session.execute_write(ingest_likes, graph.likes)

    print(
        f"Extracted and loaded {len(graph.titles)} titles, {len(graph.users)} "
        f"users, and {len(graph.likes)} likes into Neo4j database '{database}'."
    )


if __name__ == "__main__":
    main()
