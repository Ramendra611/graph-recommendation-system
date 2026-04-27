"""Neo4j connection management for the recommendation service."""

from functools import lru_cache
import os
from typing import Generator

from dotenv import load_dotenv
from neo4j import Driver, GraphDatabase


load_dotenv()


class Neo4jConnectionError(RuntimeError):
    """Raised when the application cannot communicate with Neo4j."""


@lru_cache(maxsize=1)
def get_driver() -> Driver:
    """Create and cache a Neo4j driver from environment variables.

    Expected environment variables:
    - NEO4J_URI: bolt URI, for example bolt://localhost:7687
    - NEO4J_USER: database username
    - NEO4J_PASSWORD: database password
    - NEO4J_DATABASE: optional database name, defaults to neo4j
    """

    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    user = os.getenv("NEO4J_USER", "neo4j")
    password = os.getenv("NEO4J_PASSWORD", "password")

    driver = GraphDatabase.driver(uri, auth=(user, password))
    try:
        driver.verify_connectivity()
    except Exception as exc:  # pragma: no cover - depends on local Neo4j.
        raise Neo4jConnectionError(
            "Could not connect to Neo4j. Check NEO4J_URI, NEO4J_USER, "
            "NEO4J_PASSWORD, and that the database is running."
        ) from exc

    return driver


def get_database_name() -> str:
    """Return the configured Neo4j database name."""

    return os.getenv("NEO4J_DATABASE", "neo4j")


def get_session() -> Generator:
    """Yield a Neo4j session for FastAPI dependency injection."""

    driver = get_driver()
    with driver.session(database=get_database_name()) as session:
        yield session


def close_driver() -> None:
    """Close the cached Neo4j driver, used during application shutdown."""

    if get_driver.cache_info().currsize:
        get_driver().close()
        get_driver.cache_clear()
