"""Load a small curated recommendation graph into Neo4j.

Run from the project root:
    python scripts/ingest_data.py
"""

import os
from typing import Any

from dotenv import load_dotenv
from neo4j import GraphDatabase


USERS = [
    {"id": "u1", "name": "Asha"},
    {"id": "u2", "name": "Ben"},
    {"id": "u3", "name": "Carla"},
    {"id": "u4", "name": "Dev"},
    {"id": "u5", "name": "Ishaan"},
    {"id": "u6", "name": "Meera"},
]

MOVIES = [
    {
        "id": "m1",
        "title": "Inception",
        "year": 2010,
        "content_type": "Movie",
        "genres": ["Sci-Fi", "Thriller"],
        "actors": ["Leonardo DiCaprio", "Joseph Gordon-Levitt"],
        "director": "Christopher Nolan",
    },
    {
        "id": "m2",
        "title": "Interstellar",
        "year": 2014,
        "content_type": "Movie",
        "genres": ["Sci-Fi", "Drama"],
        "actors": ["Matthew McConaughey", "Anne Hathaway"],
        "director": "Christopher Nolan",
    },
    {
        "id": "m3",
        "title": "The Dark Knight",
        "year": 2008,
        "content_type": "Movie",
        "genres": ["Action", "Crime", "Drama"],
        "actors": ["Christian Bale", "Heath Ledger"],
        "director": "Christopher Nolan",
    },
    {
        "id": "m4",
        "title": "Shutter Island",
        "year": 2010,
        "content_type": "Movie",
        "genres": ["Thriller", "Mystery"],
        "actors": ["Leonardo DiCaprio", "Mark Ruffalo"],
        "director": "Martin Scorsese",
    },
    {
        "id": "m5",
        "title": "The Martian",
        "year": 2015,
        "content_type": "Movie",
        "genres": ["Sci-Fi", "Adventure", "Drama"],
        "actors": ["Matt Damon", "Jessica Chastain"],
        "director": "Ridley Scott",
    },
    {
        "id": "m6",
        "title": "Good Will Hunting",
        "year": 1997,
        "content_type": "Movie",
        "genres": ["Drama"],
        "actors": ["Matt Damon", "Robin Williams"],
        "director": "Gus Van Sant",
    },
    {
        "id": "m7",
        "title": "The Departed",
        "year": 2006,
        "content_type": "Movie",
        "genres": ["Crime", "Thriller", "Drama"],
        "actors": ["Leonardo DiCaprio", "Matt Damon"],
        "director": "Martin Scorsese",
    },
    {
        "id": "m8",
        "title": "3 Idiots",
        "year": 2009,
        "content_type": "Movie",
        "genres": ["Comedy", "Drama"],
        "actors": ["Aamir Khan", "R. Madhavan", "Sharman Joshi"],
        "director": "Rajkumar Hirani",
    },
    {
        "id": "m9",
        "title": "Dangal",
        "year": 2016,
        "content_type": "Movie",
        "genres": ["Sports", "Drama", "Biography"],
        "actors": ["Aamir Khan", "Fatima Sana Shaikh", "Sanya Malhotra"],
        "director": "Nitesh Tiwari",
    },
    {
        "id": "m10",
        "title": "Lagaan",
        "year": 2001,
        "content_type": "Movie",
        "genres": ["Sports", "Drama", "Historical"],
        "actors": ["Aamir Khan", "Gracy Singh"],
        "director": "Ashutosh Gowariker",
    },
    {
        "id": "m11",
        "title": "Gully Boy",
        "year": 2019,
        "content_type": "Movie",
        "genres": ["Drama", "Music"],
        "actors": ["Ranveer Singh", "Alia Bhatt"],
        "director": "Zoya Akhtar",
    },
    {
        "id": "m12",
        "title": "Sacred Games",
        "year": 2018,
        "content_type": "TV Show",
        "genres": ["Crime", "Thriller", "Drama"],
        "actors": ["Saif Ali Khan", "Nawazuddin Siddiqui", "Radhika Apte"],
        "director": "Anurag Kashyap",
    },
    {
        "id": "m13",
        "title": "Delhi Crime",
        "year": 2019,
        "content_type": "TV Show",
        "genres": ["Crime", "Drama"],
        "actors": ["Shefali Shah", "Rasika Dugal", "Rajesh Tailang"],
        "director": "Richie Mehta",
    },
    {
        "id": "m14",
        "title": "Panchayat",
        "year": 2020,
        "content_type": "TV Show",
        "genres": ["Comedy", "Drama"],
        "actors": ["Jitendra Kumar", "Neena Gupta", "Raghubir Yadav"],
        "director": "Deepak Kumar Mishra",
    },
]

LIKES = [
    {"user_id": "u1", "movie_id": "m1"},
    {"user_id": "u1", "movie_id": "m4"},
    {"user_id": "u2", "movie_id": "m1"},
    {"user_id": "u2", "movie_id": "m2"},
    {"user_id": "u2", "movie_id": "m5"},
    {"user_id": "u3", "movie_id": "m3"},
    {"user_id": "u3", "movie_id": "m7"},
    {"user_id": "u4", "movie_id": "m5"},
    {"user_id": "u4", "movie_id": "m6"},
    {"user_id": "u5", "movie_id": "m8"},
    {"user_id": "u5", "movie_id": "m9"},
    {"user_id": "u5", "movie_id": "m14"},
    {"user_id": "u6", "movie_id": "m11"},
    {"user_id": "u6", "movie_id": "m12"},
    {"user_id": "u6", "movie_id": "m13"},
]


CONSTRAINTS = [
    "CREATE CONSTRAINT user_id IF NOT EXISTS FOR (u:User) REQUIRE u.id IS UNIQUE",
    "CREATE CONSTRAINT movie_id IF NOT EXISTS FOR (m:Movie) REQUIRE m.id IS UNIQUE",
    "CREATE CONSTRAINT genre_name IF NOT EXISTS FOR (g:Genre) REQUIRE g.name IS UNIQUE",
    "CREATE CONSTRAINT actor_name IF NOT EXISTS FOR (a:Actor) REQUIRE a.name IS UNIQUE",
    "CREATE CONSTRAINT director_name IF NOT EXISTS FOR (d:Director) REQUIRE d.name IS UNIQUE",
]


def clear_graph(tx: Any) -> None:
    """Delete existing demo data so repeated ingest runs are deterministic."""

    tx.run("MATCH (n) DETACH DELETE n")


def create_constraints(tx: Any) -> None:
    """Create uniqueness constraints used by MERGE operations."""

    for query in CONSTRAINTS:
        tx.run(query)


def ingest_users(tx: Any) -> None:
    """Create User nodes."""

    tx.run(
        """
        UNWIND $users AS user
        MERGE (u:User {id: user.id})
        SET u.name = user.name
        """,
        users=USERS,
    )


def ingest_movies(tx: Any) -> None:
    """Create Movie, Genre, Actor, and Director nodes with relationships."""

    tx.run(
        """
        UNWIND $movies AS movie
        MERGE (m:Movie {id: movie.id})
        SET m.title = movie.title,
            m.year = movie.year,
            m.content_type = movie.content_type

        MERGE (d:Director {name: movie.director})
        MERGE (m)-[:DIRECTED_BY]->(d)

        WITH m, movie
        UNWIND movie.genres AS genre_name
        MERGE (g:Genre {name: genre_name})
        MERGE (m)-[:BELONGS_TO_GENRE]->(g)

        WITH m, movie
        UNWIND movie.actors AS actor_name
        MERGE (a:Actor {name: actor_name})
        MERGE (a)-[:ACTED_IN]->(m)
        """,
        movies=MOVIES,
    )


def ingest_likes(tx: Any) -> None:
    """Create User to Movie LIKES relationships."""

    tx.run(
        """
        UNWIND $likes AS like
        MATCH (u:User {id: like.user_id})
        MATCH (m:Movie {id: like.movie_id})
        MERGE (u)-[:LIKES]->(m)
        """,
        likes=LIKES,
    )


def main() -> None:
    """Connect to Neo4j and load the sample graph."""

    load_dotenv()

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
            session.execute_write(ingest_users)
            session.execute_write(ingest_movies)
            session.execute_write(ingest_likes)

    print(
        f"Loaded {len(USERS)} users, {len(MOVIES)} movies, and "
        f"{len(LIKES)} likes into Neo4j database '{database}'."
    )


if __name__ == "__main__":
    main()
