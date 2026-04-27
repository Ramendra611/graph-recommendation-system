"""Recommendation query and explanation assembly."""

from typing import Any

from neo4j import Session

from app.llm import explain_recommendation


RECOMMENDATION_QUERY = """
MATCH (u:User {id: $user_id})
MATCH (candidate:Movie)
WHERE NOT (u)-[:LIKES]->(candidate)

CALL {
    WITH u, candidate
    MATCH (u)-[:LIKES]->(liked:Movie)-[:BELONGS_TO_GENRE]->(g:Genre)
          <-[:BELONGS_TO_GENRE]-(candidate)
    RETURN collect(DISTINCT {
        type: "shared_genre",
        weight: 2,
        path: [u.name, "LIKES", liked.title, "BELONGS_TO_GENRE", g.name,
               "BELONGS_TO_GENRE", candidate.title],
        details: {
            liked_movie: liked.title,
            genre: g.name
        }
    }) AS genre_reasons
}

CALL {
    WITH u, candidate
    MATCH (u)-[:LIKES]->(liked:Movie)-[:DIRECTED_BY]->(d:Director)
    MATCH (candidate)-[:DIRECTED_BY]->(d)
    RETURN collect(DISTINCT {
        type: "same_director",
        weight: 3,
        path: [u.name, "LIKES", liked.title, "DIRECTED_BY", d.name,
               "DIRECTED", candidate.title],
        details: {
            liked_movie: liked.title,
            director: d.name
        }
    }) AS director_reasons
}

CALL {
    WITH u, candidate
    MATCH (u)-[:LIKES]->(liked:Movie)<-[:ACTED_IN]-(a:Actor)
    MATCH (a)-[:ACTED_IN]->(candidate)
    RETURN collect(DISTINCT {
        type: "same_actor",
        weight: 2,
        path: [u.name, "LIKES", liked.title, "ACTED_IN", a.name,
               "ACTED_IN", candidate.title],
        details: {
            liked_movie: liked.title,
            actor: a.name
        }
    }) AS actor_reasons
}

CALL {
    WITH u, candidate
    MATCH (u)-[:LIKES]->(liked:Movie)<-[:LIKES]-(similar:User)
    MATCH (similar)-[:LIKES]->(candidate)
    WHERE similar <> u
    RETURN collect(DISTINCT {
        type: "similar_user",
        weight: 3,
        path: [u.name, "LIKES", liked.title, "LIKED_BY", similar.name,
               "LIKES", candidate.title],
        details: {
            liked_movie: liked.title,
            similar_user: similar.name
        }
    }) AS user_reasons
}

WITH candidate, genre_reasons + director_reasons + actor_reasons + user_reasons AS reasons
WITH candidate, reasons,
     reduce(score = 0, reason IN reasons | score + reason.weight) AS score
WHERE score > 0
RETURN candidate.id AS movie_id,
       candidate.title AS movie,
       candidate.year AS year,
       score,
       reasons[0..8] AS paths
ORDER BY score DESC, movie ASC
LIMIT $limit
"""


def recommend_movies(session: Session, user_id: str, limit: int = 5) -> list[dict[str, Any]]:
    """Return scored, explainable movie recommendations for one user."""

    records = session.run(RECOMMENDATION_QUERY, user_id=user_id, limit=limit)
    recommendations: list[dict[str, Any]] = []

    for record in records:
        paths = list(record["paths"] or [])
        movie_title = record["movie"]
        recommendations.append(
            {
                "movie": movie_title,
                "score": int(record["score"]),
                "reason": explain_recommendation(movie_title, paths),
                "paths": paths,
            }
        )

    return recommendations


def user_exists(session: Session, user_id: str) -> bool:
    """Check whether a user node exists before trying to recommend movies."""

    result = session.run(
        "MATCH (u:User {id: $user_id}) RETURN count(u) > 0 AS exists",
        user_id=user_id,
    )
    return bool(result.single()["exists"])
