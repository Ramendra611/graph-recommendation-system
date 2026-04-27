"""FastAPI application for graph-based movie recommendations."""

from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException
from neo4j import Session

from app.db import close_driver, get_session
from app.models import RecommendationResponse
from app.recommender import recommend_movies, user_exists


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Close database resources when the API process shuts down."""

    yield
    close_driver()


app = FastAPI(
    title="Graph Recommendation System",
    description=(
        "Explainable movie recommendations using FastAPI, Neo4j graph paths, "
        "and optional OpenAI-generated natural language reasons."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, str]:
    """Lightweight health check endpoint."""

    return {"status": "ok"}


@app.get("/recommend/{user_id}", response_model=RecommendationResponse)
def get_recommendations(
    user_id: str,
    session: Session = Depends(get_session),
) -> RecommendationResponse:
    """Return the top five movie recommendations for a user."""

    if not user_exists(session, user_id):
        raise HTTPException(status_code=404, detail=f"User '{user_id}' was not found")

    recommendations = recommend_movies(session=session, user_id=user_id, limit=5)
    return RecommendationResponse(recommendations=recommendations)
