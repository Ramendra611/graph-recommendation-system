"""Pydantic models for API responses and internal recommendation data."""

from typing import Any

from pydantic import BaseModel, Field


class ReasonPath(BaseModel):
    """A structured graph path explaining one recommendation signal."""

    type: str = Field(..., examples=["shared_genre"])
    weight: int = Field(..., ge=1)
    path: list[str]
    details: dict[str, Any] = Field(default_factory=dict)


class Recommendation(BaseModel):
    """A recommended movie with score and human-readable reasoning."""

    movie: str
    score: int
    reason: str
    paths: list[ReasonPath] = Field(
        default_factory=list,
        description="Structured graph paths used to generate the reason.",
    )


class RecommendationResponse(BaseModel):
    """Response returned by GET /recommend/{user_id}."""

    recommendations: list[Recommendation]
