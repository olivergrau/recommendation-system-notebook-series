from typing import List, Optional
from pydantic import BaseModel


# === Request schema (shared) ===
class RecommendRequest(BaseModel):
    user_id: int
    k: int = 10


# === Basic response: just item_id and score ===
class BasicRecommendation(BaseModel):
    item_id: str
    score: float


class RecommendBasicResponse(BaseModel):
    user_id: int
    recommendations: List[BasicRecommendation]


# === Enriched response: includes metadata ===
class EnrichedRecommendation(BaseModel):
    item_id: str
    score: float
    title: Optional[str]
    genres: Optional[List[str]]
    release_year: Optional[str]


class RecommendEnrichedResponse(BaseModel):
    user_id: int
    recommendations: List[EnrichedRecommendation]
