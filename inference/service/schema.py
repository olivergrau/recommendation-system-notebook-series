from pydantic import BaseModel, Field
from typing import List, Dict, Tuple

# === Retrieval ===

class RetrieveRequest(BaseModel):
    user_id: str = Field(..., description="User ID to generate recommendations for")
    k: int = Field(100, description="Number of items to retrieve")


class RetrieveResponse(BaseModel):
    user_id: str
    recommended_items: List[str]


class RetrieveScoredResponse(BaseModel):
    user_id: str
    recommended_items: List[Tuple[str, float]]  # (item_id, score)


class RetrieveBatchRequest(BaseModel):
    user_ids: List[str]
    k: int = Field(100, description="Number of items to retrieve per user")


class RetrieveBatchResponse(BaseModel):
    results: Dict[str, List[str]]  # user_id → list of item IDs

# === Reranking ===
class RerankRequest(BaseModel):
    user_id: int
    candidate_item_ids: List[str]


class RerankResponse(BaseModel):
    user_id: int
    reranked_items: List[Tuple[str, float]]  # item_id, score

