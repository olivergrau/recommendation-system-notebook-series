from pydantic import BaseModel, Field
from typing import List, Dict, Tuple

# === Reranking ===
class RerankRequest(BaseModel):
    user_id: int
    candidate_item_ids: List[str]


class RerankResponse(BaseModel):
    user_id: int
    reranked_items: List[Tuple[str, float]]  # item_id, score

