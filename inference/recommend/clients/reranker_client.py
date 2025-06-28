import httpx
from typing import List, Tuple


class RerankerClient:
    def __init__(self, base_url: str = "http://localhost:8002"):
        self.base_url = base_url.rstrip("/")

    def rerank(self, user_id: int, candidate_item_ids: List[str]) -> List[Tuple[str, float]]:
        try:
            payload = {
                "user_id": user_id,
                "candidate_item_ids": candidate_item_ids
            }
            response = httpx.post(f"{self.base_url}/rerank/with_scores", json=payload)
            response.raise_for_status()
            data = response.json()
            return data.get("reranked_items", [])
        except Exception as e:
            raise RuntimeError(f"Reranker service failed: {str(e)}")
