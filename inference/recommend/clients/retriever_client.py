import httpx
from typing import List


class RetrieverClient:
    def __init__(self, base_url: str = "http://retriever:8000"):
        self.base_url = base_url.rstrip("/")

    def retrieve(self, user_id: int, k: int) -> List[str]:
        try:
            response = httpx.get(f"{self.base_url}/retrieve/single", params={"user_id": user_id, "k": k})
            response.raise_for_status()
            data = response.json()
            return data.get("recommended_items", [])
        except Exception as e:
            raise RuntimeError(f"Retriever service failed: {str(e)}")
