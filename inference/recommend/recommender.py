from typing import List, Tuple

from inference.recommend.clients.retriever_client import RetrieverClient
from inference.recommend.clients.reranker_client import RerankerClient
from inference.recommend.postprocessor import PostProcessor


class RecommendationService:
    def __init__(
        self,
        retriever_client: RetrieverClient,
        reranker_client: RerankerClient,
        postprocessor: PostProcessor
    ):
        self.retriever = retriever_client
        self.reranker = reranker_client
        self.postprocessor = postprocessor

    def recommend(self, user_id: int, k: int) -> List[Tuple[str, float]]:
        # Step 1: Retrieve candidate item IDs
        candidate_items = self.retriever.retrieve(user_id=user_id, k=k)
        if not candidate_items:
            raise ValueError(f"No candidate items retrieved for user {user_id}.")

        # Step 2: Rerank the candidates
        scored_items = self.reranker.rerank(user_id=user_id, candidate_item_ids=candidate_items)

        if not scored_items:
            raise ValueError(f"No reranked items returned for user {user_id}.")

        # Step 3: Apply postprocessing rules
        final_items = self.postprocessor.apply(scored_items, user_id=user_id)

        return final_items
