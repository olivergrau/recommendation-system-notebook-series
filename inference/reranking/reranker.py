from typing import List, Tuple
import torch

from inference.reranking.inference_utils import prepare_user_item_sequence
from inference.reranking.user_history.service import UserHistoryService
from inference.models.sasrec.model import SASRec  # adjust as needed


class SASRecReranker:
    def __init__(
        self,
        model: SASRec,
        item2idx: dict,
        history_service: UserHistoryService,
        max_seq_len: int = 80,
        device: str = "cpu"
    ):
        self.model = model
        self.item2idx = item2idx
        self.history_service = history_service
        self.max_seq_len = max_seq_len
        self.device = device

    def rerank(
        self,
        user_id: int,
        candidate_item_ids: List[str]
    ) -> List[Tuple[str, float]]:
        """
        Rerank candidate items based on user history using SASRec.

        Args:
            user_id (int): ID of the user
            candidate_item_ids (List[str]): item IDs to rerank

        Returns:
            List of (item_id, score) tuples, sorted descending by score
        """
        # Get user history
        user_history = self.history_service.get_user_item_history(user_id, max_len=self.max_seq_len)

        # Prepare model input
        input_tensor = prepare_user_item_sequence(
            user_history,
            self.item2idx,
            max_seq_len=self.max_seq_len,
            device=self.device
        )  # shape: [1, max_seq_len]

        # Forward pass to get user embedding
        with torch.no_grad():
            user_embedding = self.model(input_tensor)  # shape: [1, D]
            user_embedding = user_embedding.squeeze(0)  # shape: [D]

        # Prepare candidate embeddings
        valid_candidates = []
        candidate_indices = []

        for item_id in candidate_item_ids:
            idx = self.item2idx.get(item_id)
            if idx is not None:
                valid_candidates.append(item_id)
                candidate_indices.append(idx)

        if not candidate_indices:
            return []  # No valid candidates

        candidate_indices_tensor = torch.tensor(candidate_indices, dtype=torch.long, device=self.device)
        candidate_embeddings = self.model.get_item_embedding(candidate_indices_tensor)  # shape: [K, D]

        # Compute scores: dot product
        scores = torch.matmul(candidate_embeddings, user_embedding)  # shape: [K]

        # Zip and sort
        results = list(zip(valid_candidates, scores.cpu().tolist()))
        results.sort(key=lambda x: x[1], reverse=True)

        return results
