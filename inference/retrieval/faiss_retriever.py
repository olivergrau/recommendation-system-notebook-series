import faiss
import torch
import json
import numpy as np
from typing import List, Tuple

class RetrieverService:
    def __init__(
        self,
        model,
        faiss_index_path: str,
        id_map_path: str,
        user2id: dict,
        device: str = "cpu"
    ):
        """
        Initializes the retriever with a trained model, FAISS index, and ID mappings.
        """
        self.model = model.to(device)
        self.device = device
        self.user2id = user2id

        print(f"📥 Loading FAISS index from {faiss_index_path} ...")
        self.index = faiss.read_index(faiss_index_path)

        print(f"🔎 Loading FAISS ID map from {id_map_path} ...")
        with open(id_map_path, "r") as f:
            self.faiss_idx2item = json.load(f)  # { "0": "i_234", ... }

    def encode_user(self, user_id: str) -> torch.Tensor:
        """
        Converts a user ID into a normalized user embedding vector.
        """
        if int(user_id) not in self.user2id:
            raise ValueError(f"User ID {user_id} not found in mapping.")

        idx = self.user2id[int(user_id)]
        user_tensor = torch.tensor([idx], dtype=torch.long, device=self.device)

        with torch.no_grad():
            user_vec = self.model.encode_user(user_tensor)  # [1, D]
        
        return user_vec.cpu().numpy()

    def retrieve(self, user_id: str, top_k: int = 100) -> List[str]:
        """
        Returns top-K item IDs for the given user.
        """
        user_vec = self.encode_user(user_id)  # [1, D]
        faiss.normalize_L2(user_vec)  # Make sure it's normalized for cosine/IP

        D, I = self.index.search(user_vec, top_k)  # I: [1, top_k] with faiss indices
        top_items = [self.faiss_idx2item[str(idx)] for idx in I[0]]

        return top_items

    def retrieve_with_scores(self, user_id: str, top_k: int = 100) -> List[Tuple[str, float]]:
        """
        Returns top-K item IDs along with similarity scores.
        """
        user_vec = self.encode_user(user_id)
        faiss.normalize_L2(user_vec)

        D, I = self.index.search(user_vec, top_k)
        results = [(self.faiss_idx2item[str(idx)], float(score)) for idx, score in zip(I[0], D[0])]

        return results
