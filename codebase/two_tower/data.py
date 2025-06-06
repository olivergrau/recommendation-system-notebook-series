import torch
import numpy as np
import random
from torch.utils.data import Dataset

class TwoTowerTripletDataset(Dataset):
    def __init__(
        self,
        R_train,
        item_meta,
        overview_embeddings,
        num_items,
        num_negatives=1,
        sampling_strategy="uniform",   # "uniform", "popular", "mixed"
        popularity_ratio=0.5           # Only used if strategy == "mixed"
    ):
        self.R_train = R_train
        self.item_meta = item_meta
        self.overview_embeddings = overview_embeddings
        self.num_items = num_items
        self.num_negatives = num_negatives
        self.sampling_strategy = sampling_strategy
        self.popularity_ratio = popularity_ratio

        self.user_pos_pairs = list(zip(*R_train.nonzero()))

        # === Precompute popularity-based item sampling ===
        item_counts = np.array(R_train.sum(axis=0)).flatten()
        self.item_popularity = item_counts / np.sum(item_counts)  # Normalized
        self.popular_items = np.argsort(-self.item_popularity)    # Sorted descending

    def __len__(self):
        return len(self.user_pos_pairs)

    def _sample_negatives(self, user_idx):
        interacted_items = set(self.R_train[user_idx].indices)
        negatives = []

        while len(negatives) < self.num_negatives:
            strategy = self.sampling_strategy
            if strategy == "mixed":
                strategy = (
                    "popular" if random.random() < self.popularity_ratio else "uniform"
                )

            if strategy == "uniform":
                neg = random.randint(0, self.num_items - 1)

            elif strategy == "popular":
                # Sample from top 10% of items by popularity
                top_k = int(self.num_items * 0.1)
                neg = random.choice(self.popular_items[:top_k])

            else:
                raise ValueError(f"Unknown sampling strategy: {self.sampling_strategy}")

            if neg not in interacted_items:
                negatives.append(neg)

        return negatives

    def __getitem__(self, idx):
        user_idx, pos_item_idx = self.user_pos_pairs[idx]
        neg_item_idxs = self._sample_negatives(user_idx)

        pos_meta = {
            **self.item_meta[pos_item_idx],
            "overview_emb": self.overview_embeddings[self.item_meta[pos_item_idx]["overview_idx"]]
        }

        neg_metas = [
            {
                **self.item_meta[neg_idx],
                "overview_emb": self.overview_embeddings[self.item_meta[neg_idx]["overview_idx"]]
            }
            for neg_idx in neg_item_idxs
        ]

        return {
            "user_idx": user_idx,
            "pos_item_idx": pos_item_idx,
            "neg_item_idxs": neg_item_idxs,
            "pos_item_meta": pos_meta,
            "neg_item_meta": neg_metas
        }
