import torch
import numpy as np
import random
from torch.utils.data import Dataset

class TwoTowerTripletDataset(Dataset):
    """
    Optimized Two-Tower dataset that:
      - Stores metadata in separate lists to avoid dict copying
      - Shares overview embeddings via shared memory
      - Prepares only indices in __getitem__; actual metadata assembly in collate_fn
      - Vectorizes negative sampling with NumPy
    """
    def __init__(
        self,
        R_train,                      # scipy sparse matrix of interactions
        item_meta,                    # dict[item_idx] -> {'genre_ids', 'tag_ids', 'lang_id', 'country_ids', 'overview_idx'}
        overview_embeddings: torch.Tensor,
        num_negatives: int = 1,
        sampling_strategy: str = "uniform",
        popularity_ratio: float = 0.5,
    ):
        # interactions and users-items pairs
        self.R_train = R_train.tocsr()
        users, items = self.R_train.nonzero()
        self.user_pos_pairs = np.stack([users, items], axis=1)
        
        # Metadata split into lists for fast indexing
        M = len(item_meta)
        self.genre_ids      = [item_meta[i]["genre_ids"]      for i in range(M)]
        self.tag_ids        = [item_meta[i]["tag_ids"]        for i in range(M)]
        self.country_ids    = [item_meta[i]["country_ids"]    for i in range(M)]
        self.lang_ids       = [item_meta[i]["lang_id"]        for i in range(M)]
        self.overview_idx   = np.array([item_meta[i]["overview_idx"] for i in range(M)], dtype=np.int64)
        
        self.runtime        = [item_meta[i]["runtime"]        for i in range(M)]
        self.release_year_norm   = [item_meta[i]["release_year_norm"]   for i in range(M)]
        self.budget_log     = [item_meta[i]["budget_log"]     for i in range(M)]

        # Share the overview embeddings
        self.overview_embeddings = overview_embeddings
        self.overview_embeddings.share_memory_()
        
        # Negative sampling parameters
        self.num_items = M
        self.num_negatives = num_negatives
        self.strategy = sampling_strategy
        self.pop_ratio = popularity_ratio
        
        # Precompute popular items
        counts = np.array(self.R_train.sum(axis=0)).flatten()
        self.pop_sorted = np.argsort(-counts)
    
    def __len__(self):
        return len(self.user_pos_pairs)
    
    def _sample_negatives(self, user: int) -> np.ndarray:
        # vectorized candidate sampling
        interacted = set(self.R_train[user].indices)
        N = self.num_negatives * 2
        
        # choose strategy
        strat = self.strategy
        if strat == "mixed":
            strat = "popular" if random.random() < self.pop_ratio else "uniform"
        
        if strat == "uniform":
            cand = np.random.randint(0, self.num_items, size=N)
        else:  # "popular"
            top_k = int(self.num_items * 0.1)
            cand = np.random.choice(self.pop_sorted[:top_k], size=N, replace=True)
        
        # filter and trim/pad
        negs = [i for i in cand if i not in interacted]
        if len(negs) >= self.num_negatives:
            return np.array(negs[:self.num_negatives], dtype=np.int64)
        
        # fallback completion
        while len(negs) < self.num_negatives:
            i = random.randrange(self.num_items)
            if i not in interacted:
                negs.append(i)
        
        return np.array(negs, dtype=np.int64)
    
    def __getitem__(self, idx: int):
        user, pos = self.user_pos_pairs[idx]
        negs = self._sample_negatives(user)
        
        return user, pos, negs
