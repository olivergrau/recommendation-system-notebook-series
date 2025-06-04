from tqdm import tqdm
import pandas as pd
import numpy as np
import os
import json
from scipy.sparse import csr_matrix, save_npz
from dataclasses import dataclass


@dataclass
class DataPrepConfig:
    ratings_csv_path: str
    output_dir: str = "artifacts/neumf"
    rating_threshold: float = 4.0
    leave_n_out_n: int = 1
    num_negatives: int = 4
    seed: int = 42
    sampling_strategy: str = "mixed"  # "uniform", "popular", or "mixed"
    popular_negative_ratio: float = 0.5  # only used when sampling_strategy == "mixed"


class NeuMFDataPreparator:
    def __init__(self, config: DataPrepConfig):
        self.cfg = config
        self.user_id_map = {}
        self.item_id_map = {}
        self.R = None
        self.R_train = None
        self.R_test = None
        self._item_popularity_sorted = None
        # Will store train/test pairs after splitting
        self._train_pairs = []
        self._test_pairs = []

    def run(self):
        os.makedirs(self.cfg.output_dir, exist_ok=True)
        self._load_and_filter_data()
        self._create_mappings()
        self._leave_n_out_split()            # split on sorted DataFrame
        self._build_interaction_matrices()    # build R_train and R_test from pairs
        self._save_matrices_and_mappings()
        self._generate_and_save_training_data()
        print(f"✅ Data preparation complete. Artifacts written to {self.cfg.output_dir}")

    def _load_and_filter_data(self):
        self.df = pd.read_csv(self.cfg.ratings_csv_path)
        self.df = self.df[self.df["rating"] >= self.cfg.rating_threshold]
        print(f"🔍 Loaded and filtered ratings: {len(self.df)} rows remain.")

    def _create_mappings(self):
        users = sorted(self.df["userId"].unique())
        items = sorted(self.df["movieId"].unique())
        self.user_id_map = {int(raw_id): int(idx) for idx, raw_id in enumerate(users)}
        self.item_id_map = {int(raw_id): int(idx) for idx, raw_id in enumerate(items)}

        self.df["user_idx"] = self.df["userId"].map(self.user_id_map)
        self.df["item_idx"] = self.df["movieId"].map(self.item_id_map)

        # Sort by user_idx and timestamp so each user's interactions are in ascending time order
        self.df.sort_values(["user_idx", "timestamp"], inplace=True)

    def _leave_n_out_split(self):
        """
        Vectorized, time-based leave N out:
        1) Assumes self.df is sorted by user_idx and timestamp.
        2) test_df = last N interactions per user (groupby().tail(N)).
        3) train_df = df.drop(test_df.index).
        4) Store (user_idx, item_idx) pairs for train and test.
        """
        n = self.cfg.leave_n_out_n

        # 1) Select each user's last N rows as test
        test_df = self.df.groupby(
            "user_idx",
            as_index=False,
            sort=False
        ).tail(n)

        # 2) All other rows become train
        train_df = self.df.drop(test_df.index)

        # 3) Save pairs for building CSR matrices
        self._train_pairs = list(zip(train_df["user_idx"], train_df["item_idx"]))
        self._test_pairs  = list(zip(test_df["user_idx"],  test_df["item_idx"]))

        print(f"📊 Split data into {len(self._train_pairs)} train pairs and {len(self._test_pairs)} test pairs with N = {n}.")

    def _build_interaction_matrices(self):
        """
        Build self.R_train and self.R_test from _train_pairs and _test_pairs.
        Also build self.R = R_train + R_test, if needed for popularity ranking.
        """
        num_users = len(self.user_id_map)
        num_items = len(self.item_id_map)

        # Train matrix construction
        train_u = [u for (u, _) in self._train_pairs]
        train_i = [i for (_, i) in self._train_pairs]
        train_data = np.ones(len(self._train_pairs), dtype=np.float32)

        # Test matrix construction
        test_u = [u for (u, _) in self._test_pairs]
        test_i = [i for (_, i) in self._test_pairs]
        test_data = np.ones(len(self._test_pairs), dtype=np.float32)

        self.R_train = csr_matrix(
            (train_data, (train_u, train_i)),
            shape=(num_users, num_items),
            dtype=np.float32
        ).tocsr()

        self.R_test = csr_matrix(
            (test_data, (test_u, test_i)),
            shape=(num_users, num_items),
            dtype=np.float32
        ).tocsr()

        # Combined matrix (if needed for popularity calculations)
        self.R = self.R_train + self.R_test

    def _save_matrices_and_mappings(self):
        save_npz(os.path.join(self.cfg.output_dir, "R_train.npz"), self.R_train)
        save_npz(os.path.join(self.cfg.output_dir, "R_test.npz"), self.R_test)
        with open(os.path.join(self.cfg.output_dir, "user_id_map.json"), "w") as f:
            json.dump(self.user_id_map, f)
        with open(os.path.join(self.cfg.output_dir, "item_id_map.json"), "w") as f:
            json.dump(self.item_id_map, f)

    def _sample_negatives(self, user_pos_mask, neg_pool_idxs, num_samples):
        """
        user_pos_mask: boolean array of length num_items, True where user has positive
        neg_pool_idxs: array of item indices where user_pos_mask is False
        num_samples: how many negatives to draw
        """
        strategy = self.cfg.sampling_strategy

        if strategy == "uniform":
            return np.random.choice(
                neg_pool_idxs,
                size=num_samples,
                replace=(len(neg_pool_idxs) < num_samples)
            )

        elif strategy == "popular":
            # On first call, compute a global popularity ranking from R_train
            if self._item_popularity_sorted is None:
                item_counts = np.array(self.R_train.sum(axis=0)).flatten()
                self._item_popularity_sorted = np.argsort(-item_counts)

            # Exclude items the user has interacted with
            mask = ~user_pos_mask[self._item_popularity_sorted]
            popular_neg_candidates = self._item_popularity_sorted[mask]

            # Restrict to top 500 candidates if available
            topk = min(len(popular_neg_candidates), 500)
            restricted = popular_neg_candidates[:topk]

            return np.random.choice(
                restricted,
                size=num_samples,
                replace=(len(restricted) < num_samples)
            )

        elif strategy == "mixed":
            # On first call, compute a global popularity ranking from R_train
            if self._item_popularity_sorted is None:
                item_counts = np.array(self.R_train.sum(axis=0)).flatten()
                self._item_popularity_sorted = np.argsort(-item_counts)

            ratio = self.cfg.popular_negative_ratio
            num_pop = int(round(ratio * num_samples))
            num_unif = num_samples - num_pop

            # Popular-negative candidates: exclude positives
            mask = ~user_pos_mask[self._item_popularity_sorted]
            popular_neg_candidates = self._item_popularity_sorted[mask]
            topk = min(len(popular_neg_candidates), 500)
            popular_pool = popular_neg_candidates[:topk]

            # Uniform-negative candidates: all negatives
            uniform_pool = neg_pool_idxs

            # Sample popular negatives (fallback to uniform if pool too small)
            if len(popular_pool) == 0 or num_pop == 0:
                pop_samples = np.array([], dtype=int)
            else:
                pop_replace = (len(popular_pool) < num_pop)
                pop_samples = np.random.choice(
                    popular_pool,
                    size=num_pop,
                    replace=pop_replace
                )

            # Build a reduced uniform pool to avoid duplicates
            if len(pop_samples) > 0:
                # Remove all popular_pool items from uniform_pool
                # (so uniform sampling excludes items we already picked as popular)
                reduced_uniform = np.setdiff1d(uniform_pool, popular_pool, assume_unique=True)
            else:
                reduced_uniform = uniform_pool

            # If reduced pool too small, fall back to sampling from full uniform_pool
            if len(reduced_uniform) >= num_unif:
                unif_replace = False
                unif_candidates = reduced_uniform
            else:
                unif_replace = True
                unif_candidates = uniform_pool

            if num_unif > 0:
                unif_samples = np.random.choice(
                    unif_candidates,
                    size=num_unif,
                    replace=unif_replace
                )
            else:
                unif_samples = np.array([], dtype=int)

            # Concatenate popular and uniform samples
            neg_samples = np.concatenate([pop_samples, unif_samples])
            # If somehow we have fewer than requested (rare), pad by uniform again
            if len(neg_samples) < num_samples:
                needed = num_samples - len(neg_samples)
                fallback = np.random.choice(
                    uniform_pool,
                    size=needed,
                    replace=(len(uniform_pool) < needed)
                )
                neg_samples = np.concatenate([neg_samples, fallback])

            return neg_samples

        else:
            raise ValueError(f"Unknown sampling strategy: {strategy}")

    def _generate_and_save_training_data(self):
        """
        Create (user, item, label) triples from R_train with negative sampling.
        Save them as .npy arrays in output_dir.
        """
        np.random.seed(self.cfg.seed)
        user_input = []
        item_input = []
        labels = []

        num_users, num_items = self.R_train.shape

        # Pre-allocate a boolean mask for positives
        user_pos_mask = np.zeros(num_items, dtype=bool)

        print(f"🚧 Generating training data using '{self.cfg.sampling_strategy}' negative sampling...")

        for user in tqdm(range(num_users), desc="Sampling users"):
            pos_items = self.R_train[user].indices
            if len(pos_items) == 0:
                continue

            # Mark positives
            user_pos_mask[:] = False
            user_pos_mask[pos_items] = True

            # Append positive samples
            user_input.extend([user] * len(pos_items))
            item_input.extend(pos_items)
            labels.extend([1] * len(pos_items))

            # Build negative pool (all items the user has not interacted with)
            neg_pool_idxs = np.where(~user_pos_mask)[0]
            if neg_pool_idxs.size == 0:
                continue

            total_negs = len(pos_items) * self.cfg.num_negatives
            neg_samples = self._sample_negatives(user_pos_mask, neg_pool_idxs, total_negs)

            user_input.extend([user] * len(neg_samples))
            item_input.extend(neg_samples)
            labels.extend([0] * len(neg_samples))

        # Save arrays
        np.save(
            os.path.join(self.cfg.output_dir, "user_input.npy"),
            np.array(user_input, dtype=np.int32)
        )
        np.save(
            os.path.join(self.cfg.output_dir, "item_input.npy"),
            np.array(item_input, dtype=np.int32)
        )
        np.save(
            os.path.join(self.cfg.output_dir, "labels.npy"),
            np.array(labels, dtype=np.float32)
        )

        print(f"✅ Saved {len(user_input)} training samples to '{self.cfg.output_dir}'")
