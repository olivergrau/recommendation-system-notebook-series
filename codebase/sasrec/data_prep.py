import sys
from tqdm import tqdm
import pandas as pd
import numpy as np
import os
import json
from scipy.sparse import csr_matrix, save_npz
from dataclasses import dataclass
from transformers import DistilBertTokenizer, DistilBertModel
import torch
from torch.utils.data import DataLoader, Dataset
import joblib

@dataclass
class SASRecDataPreparatorConfig:
    ratings_csv_path: str
    artifacts_dir: str = "artifacts/sasrec"
    leave_n_out_n: int = 1
    max_seq_len: int = 50
    num_negatives_train: int = 1
    num_negatives_eval: int = 100
    seed: int = 42

class SASRecDataPreparator:
    def __init__(self, config: SASRecDataPreparatorConfig):
        self.cfg = config
        self.artifacts_dir = self.cfg.artifacts_dir
        os.makedirs(self.artifacts_dir, exist_ok=True)

    def run(self):
        if self._artifacts_exist():
            print("📦 Loading cached artifacts...")
            return self._load_artifacts()
        
        print("📥 Loading and processing raw ratings data...")
        self._load_ratings()
        self._map_ids()
        self._split_leave_n_out()
        self._build_item_sets()
        self._build_train_eval_data()
        self._save_artifacts()

        return self.train_data, self.eval_data

    def _load_ratings(self):
        self.df = pd.read_csv(self.cfg.ratings_csv_path)
        self.df = self.df[["userId", "movieId", "timestamp"]]
        self.df.sort_values(["userId", "timestamp"], inplace=True)

    def _map_ids(self):
        self.user2idx = {uid: i for i, uid in enumerate(self.df["userId"].unique())}
        self.item2idx = {iid: i for i, iid in enumerate(self.df["movieId"].unique())}

        self.df["user_idx"] = self.df["userId"].map(self.user2idx)
        self.df["item_idx"] = self.df["movieId"].map(self.item2idx)

        self.num_users = len(self.user2idx)
        self.num_items = len(self.item2idx)

    def _split_leave_n_out(self):
        n = self.cfg.leave_n_out_n
        self.test_df = self.df.groupby("user_idx", group_keys=False).tail(n)
        self.train_df = self.df.drop(self.test_df.index)

    def _build_item_sets(self):
        self.user_item_set = (
            self.train_df.groupby("user_idx")["item_idx"]
            .apply(set).to_dict()
        )

    def _build_train_eval_data(self):
        self.train_data = []
        self.eval_data = []
        rng = np.random.default_rng(self.cfg.seed)

        # Group sequences
        train_seqs = self.train_df.groupby("user_idx")["item_idx"].apply(list)
        test_items = self.test_df.groupby("user_idx")["item_idx"].first()

        for user, items in train_seqs.items():
            for i in range(1, len(items)):
                seq = items[max(0, i - self.cfg.max_seq_len):i]
                target = items[i]
                negs = self._sample_negatives(user, self.cfg.num_negatives_train, rng)
                self.train_data.append({
                    "user_idx": user,
                    "sequence": seq,
                    "pos_item": target,
                    "neg_items": negs
                })

            # Evaluation prep (using the last sequence)
            if user in test_items:
                eval_seq = items[-self.cfg.max_seq_len:]
                pos_item = test_items[user]
                negs = self._sample_negatives(user, self.cfg.num_negatives_eval, rng)
                self.eval_data.append({
                    "user_idx": user,
                    "sequence": eval_seq,
                    "pos_item": pos_item,
                    "neg_items": negs
                })

    def _sample_negatives(self, user, num_neg, rng):
        seen = self.user_item_set.get(user, set())
        negs = []
        while len(negs) < num_neg:
            candidate = rng.integers(0, self.num_items)
            if candidate not in seen:
                negs.append(candidate)
        return negs

    def _save_artifacts(self):
        joblib.dump(self.train_data, os.path.join(self.artifacts_dir, "train_data.pkl"))
        joblib.dump(self.eval_data, os.path.join(self.artifacts_dir, "eval_data.pkl"))
        joblib.dump(self.user2idx, os.path.join(self.artifacts_dir, "user2idx.pkl"))
        joblib.dump(self.item2idx, os.path.join(self.artifacts_dir, "item2idx.pkl"))
        print(f"✅ Artifacts saved to: {self.artifacts_dir}")

    def _load_artifacts(self):
        self.train_data = joblib.load(os.path.join(self.artifacts_dir, "train_data.pkl"))
        self.eval_data = joblib.load(os.path.join(self.artifacts_dir, "eval_data.pkl"))
        self.user2idx = joblib.load(os.path.join(self.artifacts_dir, "user2idx.pkl"))
        self.item2idx = joblib.load(os.path.join(self.artifacts_dir, "item2idx.pkl"))
        return self.train_data, self.eval_data

    def _artifacts_exist(self):
        required = [
            "train_data.pkl", "eval_data.pkl", "user2idx.pkl", "item2idx.pkl"
        ]
        return all(os.path.exists(os.path.join(self.artifacts_dir, f)) for f in required)
