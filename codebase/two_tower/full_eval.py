import os
import json
import torch
import numpy as np
import pandas as pd
import joblib
from tqdm import tqdm
from scipy.sparse import load_npz
from dataclasses import dataclass
from codebase.two_tower.model import SafeTwoTowerModel
from codebase.two_tower.batching import batch_item_metadata

@dataclass
class FullEvalConfig:
    artifacts_dir: str
    model_path: str
    item_meta_path: str
    overview_emb_path: str
    user_map_path: str
    item_map_path: str
    test_df_path: str
    R_train_path: str

    device: str = "cuda"
    top_k: int = 10
    user_sample_size: int = 500
    batch_size: int = 128
    random_seed: int = 42

    embedding_dim: int = 64  # Adjust as per your model's embedding size


class FullEvaluator:
    def __init__(self, cfg: FullEvalConfig):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self._load_artifacts()
        self._prepare_item_embeddings()
        self._sample_users()

    def _load_artifacts(self):
        print("📦 Loading artifacts…")
        self.test_df = pd.read_parquet(self.cfg.test_df_path)
        self.R_train = load_npz(self.cfg.R_train_path).tocsr()
        self.item_meta = joblib.load(self.cfg.item_meta_path)
        self.overview_emb = torch.load(self.cfg.overview_emb_path, map_location="cpu", weights_only=True)

        with open(self.cfg.user_map_path) as f:
            self.user_id_map = {int(k): int(v) for k, v in json.load(f).items()}
        
        with open(self.cfg.item_map_path) as f:
            self.item_id_map = {int(k): int(v) for k, v in json.load(f).items()}

        # Token mapping paths
        genre2id_path = os.path.join(self.cfg.artifacts_dir, "genre2id.json")
        tag2id_path = os.path.join(self.cfg.artifacts_dir, "tag2id.json")
        lang2id_path = os.path.join(self.cfg.artifacts_dir, "lang2id.json")
        country2id_path = os.path.join(self.cfg.artifacts_dir, "country2id.json")

        # === Load Token Dictionaries ===
        with open(genre2id_path, "r") as f:
            genre2id = json.load(f)

        with open(tag2id_path, "r") as f:
            tag2id = json.load(f)

        with open(lang2id_path, "r") as f:
            lang2id = json.load(f)

        with open(country2id_path, "r") as f:
            country2id = json.load(f)

        self.model = SafeTwoTowerModel(
                    num_users=len(self.user_id_map),            
                    num_genres=len(genre2id),
                    num_tags=len(tag2id),
                    num_languages=len(lang2id),
                    num_countries=len(country2id),
                    overview_emb_dim=768,
                    embedding_dim=self.cfg.embedding_dim,
                    max_embedding_norm=1.0,
                    dropout=0.2
        ).to("cuda" if torch.cuda.is_available() else "cpu")

        self.model.load_state_dict(torch.load(self.cfg.model_path, map_location=self.device, weights_only=True))
        self.model.eval()
        print("✅ Model loaded.")

    def _move_batch_to_device(self, batch):
        return {
            k: (
                {kk: vv.to(self.device) for kk, vv in v.items()}
                if isinstance(v, dict)
                else v.to(self.device) if torch.is_tensor(v)
                else v
            )
            for k, v in batch.items()
        }
    
    def _prepare_item_embeddings(self):
        print("🧠 Precomputing item embeddings…")

        M = len(self.item_meta)
        emb_list = []

        # Build enriched metadata dicts: inject overview_emb into each item
        meta_raw = []
        for i in range(M):
            meta = self.item_meta[i].copy()  # shallow copy to avoid mutating original
            overview_idx = meta.get("overview_idx", None)

            if overview_idx is None:
                raise ValueError(f"Item {i} has no 'overview_idx' in metadata.")

            # Inject actual overview embedding
            meta["overview_emb"] = self.overview_emb[overview_idx]
            meta_raw.append(meta)

        # Batch forward through the item tower
        for i in range(0, M, self.cfg.batch_size):
            batch = batch_item_metadata(meta_raw[i:i+self.cfg.batch_size], device=self.device)
            
            batch = self._move_batch_to_device(batch)

            with torch.no_grad():
                item_embs = self.model.encode_item(batch)  # [B, D]
            
            emb_list.append(item_embs)

        self.item_embeddings = torch.cat(emb_list, dim=0)  # [M, D]
        print(f"✅ Computed embeddings for {M} items.")


    def _sample_users(self):
        np.random.seed(self.cfg.random_seed)

        print("🔍 Filtering test users with at least one valid training interaction…")

        # 1. Get unique user IDs from test set
        all_test_users = self.test_df["user_idx"].unique()

        # 2. Filter users with non-zero training data
        eligible_users = [u for u in all_test_users if self.R_train[u].getnnz() > 0]

        if len(eligible_users) == 0:
            raise RuntimeError("❌ No test users with training data found.")

        # 3. Sample from eligible users only
        self.eval_users = np.random.choice(
            eligible_users,
            size=min(self.cfg.user_sample_size, len(eligible_users)),
            replace=False
        )

        print(f"✅ Sampled {len(self.eval_users)} users (from {len(all_test_users)} test users).")


    def _compute_user_embedding(self, user_idx: int) -> torch.Tensor:
        seen = self.R_train[user_idx].indices

        if len(seen) == 0:
            return None  # Cold-start user → skip
        
        enriched_meta = []

        for i in seen:
            meta = self.item_meta[i].copy()
            overview_idx = meta.get("overview_idx", None)

            if overview_idx is None:
                continue  # skip malformed entry

            meta["overview_emb"] = self.overview_emb[overview_idx]

            # ✅ skip entries missing required token fields
            if not meta.get("genre_ids") or not meta.get("tag_ids"):
                continue

            enriched_meta.append(meta)

        if not enriched_meta:
            raise ValueError(f"User {user_idx} has no valid training items with token fields!")

        batch = batch_item_metadata(enriched_meta, device=self.device)
        batch = self._move_batch_to_device(batch)

        with torch.no_grad():
            user_tensor = torch.tensor([user_idx] * len(enriched_meta), device=self.device)
            emb = self.model.encode_user(user_tensor)
            item_embs = self.model.encode_item(batch)
            user_emb = item_embs.mean(dim=0, keepdim=True)

        return user_emb  # [1, D]

    def _evaluate_user(self, user_idx: int, pos_item_idx: int):
        # 1) user embedding
        user_emb = self._compute_user_embedding(user_idx)  # [1, D]

        if user_emb is None:
            return None  # Mark as skipped
        
        # 2) score all items: batched matmul
        scores = (self.item_embeddings @ user_emb.T).squeeze(1)  # [M]
        scores_np = scores.cpu().numpy()

        # 3) mask out train items
        seen = self.R_train[user_idx].indices
        scores_np[seen] = -np.inf

        # 4) compute rank of the positive
        pos_score = scores_np[pos_item_idx]
        
        # how many have strictly higher score?
        rank = int((scores_np > pos_score).sum()) + 1

        hit = int(rank <= self.cfg.top_k)
        recall = hit  # same since one positive
        ndcg = 1.0 / np.log2(rank + 1) if rank <= self.cfg.top_k else 0.0
        
        return hit, recall, ndcg

    def evaluate(self):
        print("🚀 Running full evaluation…")
        hits, recalls, ndcgs = [], [], []

        for u in tqdm(self.eval_users, desc="Users"):
            row = self.test_df[self.test_df["user_idx"] == u].iloc[0]
            result = self._evaluate_user(u, int(row["item_idx"]))

            if result is None:
                continue  # skip this user
            
            hit, rec, nd = result
            hits.append(hit); recalls.append(rec); ndcgs.append(nd)

        return {
            f"Hit@{self.cfg.top_k}": np.mean(hits),
            f"Recall@{self.cfg.top_k}": np.mean(recalls),
            f"NDCG@{self.cfg.top_k}": np.mean(ndcgs),
        }
