from dataclasses import dataclass
import json
import os
import random
from codebase.twotower.data import TwoTowerTripletDataset
from codebase.twotower.evaluation import evaluate_on_sampled_pool
from codebase.twotower.model import SafeTwoTowerModel
import torch
import numpy as np
from collections import defaultdict
import torch.nn.functional as F
from tqdm import tqdm
import gc
from scipy.sparse import load_npz
import pandas as pd
from codebase.twotower.batching import batch_item_metadata
import joblib
from torch.utils.data import DataLoader

@dataclass
class TrainingConfig:
    # Required (no default)
    model_save_path: str
    test_df_path: str
    R_train_path: str
    R_test_path: str
    user_map_path: str
    item_map_path: str
    overview_emb_path: str
    item_meta_path: str

    # Optional (with defaults)
    artifact_dir: str = "artifacts/two_tower"
    num_workers: int = 4
    pin_memory: bool = True

    # Validation input data
    val_num_negatives: int = 99
    val_num_last_interactions: int = 1
    num_val_samples: int = 5000
    val_sample_strategy: str = "mixed"  # "uniform", "popular", or "mixed"
    val_popularity_ratio: float = 0.5  # 50% popular items

    # Model hyperparameters
    embedding_dim: int = 64
    lr: float = 1e-3
    lr_weight_decay: float = 1e-6
    batch_size: int = 4096
    num_epochs: int = 10
    eval_every: int = 2
    early_stopping_patience: int = 3

    eval_k: int = 10
    device: str = "cuda"
    seed: int = 42

class TwoTowerTrainer:
    def __init__(self, config: TrainingConfig):
        self.cfg = config
        self.device = torch.device(config.device)
                
        self._init_model()
        self._build_val_samples()
        self._init_dataloader()
        self._verify_dataloader_shapes()
        print("✅ DataLoader verified successfully.")

        max_lengths = defaultdict(int)
        for item in self.item_meta.values():
            for key, value in item.items():
                if isinstance(value, list):
                    max_lengths[key] = max(max_lengths[key], len(value))

        print("Maximum lengths of tokenized fields:")

        print(dict(max_lengths))

        self.item_lookup = self._build_item_lookup(            
            padding_config={
                "genre_ids": max_lengths["genre_ids"],
                "tag_ids": max_lengths["tag_ids"],
                "country_ids": max_lengths["country_ids"],
            },
            device="cuda"
        )
        self._scan_item_pool_shapes_and_nulls(self.item_lookup)

        print(f"🔍 Built item lookup with {len(self.item_lookup)} items.")

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.lr_weight_decay)
        print(f"✅ Initialized optimizer with lr={self.cfg.lr} and weight_decay={self.cfg.lr_weight_decay}.")

        self.sampled_val_data = random.sample(self.val_data, k=self.cfg.num_val_samples)
        print(f"🔍 Sampled {len(self.sampled_val_data)} validation samples for evaluation.")

    def _scan_item_pool_shapes_and_nulls(self, item_pool):
        shape_stats = defaultdict(list)
        null_counts = defaultdict(int)

        for _, meta in item_pool.items():
            for k, v in meta.items():
                if v is None:
                    null_counts[k] += 1
                elif isinstance(v, torch.Tensor):
                    shape_stats[k].append(tuple(v.shape))
                else:
                    shape_stats[k].append(f"type={type(v).__name__}")

        print("🔍 Scanning item_pool...\n")

        all_keys = set(shape_stats.keys()).union(null_counts.keys())
        for k in sorted(all_keys):
            if null_counts.get(k, 0) > 0:
                print(f"❗ Key '{k}' has {null_counts[k]} None values")

            shapes = shape_stats.get(k, [])
            if not shapes:
                continue

            unique_shapes = set(shapes)
            if len(unique_shapes) > 1:
                print(f"⚠️  Key '{k}' has multiple shapes/types: {unique_shapes}")
            else:
                print(f"✅ Key '{k}' is consistent: {unique_shapes}")

        print("\n✅ Scan complete.")
        
    def _init_model(self):

        print("📦 Loading and initializing model...")

        # Load training interactions
        self.R_train = load_npz(self.cfg.R_train_path).astype(np.float32)
        
        self.test_df = pd.read_parquet(self.cfg.test_df_path)
        self.test_df = self.test_df.groupby(
            "user_idx", as_index=False).tail(self.cfg.val_num_last_interactions)

        print(f"✅ Loaded R_train with shape {self.R_train.shape} ({self.R_train.nnz} interactions).")
        
        self.item_meta = joblib.load(self.cfg.item_meta_path)
        print(f"✅ Loaded item_meta with {len(self.item_meta)} items.")

        # === Paths ===
        
        item_id_map_path = os.path.join(self.cfg.artifact_dir, "item_id_map.json")

        # Token mapping paths
        genre2id_path = os.path.join(self.cfg.artifact_dir, "genre2id.json")
        tag2id_path = os.path.join(self.cfg.artifact_dir, "tag2id.json")
        lang2id_path = os.path.join(self.cfg.artifact_dir, "lang2id.json")
        country2id_path = os.path.join(self.cfg.artifact_dir, "country2id.json")

        # === Load Item ID Map ===
        with open(item_id_map_path, "r") as f:
            item_id_map = json.load(f)

        self.item_id_map = {int(k): int(v) for k, v in item_id_map.items()}

        # Load ID maps
        with open(self.cfg.user_map_path, "r") as f:
            user_id_map = json.load(f)

        # Convert keys from str to int
        self.user_id_map = {int(k): int(v) for k, v in user_id_map.items()}

        # Reverse maps (optional, for lookup)
        self.user_idx_map = {v: k for k, v in self.user_id_map.items()}
        self.item_idx_map = {v: k for k, v in self.item_id_map.items()}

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

    def _init_dataloader(self):
        """
        Initialize the DataLoader for training.
        """
        print("🔄 Initializing DataLoader...")

        # === Load Overview Embeddings ===
        self.overview_embeddings = torch.load(self.cfg.overview_emb_path, map_location="cpu", weights_only=True)
        self.overview_embeddings.share_memory_()
        print(f"✅ Loaded overview embeddings with shape {self.overview_embeddings.shape}.")

        self.item_meta = joblib.load(os.path.join(self.cfg.artifact_dir, "item_metadata.pkl"))
        print(f"✅ Loaded item_meta with {len(self.item_meta)} items.")

        # Load sparse matrices
        R_train = load_npz(self.cfg.R_train_path).tocsr()
        R_test = load_npz(self.cfg.R_test_path).tocsr()

        # Verify shapes
        print(f"✅ R_train shape     : {R_train.shape} ({R_train.nnz} interactions)")
        print(f"✅ R_test shape      : {R_test.shape} ({R_test.nnz} interactions)")
        print(f"🔢 #users            : {len(self.user_id_map)}")
        print(f"🔢 #items            : {len(self.item_id_map)}")

        # Prepare lookup dictionaries
        genre_ids      = {idx: data["genre_ids"]      for idx, data in self.item_meta.items()}
        tag_ids        = {idx: data["tag_ids"]        for idx, data in self.item_meta.items()}
        country_ids    = {idx: data["country_ids"]    for idx, data in self.item_meta.items()}
        lang_ids       = {idx: data["lang_id"]        for idx, data in self.item_meta.items()}
        overview_idx   = {idx: data["overview_idx"]   for idx, data in self.item_meta.items()}
        runtime       = {idx: float(data["runtime"]) for idx, data in self.item_meta.items()}
        release_year  = {idx: float(data["release_year_norm"]) for idx, data in self.item_meta.items()}
        budget_log    = {idx: float(data["budget_log"]) for idx, data in self.item_meta.items()}

        self._collate_fn = self._make_two_tower_collate_fn(
            genre_ids, tag_ids, country_ids, lang_ids, overview_idx, self.overview_embeddings, runtime, release_year, budget_log
        )

        self.dataset = TwoTowerTripletDataset(
            R_train, 
            item_meta=self.item_meta, 
            sampling_strategy="mixed",
            popularity_ratio=0.5,  # 50% popular items
            num_negatives=5,  # 5 negatives per positive
            )

        self.loader = DataLoader(
            self.dataset, 
            batch_size=self.cfg.batch_size, 
            shuffle=True, 
            collate_fn=self._collate_fn, 
            num_workers=self.cfg.num_workers, 
            pin_memory=self.cfg.pin_memory)

        print(f"✅ DataLoader initialized with batch size {self.cfg.batch_size}.")
    
    def _verify_dataloader_shapes(self):
        batch = next(iter(self.loader))  # or however you fetch your batch

        print()
        print("🔍 Validating batch structure...\n")

        # ✅ Check types
        assert isinstance(batch["user_idx"], torch.Tensor), "user_idx should be a tensor"
        assert isinstance(batch["pos_item_idx"], torch.Tensor), "pos_item_idx should be a tensor"
        assert isinstance(batch["neg_item_idxs"], list), "neg_item_idxs should be a list"
        assert isinstance(batch["pos_item_meta"], dict), "pos_item_meta should be a dict"
        assert isinstance(batch["neg_item_meta"], dict), "neg_item_meta should be a dict"

        B = len(batch["user_idx"])  # batch size
        neg_B = batch["neg_item_meta"]["genre_ids"].shape[0]  # flattened negatives
        K = neg_B // B  # num negatives per positive

        # ✅ Print shapes
        print(f"✅ user_idx: {batch['user_idx'].shape} (should be [{B}])")
        print(f"✅ pos_item_idx: {batch['pos_item_idx'].shape} (should be [{B}])")
        print(f"✅ neg_item_idxs: {len(batch['neg_item_idxs'])} items (should be {B})")

        # ✅ Metadata shape checks
        print("\n📦 pos_item_meta:")
        for k, v in batch["pos_item_meta"].items():
            print(f"  {k}: {v.shape}")

        print("\n📦 neg_item_meta:")
        for k, v in batch["neg_item_meta"].items():
            print(f"  {k}: {v.shape} (should be [{B*K}, ...])")

        # 🧪 Optional: Inspect a few tensor values
        print("\n🧪 Sample pos_item_meta entry (0):")
        for k, v in batch["pos_item_meta"].items():
            if isinstance(v, torch.Tensor):
                val = v[0]
                print(f"  {k}: {tuple(val.shape)} | {val if val.numel() < 10 else '...'}")
            else:
                print(f"  {k}: {type(v)}")

        # 🧪 Check release_year_norm if present
        if "release_year_norm" in batch["pos_item_meta"]:
            ry_vals = batch["pos_item_meta"]["release_year_norm"]
            non_zero_mask = ry_vals != 0.0
            count_non_zero = non_zero_mask.sum().item()
            print(f"\n🧪 release_year_norm: {count_non_zero}/{B} non-zero values in positive items")
            if count_non_zero > 0:
                print("   Example non-zero values:", ry_vals[non_zero_mask][:5].tolist())
        else:
            print("\n⚠️ 'release_year_norm' not found in pos_item_meta — did you add it to batch_item_metadata()?")

        print("\n✅ Batch structure validation complete.")

    def _make_two_tower_collate_fn(self,
        genre_ids,
        tag_ids,
        country_ids,
        lang_ids,
        overview_idx,
        overview_embeddings,
        runtime,
        release_year,
        budget_log
    ):
        def collate_fn(batch):
            device = "cpu" # do it on cpu first, then move all to GPU outside the collate_fn

            users = torch.tensor([u for u, _, _ in batch], dtype=torch.long, device=device)
            pos_idxs = [p for _, p, _ in batch]
            neg_idxs = [n.tolist() for _, _, n in batch]

            pos_meta_raw = []
            for idx in pos_idxs:
                pos_meta_raw.append({
                    "genre_ids":      genre_ids[idx],
                    "tag_ids":        tag_ids[idx],
                    "lang_id":        lang_ids[idx] if lang_ids[idx] is not None else 0,
                    "country_ids":    country_ids[idx],
                    "overview_emb":   overview_embeddings[overview_idx[idx]],
                    "runtime":        runtime[idx],
                    "release_year_norm":   release_year[idx],
                    "budget_log":     budget_log[idx]
                })

            neg_meta_raw = []
            for sub in neg_idxs:
                for idx in sub:
                    neg_meta_raw.append({
                        "genre_ids":      genre_ids[idx],
                        "tag_ids":        tag_ids[idx],
                        "lang_id":        lang_ids[idx] if lang_ids[idx] is not None else 0,
                        "country_ids":    country_ids[idx],
                        "overview_emb":   overview_embeddings[overview_idx[idx]],
                        "runtime":        runtime[idx],
                        "release_year_norm":   release_year[idx],
                        "budget_log":     budget_log[idx]
                    })

            pos_item_meta = batch_item_metadata(pos_meta_raw, device=device)
            neg_item_meta = batch_item_metadata(neg_meta_raw, device=device)

            return {
                "user_idx":      users,
                "pos_item_idx":  torch.tensor(pos_idxs, dtype=torch.long, device=device),
                "neg_item_idxs": neg_idxs,
                "pos_item_meta": pos_item_meta,
                "neg_item_meta": neg_item_meta
            }

        return collate_fn

    def _build_val_samples(self):
        """
        Loads or builds validation samples using the configured negative sampling strategy.
        Supports uniform, popular, and mixed sampling.
        Saves and sets self.val_data as a list of (user_idx, pos_item_idx, neg_item_idxs).
        """
        cache_path = os.path.join(self.cfg.artifact_dir, "val_data.pkl")

        if os.path.exists(cache_path):
            print(f"📂 Loading cached val_data from {cache_path}")
            self.val_data = joblib.load(cache_path)
            return

        print("🚧 Generating validation samples...")
        num_items = self.R_train.shape[1]
        val_data = []
        all_items = np.arange(num_items)

        # Precompute popularity
        item_counts = np.array(self.R_train.sum(axis=0)).flatten()
        popular_sorted = np.argsort(-item_counts)  # descending popularity
        top_k = int(num_items * 0.1)  # top 10%

        strategy = self.cfg.val_sample_strategy
        pop_ratio = self.cfg.val_popularity_ratio
        num_neg = self.cfg.val_num_negatives

        print(f"🔍 Sampling {self.cfg.num_val_samples} validation samples with strategy '{strategy}' and pop_ratio={pop_ratio:.2f}...")
        
        # Build map of user -> set of interacted item indices
        user_interacted = {
            u: set(self.R_train[u].indices)
            for u in np.unique(self.test_df["user_idx"].values)
        }

        test_user_indices = self.test_df["user_idx"].values
        test_item_indices = self.test_df["item_idx"].values

        for i in tqdm(range(len(self.test_df)), desc="Building Val Samples"): # depending on LNO split (self.cfg.val_num_last_interactions), this can be large
            user_idx = test_user_indices[i]
            pos_item_idx = test_item_indices[i]
            interacted = user_interacted[user_idx]

            # build a candidate pool excluding positive + all interacted
            neg_pool = np.setdiff1d(
                all_items, np.append(list(interacted), pos_item_idx), assume_unique=True
            )

            if strategy == "uniform":
                neg_candidates = neg_pool
            elif strategy == "popular":
                neg_candidates = np.intersect1d(neg_pool, popular_sorted[:top_k], assume_unique=True)
            elif strategy == "mixed":
                if np.random.rand() < pop_ratio:
                    neg_candidates = np.intersect1d(neg_pool, popular_sorted[:top_k], assume_unique=True)
                else:
                    neg_candidates = neg_pool
            else:
                raise ValueError(f"Unsupported strategy: {strategy}")

            if len(neg_candidates) < num_neg:
                sampled_negs = np.random.choice(neg_candidates, size=num_neg, replace=True).tolist()
            else:
                sampled_negs = np.random.choice(neg_candidates, size=num_neg, replace=False).tolist()

            val_data.append((user_idx, pos_item_idx, sampled_negs))

        joblib.dump(val_data, cache_path)
        print(f"✅ Saved val_data to {cache_path}")

        self.val_data = val_data
        
    def _build_item_lookup(self,
        padding_config=None,
        device="cpu"
    ):
        """
        Build item_lookup dictionary for evaluation or inference.

        Parameters
        ----------        
        padding_config : dict
            Optional. Dict of {key: max_len} for keys like "genre_id", "tag_ids".
        device : str
            "cpu" or "cuda"

        Returns
        -------
        dict
            item_lookup[item_idx] = {key: tensor, ..., "overview_emb": tensor}
        """

        padding_config = padding_config or {}

        # --- Load metadata ---
        def safe_tensor(v, key=None, padding_config=None):
            if torch.is_tensor(v):
                return v
            elif v is None:
                # Use fallback from padding_config if defined
                if key in padding_config:
                    pad_len = padding_config[key]
                    return torch.zeros(pad_len, dtype=torch.long)
                else:
                    # Scalar default fallback
                    return torch.tensor(0)
            elif isinstance(v, list):
                t = torch.tensor(v)
                # If padding requested for this key
                if padding_config and key in padding_config:
                    pad_len = padding_config[key]
                    padded = torch.zeros(pad_len, dtype=t.dtype)
                    padded[:min(len(t), pad_len)] = t[:pad_len]
                    
                    return padded
                return t
            else:
                return torch.tensor(v)

        # --- Build item_lookup dict ---
        item_lookup = {}
        for item_idx, meta in self.item_meta.items():
            try:
                overview_emb = self.overview_embeddings[meta["overview_idx"]]
            except Exception as e:
                raise RuntimeError(
                    f"⚠️ Error retrieving overview_emb for item {item_idx} — overview_idx: {meta.get('overview_idx')}"
                ) from e

            enriched_meta = {
                **{k: safe_tensor(v, key=k, padding_config=padding_config) for k, v in meta.items()},
                "overview_emb": overview_emb.clone().detach().to(device)
            }

            item_lookup[item_idx] = enriched_meta

        print(f"🔍 Loaded {len(item_lookup)} items into item pool.")
        
        return item_lookup
    

    def _scan_item_pool_shapes_and_nulls(self, item_pool):
        shape_stats = defaultdict(list)
        null_counts = defaultdict(int)

        for item_id, meta in item_pool.items():
            for k, v in meta.items():
                if v is None:
                    null_counts[k] += 1
                elif isinstance(v, torch.Tensor):
                    shape_stats[k].append(tuple(v.shape))
                else:
                    shape_stats[k].append(f"type={type(v).__name__}")

        print("🔍 Scanning item_pool...\n")

        all_keys = set(shape_stats.keys()).union(null_counts.keys())
        for k in sorted(all_keys):
            if null_counts.get(k, 0) > 0:
                print(f"❗ Key '{k}' has {null_counts[k]} None values")

            shapes = shape_stats.get(k, [])
            if not shapes:
                continue

            unique_shapes = set(shapes)
            if len(unique_shapes) > 1:
                print(f"⚠️  Key '{k}' has multiple shapes/types: {unique_shapes}")
            else:
                print(f"✅ Key '{k}' is consistent: {unique_shapes}")

        print("\n✅ Scan complete.")

    def _bpr_loss(self, pos_scores, neg_scores):
        """
        BPR loss: -log(sigmoid(pos - neg))
        """
        return -torch.mean(F.logsigmoid(pos_scores - neg_scores))

    def train(self,        
        metric_key="Recall@10",        
        device="cuda" if torch.cuda.is_available() else "cpu"
    ):
        model = self.model.to(device)
        best_metric = -float("inf")
        patience_counter = 0

        # Enable AMP only on CUDA
        use_amp = device.startswith("cuda")
        scaler = torch.amp.GradScaler(enabled=use_amp)

        for epoch in range(self.cfg.num_epochs):
            model.train()
            running_loss = 0.0

            pbar = tqdm(enumerate(self.loader), desc=f"Epoch {epoch+1}/{self.cfg.num_epochs}", total=len(self.loader), unit="batch", leave=False)
            for i, batch in pbar:
                batch = {
                    k: (
                        {kk: vv.to(device) for kk, vv in v.items()}
                        if isinstance(v, dict)
                        else v.to(device) if torch.is_tensor(v)
                        else v
                    )
                    for k, v in batch.items()
                }

                user_idx = batch["user_idx"]
                pos_item_meta = batch["pos_item_meta"]
                neg_item_meta = batch["neg_item_meta"]

                B = user_idx.size(0)
                K = neg_item_meta["lang_id"].size(0) // B
                expanded_user_idx = user_idx.repeat_interleave(K)

                self.optimizer.zero_grad()

                # --- AMP-enabled forward & loss ---
                with torch.amp.autocast(enabled=use_amp, device_type=user_idx.device.type):
                    pos_scores = model(user_idx, pos_item_meta)
                    neg_scores = model(expanded_user_idx, neg_item_meta)
                    repeated_pos_scores = pos_scores.repeat_interleave(K)
                    loss = self._bpr_loss(repeated_pos_scores, neg_scores)

                # --- AMP-scaled backward ---
                scaler.scale(loss).backward()
                scaler.step(self.optimizer)
                scaler.update()

                c_loss = loss.item()
                running_loss += c_loss
                pbar.set_postfix({"bpr_loss": c_loss})

                # --- memory cleanup ---
                del batch, user_idx, pos_item_meta, neg_item_meta
                del expanded_user_idx, pos_scores, neg_scores, repeated_pos_scores, loss

                if i % 100 == 0:
                    gc.collect()
                    torch.cuda.empty_cache()

            avg_loss = running_loss / len(self.loader)
            print(f"Epoch {epoch+1} — Avg BPR Loss: {avg_loss:.4f}")
            print(f"📏 overview_weight = {model.overview_weight.item():.4f}")

            # --- evaluation ---
            if (epoch + 1) % self.cfg.eval_every == 0:
                model.eval()
                with torch.no_grad():
                    print("🔍 Running evaluation...")
                    val_metrics = evaluate_on_sampled_pool(model, self.sampled_val_data, self.item_lookup, K=self.cfg.eval_k, device=device)

                metric_value = val_metrics.get(metric_key, -1)
                print(f"📈 {metric_key}: {metric_value:.4f} | Early Stopping Best: {best_metric:.4f}")

                if metric_value > best_metric:
                    best_metric = metric_value
                    patience_counter = 0
                    print("✅ Metric improved — resetting patience")
                    os.makedirs(os.path.dirname(self.cfg.model_save_path), exist_ok=True)
                    torch.save(model.state_dict(), self.cfg.model_save_path)
                    print(f"📦 Saved best model to {self.cfg.model_save_path}")
                else:
                    patience_counter += 1
                    print(f"⚠️ Metric did not improve — patience {patience_counter}/{self.cfg.early_stopping_patience}")

                if patience_counter >= self.cfg.early_stopping_patience:
                    print("⏹️ Early stopping triggered")
                    break

                gc.collect()
                torch.cuda.empty_cache()
                model.train()

        print("✅ Training complete. Restoring best model…")
        return model.load_state_dict(torch.load(self.cfg.model_save_path, weights_only=True))    
