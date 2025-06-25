from dataclasses import dataclass
import os, json, joblib
import pandas as pd
import numpy as np
from tqdm import tqdm

@dataclass
class SASRecDataPreparatorConfig:
    ratings_csv_path: str
    artifacts_dir: str = "artifacts/sasrec"
    leave_n_out_n: int = 1
    seed: int = 42

class SASRecDataPreparator:
    def __init__(self, cfg: SASRecDataPreparatorConfig):
        self.cfg = cfg
        self.artifacts_dir = cfg.artifacts_dir
        os.makedirs(self.artifacts_dir, exist_ok=True)
        pd.options.mode.chained_assignment = None
        np.random.seed(cfg.seed)
        print(f"🔧 Initialized SASRecDataPreparator (artifacts_dir='{self.artifacts_dir}')")

    def run(self):
        if self._artifacts_exist():
            print("📦 Loading cached artifacts…")
            self._load_artifacts()
        else:
            print("📥 Preparing data from raw ratings…")
            self._load_and_sort_ratings()
            self._map_ids()
            self._split_leave_n_out()            
            self._build_user2seen()
            self._build_user_histories(validate=True)
            self._save_artifacts()
        # Return only mappings and splits; histories are on disk
        return (
            self.train_df,
            self.test_df,
            self.user2idx,
            self.item2idx,
            self.user2seen
        )

    def _load_and_sort_ratings(self):
        print("  1/5 Loading & sorting ratings…")
        df = pd.read_csv(self.cfg.ratings_csv_path, usecols=["userId","movieId","timestamp"])
        df.sort_values(["userId","timestamp"], inplace=True)
        self.df = df.reset_index(drop=True)
        print(f"     → {len(self.df)} interactions loaded")

    def _map_ids(self):
        print("  2/5 Mapping IDs…")
        users = self.df["userId"].astype("category")
        items = self.df["movieId"].astype("category")
        self.df["user_idx"] = users.cat.codes
        self.df["item_idx"] = items.cat.codes + 1  # shift by +1 to reserve 0 for padding

        self.user2idx = {u: int(i) for i,u in enumerate(users.cat.categories)} 
        self.item2idx = {i: int(j + 1) for j,i in enumerate(items.cat.categories)} # shift by +1 to reserve 0 for padding
        self.num_users = len(self.user2idx)
        self.num_items = len(self.item2idx) + 1  # +1 for padding item (0)
        print(f"     → {self.num_users} users, {self.num_items} items (including padding at 0)")

    def _split_leave_n_out(self):
        print(f"  3/5 Leave-{self.cfg.leave_n_out_n}-Out split…")
        n = self.cfg.leave_n_out_n
        grouped = self.df.groupby("user_idx", group_keys=False)
        self.test_df  = grouped.tail(n).reset_index(drop=True)
        self.train_df = self.df.drop(self.test_df.index).reset_index(drop=True)
        
        # ensure train_df still sorted per user
        self.train_df.sort_values(["user_idx","timestamp"], inplace=True)
        print(f"     → Train: {len(self.train_df)} rows, Test: {len(self.test_df)} rows")

        self._filter_zero_train_users()
        self._reindex_user_ids()

    def _filter_zero_train_users(self):
        """
        After splitting, remove any user whose entire history
        ended up in test_df (i.e. zero rows in train_df).
        """
        # Users remaining in train
        train_users = set(self.train_df["user_idx"].unique())

        # Users present in test *before* filtering
        test_users_before = set(self.test_df["user_idx"].unique())

        # Perform the filter
        self.test_df = self.test_df[self.test_df["user_idx"].isin(train_users)].reset_index(drop=True)

        # Users present in test *after* filtering
        test_users_after = set(self.test_df["user_idx"].unique())

        print(f"🧹 Filtered zero-train users:")
        print(f"     → Test users before: {len(test_users_before)}")
        print(f"     → Test users after : {len(test_users_after)}")

    def _reindex_user_ids(self):
        """
        After filtering, remap user_idx to be contiguous [0, ..., N-1].
        Also updates user2idx and adjusts test/train accordingly.
        """
        print("🔁 Reindexing user IDs to be contiguous...")
        old_user_ids = sorted(self.train_df["user_idx"].unique())
        user_mapping = {old: new for new, old in enumerate(old_user_ids)}

        self.train_df["user_idx"] = self.train_df["user_idx"].map(user_mapping)
        self.test_df["user_idx"]  = self.test_df["user_idx"].map(user_mapping)

        # Update user2idx (reverse lookup of userId → user_idx)
        self.user2idx = {k: user_mapping[v] for k, v in self.user2idx.items() if v in user_mapping}
        self.num_users = len(user_mapping)
        print(f"     → Now {self.num_users} users in train/test split")

    def _build_user2seen(self):
        print("  4/5 Building user2seen…")
        self.user2seen = (
            self.train_df
            .groupby("user_idx")["item_idx"]
            .apply(set)
            .to_dict()
        )
        print(f"     → Built seen‐set for {len(self.user2seen)} users")

    def _build_user_histories(self, validate: bool = False):
        """
        Build two flat arrays:
        - user_ptr: size [num_users+1], pointers into user_hist
        - user_hist: flattened item histories for all users
        """
        print("  5/5 Building & saving user histories…")

        # 1) Group into lists for users that have train interactions
        grouped = self.train_df.groupby("user_idx")["item_idx"].apply(list)

        # ✴️ Safety check: Are user indices contiguous from 0 to N-1?
        actual_users = sorted(grouped.index.tolist())
        expected_users = list(range(len(actual_users)))
        assert actual_users == expected_users, (
            f"❌ train_df user_idx not contiguous: expected {expected_users[:5]}..., got {actual_users[:5]}..."
        )

        num_users = len(actual_users)
        print(f"     → Will build histories for {num_users} users")

        lengths = np.zeros(num_users, dtype=np.int64)
        for u, items in grouped.items():
            lengths[u] = len(items)

        # 2) Pointer array: cumulative sum of lengths
        ptr = np.zeros(num_users + 1, dtype=np.int64)
        ptr[1:] = np.cumsum(lengths, dtype=np.int64)

        total = int(ptr[-1])
        hist = np.empty(total, dtype=np.int32)

        print("    flattening user histories...")
        for u in tqdm(range(num_users), desc="    flattening user histories"):
            l = lengths[u]
            if l == 0:
                continue

            start, end = ptr[u], ptr[u+1]
            hist[start:end] = grouped[u]

        # ✴️ Final consistency checks
        assert len(hist) == total, "❌ Mismatch between hist and total length"
        assert ptr[-1] == len(hist), "❌ Last ptr value must equal length of hist"
        assert np.all(ptr[:-1] <= ptr[1:]), "❌ ptr must be monotonic"

        if validate:
            print("🔍 Validating pointer/index alignment with original grouped data…")
            num_errors = 0
            max_errors = 5
            for u in tqdm(range(num_users), desc="    validating user histories"):
                start, end = ptr[u], ptr[u+1]
                reconstructed = hist[start:end].tolist()
                expected = grouped[u]

                # Check length
                if len(reconstructed) != len(expected):
                    print(f"❌ Length mismatch for user {u}: hist={len(reconstructed)}, grouped={len(expected)}")
                    num_errors += 1
                    if num_errors >= max_errors: break
                    continue

                # Check values
                if reconstructed != expected:
                    print(f"❌ Value mismatch for user {u}:")
                    print(f"    grouped       = {expected}")
                    print(f"    reconstructed = {reconstructed}")
                    num_errors += 1
                    if num_errors >= max_errors: break

            if num_errors == 0:
                print("✅ All user histories validated successfully.")
            else:
                print(f"⚠️ Validation completed with {num_errors} mismatches.")

        print(f"     → Built histories for {num_users} users")
        print(f"     → user_hist (len={total}) and user_ptr (shape={ptr.shape}) saved")

        # 🧾 Show example from a random user
        example_user = np.random.randint(0, num_users)
        start, end = ptr[example_user], ptr[example_user+1]
        example_hist = hist[start:end].tolist()
        print(f"     → Example user {example_user} history: {example_hist}")

        # 3) Save to disk
        np.save(os.path.join(self.artifacts_dir, "user_ptr.npy"), ptr)
        np.save(os.path.join(self.artifacts_dir, "user_hist.npy"), hist)


    # def _build_user_histories(self):
    #     """
    #     Build two flat arrays:
    #      - user_ptr: size [num_users+1], pointers into user_hist
    #      - user_hist: flattened item histories for all users
    #     """
    #     print("  5/5 Building & saving user histories…")
    #     # 1) Group into lists for users that have train interactions
    #     grouped = self.train_df.groupby("user_idx")["item_idx"].apply(list)

    #     # 2) Build lengths array for ALL users (including those with zero train items)
    #     lengths = np.zeros(self.num_users, dtype=np.int64)
    #     for u, items in grouped.items():
    #         lengths[u] = len(items)

    #     # 3) Pointer array: cumulative sum of lengths
    #     ptr = np.zeros(self.num_users + 1, dtype=np.int64)
    #     ptr[1:] = np.cumsum(lengths, dtype=np.int64)

    #     total = int(ptr[-1])
    #     hist = np.empty(total, dtype=np.int32)

    #     # 4) Flatten histories with a progress bar
    #     for u in tqdm(range(self.num_users), desc="    flattening user histories"):
    #         l = lengths[u]
    #         if l == 0:
    #             continue
    #         start, end = ptr[u], ptr[u+1]
    #         hist[start:end] = grouped[u]

    #     # 5) Save to disk
    #     np.save(os.path.join(self.artifacts_dir, "user_ptr.npy"), ptr)
    #     np.save(os.path.join(self.artifacts_dir, "user_hist.npy"), hist)
    #     print(f"     → user_hist (len={total}) and user_ptr saved")

    def _save_artifacts(self):
        print("💾 Saving artifacts…")
        p = self.artifacts_dir
        self.train_df.to_parquet(os.path.join(p,"train_df.parquet"), index=False)
        self.test_df .to_parquet(os.path.join(p,"test_df.parquet"),  index=False)
        with open(os.path.join(p,"user2idx.json"), "w") as f:  json.dump(self.user2idx, f)
        with open(os.path.join(p,"item2idx.json"), "w") as f:  json.dump(self.item2idx, f)
        joblib.dump(self.user2seen, os.path.join(p,"user2seen.pkl"))
        print(f"     → All artifacts written to '{p}'")

    def _load_artifacts(self):
        p = self.artifacts_dir
        print("  Loading DataFrames…")
        self.train_df = pd.read_parquet(os.path.join(p,"train_df.parquet"))
        self.test_df  = pd.read_parquet(os.path.join(p,"test_df.parquet"))
        print("  Loading maps & sets…")
        with open(os.path.join(p,"user2idx.json")) as f: self.user2idx = json.load(f)
        with open(os.path.join(p,"item2idx.json")) as f: self.item2idx = json.load(f)
        self.user2seen = joblib.load(os.path.join(p,"user2seen.pkl"))
        print("✅ Artifacts loaded")

    def _artifacts_exist(self):
        p = self.artifacts_dir
        must = ["train_df.parquet","test_df.parquet","user2idx.json","item2idx.json","user2seen.pkl","user_ptr.npy","user_hist.npy"]
        return all(os.path.exists(os.path.join(p,f)) for f in must)
