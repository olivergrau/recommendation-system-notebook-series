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
class DataPrepConfig:
    ratings_csv_path: str
    artifacts_dir: str = "artifacts/two_tower"
    metadata_path: str = "data/ml-32m/movies_enriched_tags.csv"
    rating_threshold: float = 4.0
    leave_n_out_n: int = 1
    seed: int = 42


class TwoTowerDataPreparator:
    def __init__(self, config: DataPrepConfig):
        self.cfg = config
        self.user_id_map = {}
        self.item_id_map = {}

        self.R_train = None
        self.R_test = None
 
    def run(self):
        os.makedirs(self.cfg.artifacts_dir, exist_ok=True)

        # Create Ratings Data
        self._load_and_filter_data()
        self._create_user_item_mappings()
        self._leave_n_out_split()
        
        # Load and prepare metadata
        self._load_and_prepare_meta_data()
        self._impute_missing_values()
        self._prepare_categorial_data()
        self._prepare_overview_embeddings()
        self._build_item_meta_vector_data()
        self._save_artifacts()

        print(f"✅ Data preparation complete. Artifacts written to {self.cfg.artifacts_dir}")

    def _load_and_filter_data(self):
        print("Loading ratings data...")
        
        rating_threshold = self.cfg.rating_threshold
        ratings_csv_path = self.cfg.ratings_csv_path
        
        if not os.path.exists(ratings_csv_path):
            raise FileNotFoundError(f"Ratings CSV file not found at {ratings_csv_path}")
        
        ratings_csv_path = "data/ml-32m/ratings.csv"
        artifacts_dir = self.cfg.artifacts_dir

        os.makedirs(artifacts_dir, exist_ok=True)

        df = pd.read_csv(ratings_csv_path)
        self.df = df[df["rating"] >= rating_threshold]

        print(f"🔍 Loaded and filtered ratings: {len(df)} rows remain.")

    def _create_user_item_mappings(self):
        print("Creating user and item mappings...")
        
        users = sorted(self.df["userId"].unique())
        items = sorted(self.df["movieId"].unique())
        
        self.user_id_map = {int(raw_id): int(idx) for idx, raw_id in enumerate(users)}
        self.item_id_map = {int(raw_id): int(idx) for idx, raw_id in enumerate(items)}

        self.df["user_idx"] = self.df["userId"].map(self.user_id_map)
        self.df["item_idx"] = self.df["movieId"].map(self.item_id_map)

        # Sort by user_idx and timestamp so each user's interactions are in ascending time order
        self.df.sort_values(["user_idx", "timestamp"], inplace=True)

        print(f"✅ Created mappings: {len(self.user_id_map)} users, {len(self.item_id_map)} items.")
    
    def _leave_n_out_split(self):
        print("Performing leave-n-out split...")
        
        # Leave N out split
        n = self.cfg.leave_n_out_n # we start with 5, but this can be adjusted

        # 1) Select each user's last N rows as test
        self.test_df = self.df.groupby(
            "user_idx",
            as_index=False,
            sort=False
        ).tail(n)

        # 2) All other rows become train
        train_df = self.df.drop(self.test_df.index)

        # 3) Save pairs for building CSR matrices
        train_pairs = list(zip(train_df["user_idx"], train_df["item_idx"]))
        test_pairs  = list(zip(self.test_df["user_idx"],  self.test_df["item_idx"]))

        print(f"📊 Split data into {len(train_pairs)} train pairs and {len(test_pairs)} test pairs with N = {n}.")

        # Build Interaction Matrices
        num_users = len(self.user_id_map)
        num_items = len(self.item_id_map)

        # Train matrix construction
        train_u = [u for (u, _) in train_pairs]
        train_i = [i for (_, i) in train_pairs]
        train_data = np.ones(len(train_pairs), dtype=np.float32)

        # Test matrix construction
        test_u = [u for (u, _) in test_pairs]
        test_i = [i for (_, i) in test_pairs]
        test_data = np.ones(len(test_pairs), dtype=np.float32)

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

        self.train_df = train_df

    def _save_artifacts(self):
        os.makedirs(self.cfg.artifacts_dir, exist_ok=True)

        # We persist `test_df` (created during Leave-N-Out splitting) as a Parquet file for downstream use in evaluation and validation sampling.
        self.test_df.to_parquet(os.path.join(self.cfg.artifacts_dir, "test_df.parquet"), index=False)

        print(f"📦 Saved test DataFrame with {len(self.test_df)} rows to {self.cfg.artifacts_dir}/test_df.parquet.")

        save_npz(os.path.join(self.cfg.artifacts_dir, "R_train.npz"), self.R_train)
        save_npz(os.path.join(self.cfg.artifacts_dir, "R_test.npz"), self.R_test)

        print(f"✅ Saved train and test matrices with shapes {self.R_train.shape} and {self.R_test.shape}.")

        with open(os.path.join(self.cfg.artifacts_dir, "user_id_map.json"), "w") as f:
            json.dump(self.user_id_map, f)

        print(f"🗺️ User ID map saved with {len(self.user_id_map)} entries.")

        with open(os.path.join(self.cfg.artifacts_dir, "item_id_map.json"), "w") as f:
            json.dump(self.item_id_map, f)

        print(f"🗺️ Item ID map saved with {len(self.item_id_map)} entries.")

        print("👤 Example user:", self.train_df["user_idx"].iloc[0])
        print("✅ Train items:", self.R_train[0].indices)
        print("🧪 Test items :", self.R_test[0].indices)

        assert set(self.R_train[0].indices).isdisjoint(self.R_test[0].indices), "Train/test overlap!"
        print("✅ No overlap between train and test items for the first user.")

        with open(os.path.join(self.cfg.artifacts_dir, "genre2id.json"), "w") as f:
            json.dump(self.genre2id, f)

        print(f"🗺️ Genre ID map saved with {len(self.genre2id)} entries.")

        with open(os.path.join(self.cfg.artifacts_dir, "tag2id.json"), "w") as f:
            json.dump(self.tag2id, f)

        print(f"🗺️ Tag ID map saved with {len(self.tag2id)} entries.")

        with open(os.path.join(self.cfg.artifacts_dir, "lang2id.json"), "w") as f:
            json.dump(self.lang2id, f)

        print(f"🗺️ Lang ID map saved with {len(self.lang2id)} entries.")

        with open(os.path.join(self.cfg.artifacts_dir, "country2id.json"), "w") as f:
            json.dump(self.country2id, f)

        print(f"🗺️ Country ID map saved with {len(self.country2id)} entries.")

        torch.save(self.overview_embeddings, os.path.join(self.cfg.artifacts_dir, "overview_embeddings.pt"))
        print(f"✅ Saved overview embeddings: shape {self.overview_embeddings.shape}")

        # === Save Slimmed Metadata, because full metadata with BERT embeddings are to large ===
        with open(os.path.join(self.cfg.artifacts_dir, "item_metadata.pkl"), "wb") as f:
            joblib.dump(self.item_meta, f)

        print(f"📦 Saved lightweight item_meta")

    def _load_and_prepare_meta_data(self):
        """
        Load and prepare item metadata for the Two-Tower model.
        This includes genres, tags, languages, countries, and overview embeddings.
        """
        
        # Load metadata
        df_meta = pd.read_csv(self.cfg.metadata_path)
        print(f"📄 Loaded metadata: {df_meta.shape[0]} movies")

        # Filter to items in map
        df_meta = df_meta[df_meta["movieId"].isin(self.item_id_map.keys())].copy()
        df_meta["item_idx"] = df_meta["movieId"].map(self.item_id_map)

        self.df_meta = df_meta

        print(f"✅ Filtered to {df_meta.shape[0]} items in training set")
    
    def _impute_missing_values(self):
                        
        # --- Language ---
        lang_set = sorted(self.df_meta["original_language"].dropna().unique().tolist() + ["unknown"])
        lang2idx = {lang: i for i, lang in enumerate(lang_set)}

        print(f"🌐 Language mapping: {lang2idx}")

        self.df_meta["original_language"] = self.df_meta["original_language"].fillna("unknown")
        self.df_meta["origin_country"] = self.df_meta["origin_country"].fillna("unknown")

        # --- Budget ---
        self.df_meta["budget"] = self.df_meta["budget"].fillna(0)
        self.df_meta["budget_log"] = np.log1p(self.df_meta["budget"])

        # --- Runtime ---
        self.df_meta["runtime"] = self.df_meta["runtime"].fillna(0)

        # --- Release Date Handling ---
        self.df_meta["release_date"] = self.df_meta["release_date"].fillna("1900-01-01")  # fallback to very old
        self.df_meta["release_date_parsed"] = pd.to_datetime(self.df_meta["release_date"], format="%Y-%m-%d", errors="coerce")

        # Extract release year (int)
        self.df_meta["release_year"] = self.df_meta["release_date_parsed"].dt.year.fillna(0).astype(int)

        # Normalize release year to [0, 1] (excluding unknowns)
        valid_years = self.df_meta["release_year"].replace(0, pd.NA)
        min_year = valid_years.min()
        max_year = valid_years.max()

        self.df_meta["release_year_norm"] = (
            (self.df_meta["release_year"] - min_year) / (max_year - min_year)
        ).fillna(0.0)

        # --- Sanity check ---
        self._scan_for_missing_values()

    def _scan_for_missing_values(self):
        print("🔍 Scanning DataFrame for missing or imputation-worthy values...\n")

        df = self.df_meta.copy()

        critical_columns = [
            "genres", "original_language",
            "origin_country", "runtime",
            "release_year_norm", "budget_log"
        ]
        for col in critical_columns:
            if col not in df.columns:
                print(f"❗ Critical column '{col}' is missing from the DataFrame!")
                sys.exit(1)
        
        stop = False
        for col in critical_columns:
            n_missing = df[col].isnull().sum()
            example_vals = df[col].dropna().head(5).tolist()

            print(f"📌 Column: '{col}'")
            if n_missing > 0:
                print(f"  ❗ Missing entries: {n_missing}")
                stop = True
            else:
                print(f"  ✅ No missing entries")

            # Special checks for list-like or string-encoded features
            if df[col].dtype == object:
                empty_like = df[col].apply(lambda x: (isinstance(x, str) and x.strip() in {"", "[]", "{}"}) or x == [] or x is None)
                n_empty = empty_like.sum()
                if n_empty > 0:
                    print(f"  ⚠️  Empty or malformed entries: {n_empty}")
                    stop = True

            print(f"  🔎 Sample values: {example_vals}\n")
        
        if stop:
            print("❗ Stopping due to missing or malformed data. Please fix these issues before proceeding.")
            sys.exit(1)

        del df

    def _prepare_categorial_data(self):
        
        print("Preparing categorical data...")

        def build_vocab_and_index(column_values, split_by="|"):
            """
            Build a vocabulary and index map from a list of delimited strings.
            
            Args:
                column_values: list or Series of strings like "Action|Drama"
                split_by: delimiter character
                
            Returns:
                vocab (List[str]): list of unique tokens
                token2id (Dict[str, int])
            """
            vocab = set()
            for entry in column_values.dropna():
                tokens = entry.split(split_by)
                vocab.update([token.strip() for token in tokens if token.strip()])
            
            vocab = sorted(list(vocab))
            token2id = {token: idx for idx, token in enumerate(vocab)}
            
            return vocab, token2id

        # Build vocabularies
        genre_vocab, self.genre2id = build_vocab_and_index(self.df_meta["genres"])
        tag_vocab, self.tag2id = build_vocab_and_index(self.df_meta["tags_by_users"])
        lang_vocab, self.lang2id = build_vocab_and_index(self.df_meta["original_language"], split_by=None)
        country_vocab, self.country2id = build_vocab_and_index(self.df_meta["origin_country"], split_by="|")

        print(f"🎭 Genres   : {len(genre_vocab)} unique")
        print(f"🏷️ Tags     : {len(tag_vocab)} unique")
        print(f"🌐 Language : {len(lang_vocab)} unique")
        print(f"🌍 Country  : {len(country_vocab)} unique")

        # Map each item to a list of indices
        def encode_tokens(row_value, token2id, split_by="|"):
            if pd.isna(row_value):
                return []
            
            tokens = row_value.split(split_by) if split_by else [row_value]
            
            return [token2id[token.strip()] for token in tokens if token.strip() in token2id]

        self.df_meta["genre_ids"] = self.df_meta["genres"].apply(lambda x: encode_tokens(x, self.genre2id, split_by="|"))
        self.df_meta["tag_ids"] = self.df_meta["tags_by_users"].apply(lambda x: encode_tokens(x, self.tag2id, split_by="|"))
        self.df_meta["lang_id"] = self.df_meta["original_language"].apply(lambda x: encode_tokens(x, self.lang2id, split_by=None))
        self.df_meta["country_ids"] = self.df_meta["origin_country"].apply(lambda x: encode_tokens(x, self.country2id, split_by="|"))

    def _prepare_overview_embeddings(self):
        
        # Load pre-trained model and tokenizer
        tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
        bert_model = DistilBertModel.from_pretrained("distilbert-base-uncased")
        bert_model.eval()

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        bert_model.to(device)

        class OverviewDataset(Dataset):
            def __init__(self, df, max_len=128):
                self.texts = df["overview"].fillna("").tolist()
                self.item_indices = df["item_idx"].tolist()
                self.max_len = max_len

            def __len__(self):
                return len(self.texts)

            def __getitem__(self, idx):
                text = self.texts[idx]
                item_idx = self.item_indices[idx]
                encoding = tokenizer(
                    text,
                    max_length=self.max_len,
                    truncation=True,
                    padding="max_length",
                    return_tensors="pt"
                )
                return {
                    "item_idx": item_idx,
                    "input_ids": encoding["input_ids"].squeeze(0),
                    "attention_mask": encoding["attention_mask"].squeeze(0)
                }

        dataset = OverviewDataset(self.df_meta, max_len=128)
        dataloader = DataLoader(dataset, batch_size=64, shuffle=False)

        embedding_dim = bert_model.config.hidden_size  # 768 for DistilBERT
        num_items = len(dataset)
        overview_embeddings = torch.zeros(num_items, embedding_dim)

        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Embedding overviews"):
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                item_indices = batch["item_idx"]

                outputs = bert_model(input_ids=input_ids, attention_mask=attention_mask)
                cls_embeddings = outputs.last_hidden_state[:, 0, :]  # CLS token
                cls_embeddings = cls_embeddings.cpu()

                for i, idx in enumerate(item_indices):
                    overview_embeddings[idx] = cls_embeddings[i]

        self.overview_embeddings = overview_embeddings
        #torch.save(overview_embeddings, os.path.join(self.artifacts_dir, "/overview_embeddings.pt"))
        #print(f"✅ Saved overview embeddings: shape {overview_embeddings.shape}")

    def _build_item_meta_vector_data(self):

        # === Helper to rebuild ID lists from token strings ===
        def encode_tokens(row_value, token2id, split_by="|"):
            if pd.isna(row_value):
                return []
            tokens = row_value.split(split_by) if split_by else [row_value]
            return [token2id[token.strip()] for token in tokens if token.strip() in token2id]

        # === Rebuild Structured Fields ===
        self.df_meta["genre_ids"] = self.df_meta["genres"].apply(lambda x: encode_tokens(x, self.genre2id, "|"))
        self.df_meta["tag_ids"] = self.df_meta["tags_by_users"].apply(lambda x: encode_tokens(x, self.tag2id, "|"))
        self.df_meta["lang_id"] = self.df_meta["original_language"].apply(lambda x: encode_tokens(x, self.lang2id, None))
        self.df_meta["country_ids"] = self.df_meta["origin_country"].apply(lambda x: encode_tokens(x, self.country2id, "|"))

        # === Slimmed item_meta (no overview_emb, just index) ===
        item_meta = {}
        for _, row in self.df_meta.iterrows():
            idx = row["item_idx"]
            item_meta[idx] = {
                "genre_ids": row["genre_ids"],
                "tag_ids": row["tag_ids"],
                "lang_id": row["lang_id"][0] if row["lang_id"] else None,
                "country_ids": row["country_ids"],
                "overview_idx": idx,  # used to index into overview_embeddings
                "runtime": float(row["runtime"]),
                "release_year_norm": int(row["release_year_norm"]),
                "budget_log": float(row["budget_log"])
            }

        print(f"✅ Slimmed item_meta dictionary ready with {len(item_meta)} items.")

        self.item_meta = item_meta

        
