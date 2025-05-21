import os
import gc
import numpy as np
import pandas as pd
from tqdm import tqdm
from scipy.sparse import csr_matrix, vstack, save_npz, load_npz
from collections import defaultdict


class UserProfileEngineer:
    def __init__(self, *,
                 ratings_path: str,
                 item_feature_matrix_path: str,
                 movie_id_mapping: dict,
                 output_dir: str,
                 min_ratings: int = 5,
                 chunk_size: int = 5000):
        """
        Initialize the user profile engineer.

        Args:
            ratings_path: Path to the ratings CSV file.
            movies_metadata_path: Path to aligned movies CSV (used for sanity, not critical).
            item_feature_matrix_path: Path to sparse item feature matrix (X_items.npz).
            movie_id_mapping: Dict mapping movieId → row index in X_items.
            output_dir: Directory to save output artifacts.
            min_ratings: Minimum number of ratings per user.
            chunk_size: Number of user profiles to store per chunk.
        """
        self.ratings_path = ratings_path
        self.item_feature_matrix_path = item_feature_matrix_path
        self.movie_id_mapping = movie_id_mapping
        self.output_dir = output_dir
        self.min_ratings = min_ratings
        self.chunk_size = chunk_size

        os.makedirs(self.output_dir, exist_ok=True)
        self.chunk_dir = os.path.join(self.output_dir, "chunks")
        os.makedirs(self.chunk_dir, exist_ok=True)

    def run_full_pipeline(self):
        self.load_data()
        self.filter_and_align()
        self.build_user_profiles()
        self.save_user_id_mapping()

    def load_data(self):
        print("📥 Loading ratings and item feature matrix...")
        self.ratings_df = pd.read_csv(self.ratings_path)
        self.X_items = load_npz(self.item_feature_matrix_path)
        
        print(f"✅ Ratings: {len(self.ratings_df)} entries")
        print(f"✅ X_items shape: {self.X_items.shape}")

    def filter_and_align(self):
        print("🔧 Filtering and aligning data...")
        # Filter ratings to movies with content features
        self.ratings_df = self.ratings_df[self.ratings_df["movieId"].isin(self.movie_id_mapping)]

        # Filter users with sufficient interactions
        user_counts = self.ratings_df["userId"].value_counts()
        eligible_users = user_counts[user_counts >= self.min_ratings].index
        self.ratings_df = self.ratings_df[self.ratings_df["userId"].isin(eligible_users)]

        # Map movieId → feature matrix row
        self.ratings_df["movie_row"] = self.ratings_df["movieId"].map(self.movie_id_mapping)

        # Create user → (movie_row, rating) map
        ratings_compact = self.ratings_df[["userId", "movie_row", "rating"]].sort_values("userId")
        self.user_movie_map = (
            ratings_compact
            .groupby("userId")[["movie_row", "rating"]]
            .apply(lambda df: list(zip(df["movie_row"].values, df["rating"].values)))
            .to_dict()
        )

        self.user_ids = sorted(self.user_movie_map.keys())
        self.user_id_to_index = {uid: idx for idx, uid in enumerate(self.user_ids)}

        print(f"✅ Retained {len(self.user_ids)} users with at least {self.min_ratings} ratings")

    def build_user_profiles(self):
        print("🔄 Building and saving user profile chunks...")
        chunk_index = 0
        current_rows = []

        for i, user_id in enumerate(tqdm(self.user_ids)):
            entries = self.user_movie_map[user_id]
            rows, weights = zip(*entries)
            weights = np.array(weights).reshape(-1, 1)

            item_vectors = self.X_items[np.array(rows)]
            weighted_vectors = item_vectors.multiply(weights)
            profile_vec = weighted_vectors.sum(axis=0)
            profile_vec = csr_matrix(profile_vec)
            profile_vec.data /= weights.sum()
            profile_vec = profile_vec.multiply(profile_vec > 1e-6)  # optional sparsity pruning

            current_rows.append(profile_vec)

            # Write chunk when full or at end
            if len(current_rows) == self.chunk_size or i == len(self.user_ids) - 1:
                chunk_matrix = vstack(current_rows).tocsr()
                chunk_path = os.path.join(self.chunk_dir, f"user_profiles_chunk_{chunk_index:03d}.npz")
                save_npz(chunk_path, chunk_matrix, compressed=True)

                print(f"💾 Saved chunk {chunk_index:03d} with {len(current_rows)} users → {chunk_path}")
                chunk_index += 1
                current_rows = []
                gc.collect()

    def save_user_id_mapping(self):
        path = os.path.join(self.output_dir, "user_id_mapping.csv")
        pd.Series(self.user_id_to_index).rename("row_index").to_csv(path, header=True)
        print(f"✅ Saved userId → row index mapping: {path}")
