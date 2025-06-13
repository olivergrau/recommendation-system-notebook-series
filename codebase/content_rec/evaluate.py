import numpy as np
from random import sample
import json
import gc
from pathlib import Path
import pandas as pd
import scipy.sparse as sp
from scipy.sparse import load_npz, csr_matrix, vstack
from codebase.content_rec.explain import analyze_recommendation_quality

def _make_stats_json_safe(stats: dict) -> dict:
    # 1) Convert the top_10_most_common DataFrame into a serializable dict
    if "top_10_most_common" in stats:
        df = stats["top_10_most_common"]
        # make it { item_id: count, ... }
        stats["top_10_most_common"] = df["count"].to_dict()

    # 2) Recursively convert numpy scalars to native Python
    for k, v in list(stats.items()):
        if isinstance(v, (np.integer, np.int64)):
            stats[k] = int(v)
        elif isinstance(v, (np.floating, np.float64)):
            stats[k] = float(v)
        # leave lists and dicts alone (their contents should already be safe)
    return stats

def evaluate_configuration(
    *,
    x_items_path: Path,
    chunks_folder: Path,
    user_id_mapping_path: Path,
    movie_id_mapping_path: Path,
    ratings_csv_path: Path,
    metadata_csv_path: Path,
    num_loaded_chunks: int = 5,
    sample_size: int = 1000,
    top_n: int = 10,
    output_dir: Path
):
    """
    Load data, run analyze_recommendation_quality, save results.

    Parameters
    ----------
    x_items_path : Path
        Path to the X_items.npz file.
    chunks_folder : Path
        Directory containing user profile chunk .npz files.
    user_id_mapping_path : Path
        CSV mapping userId to row_index.
    movie_id_mapping_path : Path
        CSV mapping movieId to row_index.
    ratings_csv_path : Path
        CSV of raw ratings with columns ['userId','movieId','rating'].
    metadata_csv_path : Path
        CSV of movies metadata (must include 'vote_count').
    num_loaded_chunks : int
        Number of user profile chunks to load.
    sample_size : int
        Number of users to sample in evaluation.
    top_n : int
        Number of recommendations per user.
    output_dir : Path
        Directory to save stats.json and item_freq_df.csv.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load X_items
    X_items = load_npz(x_items_path)

    # 2. Load user profile chunks
    chunks = []
    for i, npz_file in enumerate(sorted(chunks_folder.glob("*.npz"))):
        if i >= num_loaded_chunks:
            break
        chunk = load_npz(npz_file)
        chunks.append(chunk)
        del chunk
        gc.collect()
    X_user_profiles = vstack(chunks).tocsr()

    # 3. Build R matrix
    # 3.1 load mappings
    user_map = pd.read_csv(user_id_mapping_path)
    user2idx = dict(zip(user_map.iloc[:, 0], user_map["row_index"]))
    item_map = pd.read_csv(movie_id_mapping_path)
    movie2idx = dict(zip(item_map.iloc[:, 0], item_map["row_index"]))

    # 3.2 load ratings
    ratings = pd.read_csv(ratings_csv_path)
    ratings = ratings[
        ratings["userId"].isin(user2idx) &
        ratings["movieId"].isin(movie2idx)
    ].copy()
    ratings["user_idx"] = ratings["userId"].map(user2idx)
    ratings["item_idx"] = ratings["movieId"].map(movie2idx)

    rows = ratings["user_idx"].to_numpy()
    cols = ratings["item_idx"].to_numpy()
    data = ratings["rating"].to_numpy(dtype=np.float32)
    num_users = len(user2idx)
    num_items = X_items.shape[0]
    R = csr_matrix((data, (rows, cols)), shape=(num_users, num_items))
    del ratings
    gc.collect()

    # 4. Load and align metadata
    movies_df = pd.read_csv(metadata_csv_path)
    movie_map = pd.read_csv(movie_id_mapping_path)
    movie2idx = dict(zip(movie_map["movieId"], movie_map["row_index"]))
    movies_df["row_index"] = movies_df["movieId"].map(movie2idx)
    movies_df = movies_df.set_index("row_index")
    movies_df = movies_df.loc[movies_df.index.intersection(np.arange(num_items))]

    # 5. Run evaluation
    item_freq_df, stats = analyze_recommendation_quality(
        X_user_profiles=X_user_profiles,
        X_items=X_items,
        R=R,
        item_metadata=movies_df,
        sample_size=sample_size,
        top_n=top_n
    )

    # 6. Save results
    stats = _make_stats_json_safe(stats)

    # 6.1 stats
    with open(output_dir / "stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    # 6.2 item frequencies
    item_freq_df.to_csv(output_dir / "item_freq_df.csv")

    print(f"✅ Evaluation complete. Results saved to {output_dir}")


def evaluate_sparse_content_based(
    R_train: csr_matrix,
    R_test:  csr_matrix,
    X_items,
    recommend_func,           # recommend_top_n
    K: int = 10,
    max_users: int = 500,
    batch_size: int = None    # if None, use all eval_users in one batch
):
    # 1) find users in both train and test
    test_users  = np.unique(R_test.nonzero()[0])
    train_users = np.unique(R_train.nonzero()[0])
    eligible    = np.intersect1d(test_users, train_users)
    if eligible.size == 0:
        raise ValueError("No overlapping users between R_train and R_test")

    # 2) sample
    if eligible.size > max_users:
        eval_users = sample(list(eligible), max_users)
    else:
        eval_users = list(eligible)

    # prepare accumulators
    hits       = 0
    total_test = 0
    hit_users  = 0

    # 3) chunk evaluation
    if batch_size is None:
        batches = [eval_users]
    else:
        batches = [
            eval_users[i : i + batch_size]
            for i in range(0, len(eval_users), batch_size)
        ]

    for batch in batches:
        # build profile rows for this batch
        profiles = []
        for u in batch:
            row     = R_train.getrow(u)          # [1 × num_items]
            items   = row.indices
            weights = row.data.reshape(-1, 1)
            M       = X_items[items]
            if hasattr(M, "multiply"):
                W       = M.multiply(weights)
                prof    = W.sum(axis=0)
            else:
                prof    = (weights * M).sum(axis=0)
            norm = weights.sum()
            if norm > 0:
                prof = prof / norm
            # convert any numpy.matrix to sparse CSR
            if isinstance(prof, np.matrix):
                prof = csr_matrix(prof)
            profiles.append(prof)
        # stack into a [batch_size × num_features] CSR
        X_batch_profiles = vstack(profiles).tocsr()

        # 4) get recommendations for the whole batch
        recs_batch = recommend_func(
            X_batch_profiles,
            X_items,
            R=R_train,
            user_indices=batch,
            top_n=K
        )
        # ensure array of shape [batch_size, K]
        recs_batch = np.array(recs_batch)

        # 5) compute metrics for each user in batch
        for u, recs in zip(batch, recs_batch):
            true = set(R_test.getrow(u).indices)
            if not true:
                continue
            hits     += len(set(recs).intersection(true))
            total_test += len(true)
            hit_users += 1 if set(recs).intersection(true) else 0

    n = len(eval_users)
    precision = hits / (n * K)
    recall    = hits / total_test if total_test > 0 else 0
    hit_rate  = hit_users / n

    print(f"📊 Precision@{K}: {precision:.4f}")
    print(f"📊 Recall@{K}:    {recall:.4f}")
    print(f"📊 Hit Rate@{K}:  {hit_rate:.4f}")

    return precision, recall, hit_rate