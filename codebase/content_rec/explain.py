import numpy as np
import pandas as pd
from collections import Counter
import random
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity, cosine_distances
from math import log

def explain_user_recommendations(user_id, X_user_profiles, X_items, feature_blocks, top_n=5):
    user_vector = X_user_profiles[user_id]

    # Compute scores for all items
    scores = user_vector.dot(X_items.T).toarray().flatten()

    # Top-N item indices
    top_indices = np.argsort(scores)[::-1][:top_n]
    top_scores = scores[top_indices]

    print(f"\n📌 User {user_id} — Top-{top_n} Recommendations")

    for rank, (item_idx, score) in enumerate(zip(top_indices, top_scores), start=1):
        print(f"\n🔹 Rank {rank}: Item {item_idx}, Score: {score:.4f}")

        # Decompose feature contributions
        contributions = {}
        for name, slc in feature_blocks.items():
            user_block = user_vector[:, slc]
            item_block = X_items[item_idx, slc]
            contrib = user_block.multiply(item_block).sum()
            contributions[name] = contrib

        # Normalize contributions for visualization
        total = sum(contributions.values())
        normed = {k: v / total if total != 0 else 0 for k, v in contributions.items()}

        # Bar chart
        plt.figure(figsize=(6, 3))
        plt.bar(normed.keys(), normed.values())
        plt.title(f"Feature Contribution for Item {item_idx}")
        plt.ylabel("Normalized Contribution")
        plt.ylim(0, 1)
        plt.grid(axis='y', linestyle='--', alpha=0.5)
        plt.tight_layout()
        plt.show()

def compute_feature_block_slices(feature_names_file: str):
    with open(feature_names_file, "r") as f:
        feature_names = [line.strip() for line in f.readlines()]
    
    # Count how many features belong to each block
    n_genres    = sum(f.startswith("genre_") for f in feature_names)
    n_langs     = sum(f.startswith("original_lang") for f in feature_names)
    n_countries = sum(f.startswith("origin_country_group") for f in feature_names)
    n_numeric   = sum(f.endswith("_norm") for f in feature_names)
    n_tags      = sum(f.startswith("tag:") for f in feature_names)
    n_overview  = sum(f.startswith("overview:") for f in feature_names)

    # Compute absolute slice indices
    idx_genres     = 0
    idx_langs      = idx_genres + n_genres
    idx_countries  = idx_langs + n_langs
    idx_numeric    = idx_countries + n_countries
    idx_tags       = idx_numeric + n_numeric
    idx_overview   = idx_tags + n_tags

    # Return dictionary of slices
    slices = {
        "Genres":    slice(idx_genres, idx_langs),
        "Language":  slice(idx_langs, idx_countries),
        "Country":   slice(idx_countries, idx_numeric),
        "Numerical": slice(idx_numeric, idx_tags),
        "Tags":      slice(idx_tags, idx_overview),
        "Overview":  slice(idx_overview, idx_overview + n_overview),
    }

    counts = {
        "Genres": n_genres,
        "Language": n_langs,
        "Country": n_countries,
        "Numerical": n_numeric,
        "Tags": n_tags,
        "Overview": n_overview
    }

    return slices, counts


def plot_user_centrality_histogram(X_user_profiles):
    """
    Computes and plots cosine similarity of user profiles to the global mean user profile.
    
    Parameters:
        X_user_profiles: csr_matrix or ndarray of user profile vectors
    """
    # Compute mean user profile vector
    if hasattr(X_user_profiles, "mean"):
        mean_user_vec = X_user_profiles.mean(axis=0).A1
    else:
        mean_user_vec = np.mean(X_user_profiles, axis=0)

    # Cosine similarity to mean user profile
    sim_to_mean = cosine_similarity(X_user_profiles, mean_user_vec.reshape(1, -1)).flatten()

    # Plot histogram
    plt.figure(figsize=(10, 5))
    plt.hist(sim_to_mean, bins=50, color='salmon', edgecolor='black')
    plt.title("Cosine Similarity to Mean User Profile")
    plt.xlabel("Cosine Similarity")
    plt.ylabel("Number of Users")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    return sim_to_mean

def diagnose_central_vectors(X_items, idx2item, movies_df, top_k=20):
    """
    Diagnose central vectors in a content-based item matrix by:
    1. Computing similarity of each item to the global mean vector
    2. Showing the top-k most central items
    3. Plotting the distribution of similarities

    Parameters:
        X_items: sparse or dense item feature matrix
        idx2item: dict mapping row index → movieId
        movies_df: DataFrame containing movie metadata (must include 'movieId')
        top_k: number of most central items to return
    """
    # Step 1: Compute mean vector
    if hasattr(X_items, "mean"):
        mean_item_vec = X_items.mean(axis=0).A1
    else:
        mean_item_vec = np.mean(X_items, axis=0)

    # Step 2: Compute cosine similarity to mean vector
    similarity_to_mean = cosine_similarity(X_items, mean_item_vec.reshape(1, -1)).flatten()

    # Step 3: Plot histogram
    plt.figure(figsize=(10, 5))
    plt.hist(similarity_to_mean, bins=50, color='cornflowerblue', edgecolor='black')
    plt.title("Cosine Similarity to Mean Item Vector")
    plt.xlabel("Cosine Similarity")
    plt.ylabel("Number of Items")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # Step 4: Find top-k most central items
    top_idxs = np.argsort(-similarity_to_mean)[:top_k]
    top_movie_ids = [idx2item[i] for i in top_idxs]

    # Step 5: Display metadata for central items
    top_central_movies = movies_df[movies_df["movieId"].isin(top_movie_ids)].copy()
    top_central_movies["cosine_to_mean"] = [
        similarity_to_mean[i] for i in top_idxs
    ]

    return top_central_movies.sort_values("cosine_to_mean", ascending=False).reset_index(drop=True)

def get_top_contributing_features(item_vector, feature_names, top_k=10, threshold=0.01):
    """
    Given a sparse or dense item vector, extract the top-k contributing feature names.
    
    Parameters:
        item_vector: 1D array or sparse row vector
        feature_names: list of all feature names aligned to item vector indices
        top_k: number of top features to return
        threshold: ignore features with values below this

    Returns:
        DataFrame with top features and their values
    """
    # Convert sparse to dense if needed
    if hasattr(item_vector, "toarray"):
        item_vector = item_vector.toarray().flatten()
    
    # Filter non-zero / non-trivial entries
    nonzero_indices = np.where(item_vector > threshold)[0]
    nonzero_values = item_vector[nonzero_indices]

    # Sort and take top-K
    top_indices = nonzero_indices[np.argsort(-nonzero_values)[:top_k]]
    top_features = [(feature_names[i], item_vector[i]) for i in top_indices]

    return pd.DataFrame(top_features, columns=["Feature", "Value"])

# Define the evaluation function
def analyze_recommendation_overlap(X_user_profiles, X_items, R, sample_size=100, top_n=10, random_seed=42):
    np.random.seed(random_seed)
    user_count = X_user_profiles.shape[0]
    sampled_users = np.random.choice(user_count, size=min(sample_size, user_count), replace=False)
    
    recs = []
    for user_idx in sampled_users:
        user_vec = X_user_profiles[user_idx]
        scores = cosine_similarity(user_vec, X_items).flatten()
        
        if R is not None:
            seen_items = R[user_idx].nonzero()[1]
            scores[seen_items] = -np.inf
        
        top_items = np.argpartition(-scores, top_n)[:top_n]
        top_items_sorted = top_items[np.argsort(-scores[top_items])]
        recs.append(top_items_sorted.tolist())

    # Flatten and count item frequencies
    all_recommended_items = [item for sublist in recs for item in sublist]
    item_counts = Counter(all_recommended_items)

    # Convert to DataFrame
    item_freq_df = pd.DataFrame.from_dict(item_counts, orient='index', columns=['count'])
    item_freq_df.index.name = 'item_id' # movie idx (not movieId)
    item_freq_df.sort_values(by='count', ascending=False, inplace=True)
    
    # Basic stats
    num_unique_items = len(item_freq_df)
    most_common_items = item_freq_df.head(10)
    items_appearing_in_5_or_more_lists = (item_freq_df['count'] >= 5).sum()
    total_recommendations = sample_size * top_n
    unique_ratio = num_unique_items / total_recommendations

    stats = {
        'sampled_users': sample_size,
        'top_n': top_n,
        'total_recommendations': total_recommendations,
        'unique_items_recommended': num_unique_items,
        'percent_unique': unique_ratio * 100,
        'items_appearing_in_5+ lists': items_appearing_in_5_or_more_lists,
        'top_10_most_common': most_common_items
    }

    return item_freq_df, stats

def analyze_recommendation_quality(
    X_user_profiles,
    X_items,
    R,
    item_metadata=None,  # must include 'vote_count' or 'popularity' with row index aligned to X_items
    sample_size=100,
    top_n=10,
    random_seed=42
):
    np.random.seed(random_seed)
    user_count = X_user_profiles.shape[0]
    sampled_users = np.random.choice(user_count, size=min(sample_size, user_count), replace=False)

    recs = []
    diversity_scores = []
    novelty_scores = []

    for user_idx in sampled_users:
        user_vec = X_user_profiles[user_idx]
        scores = cosine_similarity(user_vec, X_items).flatten()

        if R is not None:
            seen_items = R[user_idx].nonzero()[1]
            scores[seen_items] = -np.inf

        top_items = np.argpartition(-scores, top_n)[:top_n]
        top_items_sorted = top_items[np.argsort(-scores[top_items])]
        recs.append(top_items_sorted.tolist())

        # Diversity: pairwise cosine distance among recommended items
        X_top_items = X_items[top_items_sorted]
        pairwise_dist = cosine_distances(X_top_items)
        avg_diversity = np.mean(pairwise_dist[np.triu_indices_from(pairwise_dist, k=1)])
        diversity_scores.append(avg_diversity)

        # Novelty: average 1 / log(1 + vote_count), replacing vote_count = 0 with 1
        if item_metadata is not None and 'vote_count' in item_metadata.columns:
            novelty = []
            for item_idx in top_items_sorted:
                if item_idx in item_metadata.index:
                    raw_count = item_metadata.loc[item_idx, 'vote_count']
                    safe_count = max(raw_count, 1)  # replace 0 or negative with 1
                    novelty.append(1 / log(1 + safe_count))
            novelty_scores.append(np.mean(novelty) if novelty else 0.0)


    # Flatten and count item frequencies
    all_recommended_items = [item for sublist in recs for item in sublist]
    item_counts = Counter(all_recommended_items)

    item_freq_df = pd.DataFrame.from_dict(item_counts, orient='index', columns=['count'])
    item_freq_df.index.name = 'item_id'
    item_freq_df.sort_values(by='count', ascending=False, inplace=True)

    total_recommendations = sample_size * top_n
    num_unique_items = len(item_freq_df)
    unique_ratio = num_unique_items / total_recommendations
    items_appearing_in_5_or_more_lists = (item_freq_df['count'] >= 5).sum()

    # Personalization: average dissimilarity between user recommendation lists
    rec_matrix = np.zeros((sample_size, X_items.shape[0]), dtype=np.uint8)
    for i, user_recs in enumerate(recs):
        rec_matrix[i, user_recs] = 1
    personalization_matrix = cosine_similarity(rec_matrix)
    upper_triangle = personalization_matrix[np.triu_indices_from(personalization_matrix, k=1)]
    personalization_score = 1 - np.mean(upper_triangle)

    stats = {
        'sampled_users': sample_size,
        'top_n': top_n,
        'total_recommendations': total_recommendations,

        # Coverage
        'coverage: unique_items': num_unique_items,
        'coverage: percent_unique': unique_ratio * 100,
        'coverage: items_in_5+_lists': items_appearing_in_5_or_more_lists,

        # Diversity
        'diversity: avg_pairwise_distance': np.mean(diversity_scores),

        # Novelty
        'novelty: avg_inverse_log_vote_count': np.mean(novelty_scores) if novelty_scores else None,

        # Personalization
        'personalization: avg_dissimilarity_between_users': personalization_score,

        # For inspection
        'top_10_most_common': item_freq_df.head(10)
    }

    return item_freq_df, stats

