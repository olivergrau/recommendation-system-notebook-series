import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import issparse

def recommend_top_n(user_profiles, X_items, R=None, user_indices=None, top_n=10, return_scores=False):
    """
    Recommend top-N items for one or more users using content-based cosine similarity.

    Parameters:
    - user_profiles: np.ndarray or sparse [batch_size x num_features]
    - X_items: np.ndarray or sparse [num_items x num_features]
    - R: csr_matrix, optional, to mask already-seen items [num_users x num_items]
    - user_indices: list of user indices (length == batch size)
    - top_n: int, number of recommendations per user
    - return_scores: if True, also return similarity scores

    Returns:
    - List of arrays: top_n item indices per user
    - Optionally: top_n similarity scores per user
    """
    # Convert single user to batch
    single_user = False
    if user_profiles.ndim == 1:
        user_profiles = user_profiles.reshape(1, -1)
        single_user = True

    # Compute cosine similarity (automatically handles dense or sparse)
    sim_matrix = cosine_similarity(user_profiles, X_items)  # [batch_size x num_items]

    # Mask already-seen items
    if R is not None and user_indices is not None:
        for row, user_idx in enumerate(user_indices):
            seen_items = R[user_idx].nonzero()[1]
            sim_matrix[row, seen_items] = -np.inf

    # Get top-N indices (and optionally scores)
    top_indices = np.argpartition(-sim_matrix, kth=top_n, axis=1)[:, :top_n]
    
    # Re-sort those top-N per user
    top_sorted = np.take_along_axis(top_indices, np.argsort(-np.take_along_axis(sim_matrix, top_indices, axis=1)), axis=1)

    if return_scores:
        top_scores = np.take_along_axis(sim_matrix, top_sorted, axis=1)
        return top_sorted if single_user else top_sorted.tolist(), top_scores if single_user else top_scores.tolist()
    else:
        return top_sorted if single_user else top_sorted.tolist()