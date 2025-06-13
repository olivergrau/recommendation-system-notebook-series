# user_profile_creator.py

import numpy as np
from typing import Dict, List, Tuple, Union
from scipy.sparse import csr_matrix


class UserProfileCreator:
    def __init__(self, *,
                 X_items: csr_matrix,
                 movie_id_mapping: Dict[int, int]):
        """
        Lightweight on-the-fly user profile generator.

        Args:
            X_items: Sparse item feature matrix [num_items x num_features]
            movie_id_mapping: Dict mapping movieId → row index in X_items
        """
        self.X_items = X_items
        self.movie_id_mapping = movie_id_mapping

    def create_profile(self, movie_ids: List[int], ratings: List[float]) -> csr_matrix:
        """
        Create a single user profile from movie interactions.

        Args:
            movie_ids: List of movie IDs the user has rated
            ratings: List of corresponding ratings

        Returns:
            Sparse user profile vector (shape [1 x num_features])
        """
        if len(movie_ids) != len(ratings):
            raise ValueError("Length of movie_ids and ratings must match")

        rows = [self.movie_id_mapping[mid] for mid in movie_ids if mid in self.movie_id_mapping]
        if not rows:
            raise ValueError("No valid movie IDs found in movie_id_mapping")

        weights = np.array(ratings).reshape(-1, 1)
        item_vectors = self.X_items[rows]

        # Weighted sum
        weighted = item_vectors.multiply(weights)
        profile = weighted.sum(axis=0)
        profile = csr_matrix(profile)

        # Normalize and sparsify
        total_weight = weights.sum()
        if total_weight > 0:
            profile.data /= total_weight
        profile = profile.multiply(profile > 1e-6)

        return profile

    def create_profiles(self, user_interactions: Dict[Union[str, int], List[Tuple[int, float]]]
                        ) -> Dict[Union[str, int], csr_matrix]:
        """
        Create multiple user profiles from a dictionary of user interactions.

        Args:
            user_interactions: Dict mapping user_id → List of (movie_id, rating)

        Returns:
            Dict mapping user_id → profile vector
        """
        result = {}
        for user_id, interactions in user_interactions.items():
            if not interactions:
                continue
            movie_ids, ratings = zip(*interactions)
            profile = self.create_profile(list(movie_ids), list(ratings))
            result[user_id] = profile
        
        return result
