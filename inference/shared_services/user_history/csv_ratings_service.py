from inference.shared_services.user_history.service import UserHistoryService
import pandas as pd
from typing import List

class RatingsCSVHistoryService(UserHistoryService):
    def __init__(self, ratings_path: str):
        """
        ratings_path: Path to the ratings.csv file with columns: userId, movieId, rating, timestamp
        """
        self.df = pd.read_csv(ratings_path)
        self.df = self.df.sort_values(["userId", "timestamp"])

    def get_user_item_history(self, user_id: int, max_len: int = 80) -> List[str]:
        """
        Returns the most recent `max_len` movieIds for the given user, in chronological order.
        """
        user_df = self.df[self.df["userId"] == user_id]
        item_ids = user_df["movieId"].astype(str).tolist()
        
        return item_ids[-max_len:]