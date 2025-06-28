import pandas as pd
from abc import ABC, abstractmethod
from typing import List


class UserHistoryService(ABC):
    @abstractmethod
    def get_user_item_history(self, user_id: int, max_len: int = 80) -> List[str]:
        """
        Return the last `max_len` item IDs for a user in chronological order.
        """
        pass
