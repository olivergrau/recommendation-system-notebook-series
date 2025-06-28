from abc import ABC, abstractmethod
from typing import Dict


class MetadataService(ABC):
    @abstractmethod
    def get(self, item_id: str) -> Dict:
        """
        Returns metadata dict for a given item ID.
        """
        pass

