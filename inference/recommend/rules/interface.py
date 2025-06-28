from abc import ABC, abstractmethod
from typing import List, Tuple


class Rule(ABC):
    @abstractmethod
    def run(self, ranked: List[Tuple[str, float]], user_id: int) -> List[Tuple[str, float]]:
        """
        Applies the rule logic to the ranked list, using the user_id context.
        """
        pass


class RuleFactory(ABC):
    @abstractmethod
    def create(self) -> Rule:
        """
        Returns a Rule instance (with injected services, config, etc.).
        """
        pass
