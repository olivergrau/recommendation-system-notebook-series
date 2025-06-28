from datetime import datetime
from typing import List, Tuple

from inference.recommend.rules.interface import Rule, RuleFactory
from inference.shared_services.metadata.service import MetadataService


class BoostRecentRule(Rule):
    def __init__(self, metadata_service: MetadataService, year_threshold: int = 2015, bonus: float = 0.2):
        self.metadata_service = metadata_service
        self.year_threshold = year_threshold
        self.bonus = bonus

    def run(self, ranked: List[Tuple[str, float]], user_id: int) -> List[Tuple[str, float]]:
        result = []
        for iid, score in ranked:
            release_str = self.metadata_service.get(iid).get("release_date")
            if release_str:
                try:
                    release_date = datetime.strptime(release_str, "%Y-%m-%d").date()
                    if release_date.year >= self.year_threshold:
                        score += self.bonus
                except ValueError:
                    pass
            result.append((iid, score))
        return result


class BoostRecentFactory(RuleFactory):
    def __init__(self, metadata_service: MetadataService, year_threshold: int = 2015, bonus: float = 0.2):
        self.metadata_service = metadata_service
        self.year_threshold = year_threshold
        self.bonus = bonus

    def create(self) -> Rule:
        return BoostRecentRule(self.metadata_service, self.year_threshold, self.bonus)
