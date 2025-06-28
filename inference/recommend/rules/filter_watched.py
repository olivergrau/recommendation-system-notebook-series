from typing import List, Tuple

from inference.recommend.rules.interface import Rule, RuleFactory
from inference.shared_services.user_history.service import UserHistoryService


class FilterWatchedRule(Rule):
    def __init__(self, history_service: UserHistoryService):
        self.history_service = history_service

    def run(self, ranked: List[Tuple[str, float]], user_id: int) -> List[Tuple[str, float]]:
        watched_items = set(self.history_service.get_user_item_history(user_id))
        return [(iid, score) for iid, score in ranked if iid not in watched_items]


class FilterWatchedFactory(RuleFactory):
    def __init__(self, history_service: UserHistoryService):
        self.history_service = history_service

    def create(self) -> Rule:
        return FilterWatchedRule(self.history_service)
