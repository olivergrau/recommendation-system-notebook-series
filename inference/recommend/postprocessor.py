from typing import List, Tuple
from inference.recommend.rules.interface import RuleFactory

class PostProcessor:
    def __init__(self):
        self.factories: List[RuleFactory] = []

    def add_rule_factory(self, factory: RuleFactory):
        self.factories.append(factory)

    def apply(self, ranked: List[Tuple[str, float]], user_id: int) -> List[Tuple[str, float]]:
        for factory in self.factories:
            rule = factory.create()
            ranked = rule.run(ranked, user_id)
        
        return ranked