from inference.shared_services.user_history.csv_ratings_service import RatingsCSVHistoryService
from inference.shared_services.user_history.service import UserHistoryService


def resolve_user_history_service(config: dict) -> UserHistoryService:
    """
    Factory method to resolve the user history service based on config.
    """
    source_type = config.get("type", "csv")
    
    if source_type == "csv":
        return RatingsCSVHistoryService(config["path"])
    
    raise ValueError(f"Unknown history service type: {source_type}")
