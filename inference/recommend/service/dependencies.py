from inference.recommend.clients.reranker_client import RerankerClient
from inference.recommend.clients.retriever_client import RetrieverClient
from inference.recommend.recommender import RecommendationService
from inference.recommend.rules.boost_recent import BoostRecentFactory
from inference.recommend.rules.filter_watched import FilterWatchedFactory
from inference.shared_services.metadata.csv_metadata_service import CsvMetadataService
from inference.recommend.postprocessor import PostProcessor
from inference.shared_services.user_history.csv_ratings_service import RatingsCSVHistoryService
from inference.shared_services.user_history.service import UserHistoryService

_metadata_service = None
_user_history_service = None
_postprocessor = None
_recommendation_service = None

def get_metadata_service() -> CsvMetadataService:
    global _metadata_service
    if _metadata_service is None:
        _metadata_service = CsvMetadataService(csv_path="inference/artifacts/content/movies_enriched_tags.csv")
    
    return _metadata_service

def get_user_history_service() -> UserHistoryService:
    global _user_history_service
    if _user_history_service is None:
        _user_history_service = RatingsCSVHistoryService(ratings_path="inference/artifacts/ratings.csv")
    
    return _user_history_service

def get_postprocessor() -> PostProcessor:
    global _postprocessor
    if _postprocessor is None:
        metadata_service = get_metadata_service()
        history_service = get_user_history_service()

        postprocessor = PostProcessor()
        postprocessor.add_rule_factory(BoostRecentFactory(metadata_service))
        postprocessor.add_rule_factory(FilterWatchedFactory(history_service))
        _postprocessor = postprocessor
    
    return _postprocessor

def get_recommendation_service() -> RecommendationService:
    global _recommendation_service
    if _recommendation_service is None:
        postprocessor = get_postprocessor()
        retriever_client = RetrieverClient(base_url="http://retrieval:8000")
        reranker_client = RerankerClient(base_url="http://reranking:8000")

        _recommendation_service = RecommendationService(
            retriever_client=retriever_client,
            reranker_client=reranker_client,
            postprocessor=postprocessor
        )
    return _recommendation_service
