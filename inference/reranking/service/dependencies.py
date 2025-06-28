import torch
from inference.reranking.model_loader import load_sasrec_model
from inference.reranking.reranker import SASRecReranker
from inference.shared_services.user_history.service import UserHistoryService
from inference.shared_services.user_history.csv_ratings_service import RatingsCSVHistoryService
from fastapi import Depends

_model = None
_item2idx = None
_history_service = None
_reranker = None


def get_user_history_service() -> UserHistoryService:
    global _history_service
    if _history_service is None:
        _history_service = RatingsCSVHistoryService("inference/artifacts/ratings.csv")
    return _history_service


def get_reranker_service(
    history_service: UserHistoryService = Depends(get_user_history_service)
) -> SASRecReranker:
    global _model, _item2idx, _reranker
    if _reranker is None:
        artifact_dir = "inference/artifacts/sasrec"
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _model, _item2idx = load_sasrec_model(artifact_dir, device)

        _reranker = SASRecReranker(
            model=_model,
            item2idx=_item2idx,
            history_service=history_service,
            max_seq_len=80,
            device=device
        )
    return _reranker