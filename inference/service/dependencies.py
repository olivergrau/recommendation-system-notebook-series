from inference.retrieval.faiss_retriever import RetrieverService
from inference.retrieval.model_loader import load_twotower_components

import torch
from inference.reranking.model_loader import load_sasrec_model
from inference.reranking.reranker import SASRecReranker
from inference.reranking.user_history.service import UserHistoryService
from inference.reranking.user_history.csv_ratings_service import RatingsCSVHistoryService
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

# Load everything once on first use
retriever_instance = None # singleton instance

def get_retriever_service() -> RetrieverService:
    global retriever_instance

    if retriever_instance is None:
        artifact_dir = "inference/artifacts/two_tower"
        index_path = "inference/index/index_store/item_index.faiss"
        id_map_path = "inference/index/index_store/faiss_idx2item.json"

        components = load_twotower_components(artifact_dir, device="cpu")
        retriever_instance = RetrieverService(
            model=components["model"],
            faiss_index_path=index_path,
            id_map_path=id_map_path,
            user2id=components["user2id"],
            device="cpu"
        )

    return retriever_instance