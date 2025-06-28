from inference.retrieval.faiss_retriever import RetrieverService
from inference.retrieval.model_loader import load_twotower_components
import torch
from fastapi import Depends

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