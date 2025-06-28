from fastapi import APIRouter, Depends, HTTPException

from inference.reranking.service.schema import (
    RerankRequest,
    RerankResponse,
)
from inference.reranking.service.dependencies import get_reranker_service

router = APIRouter()


@router.post("/with_scores", response_model=RerankResponse)
def rerank_with_scores(
    request: RerankRequest,
    reranker=Depends(get_reranker_service)  # abstracted dependency
):
    try:
        scored_items = reranker.rerank(
            user_id=request.user_id,
            candidate_item_ids=request.candidate_item_ids
        )
        return RerankResponse(user_id=request.user_id, reranked_items=scored_items)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
