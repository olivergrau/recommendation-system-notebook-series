from fastapi import APIRouter, Depends, HTTPException

from inference.service.schema import (
    RetrieveRequest,
    RetrieveResponse,
    RetrieveScoredResponse,
    RetrieveBatchRequest,
    RetrieveBatchResponse
)
from inference.retrieval.faiss_retriever import RetrieverService
from inference.service.dependencies import get_retriever_service

router = APIRouter()

@router.get("/single", response_model=RetrieveResponse)
def retrieve(request: RetrieveRequest = Depends(), retriever: RetrieverService = Depends(get_retriever_service)):
    try:
        items = retriever.retrieve(request.user_id, request.k)
        return RetrieveResponse(user_id=request.user_id, recommended_items=items)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/with_scores", response_model=RetrieveScoredResponse)
def retrieve_with_scores(request: RetrieveRequest = Depends(), retriever: RetrieverService = Depends(get_retriever_service)):
    try:
        items = retriever.retrieve_with_scores(request.user_id, request.k)
        return RetrieveScoredResponse(user_id=request.user_id, recommended_items=items)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/batch", response_model=RetrieveBatchResponse)
def retrieve_batch(request: RetrieveBatchRequest, retriever: RetrieverService = Depends(get_retriever_service)):
    results = {}
    for uid in request.user_ids:
        try:
            items = retriever.retrieve(uid, request.k)
            results[uid] = items
        except Exception as e:
            results[uid] = [f"Error: {str(e)}"]
    return RetrieveBatchResponse(results=results)
