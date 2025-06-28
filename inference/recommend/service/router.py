from fastapi import APIRouter, Depends, HTTPException
from inference.recommend.recommender import RecommendationService
import traceback
from inference.recommend.service.schema import (
    RecommendRequest,
    RecommendBasicResponse,
    RecommendEnrichedResponse,
    BasicRecommendation,
    EnrichedRecommendation
)
from inference.recommend.service.dependencies import get_recommendation_service, get_metadata_service

router = APIRouter()


@router.post("/basic", response_model=RecommendBasicResponse)
def recommend_basic(
    request: RecommendRequest,
    recommender: RecommendationService = Depends(get_recommendation_service)
):
    try:
        recommendations = recommender.recommend(user_id=request.user_id, k=request.k)
        response = [
            BasicRecommendation(item_id=iid, score=score)
            for iid, score in recommendations
        ]
        return RecommendBasicResponse(user_id=request.user_id, recommendations=response)
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/enriched", response_model=RecommendEnrichedResponse)
def recommend_enriched(
    request: RecommendRequest,
    recommender: RecommendationService = Depends(get_recommendation_service),
    metadata_service = Depends(get_metadata_service)
):
    try:
        recommendations = recommender.recommend(user_id=request.user_id, k=request.k)
        enriched = []
        for iid, score in recommendations:
            meta = metadata_service.get(iid)
            enriched.append(EnrichedRecommendation(
                item_id=iid,
                score=score,
                title=meta.get("title_x"),
                genres=meta.get("genres", "").split("|") if meta.get("genres") else [],
                release_year=meta.get("release_date")
            ))
        return RecommendEnrichedResponse(user_id=request.user_id, recommendations=enriched)
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
