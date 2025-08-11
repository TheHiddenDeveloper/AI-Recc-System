from fastapi import APIRouter, Depends, HTTPException, Request, status
from typing import List
import time
import structlog
from app.core.config import settings
from app.models.request_models import (
    RecommendationRequest, 
    RatingPredictionRequest,
    BatchPredictionRequest,
    UserFeedbackRequest
)
from app.models.response_models import (
    RecommendationResponse,
    RecommendationItem,
    RatingPredictionResponse,
    BatchPredictionResponse,
    SimilarItemsResponse,
    SimilarItem
)
from app.services.model_service import ModelService
from app.core.exceptions import ModelNotLoadedError, PredictionError
from app.api.routes.analytics import analytics_store

logger = structlog.get_logger()
router = APIRouter()

def get_model_service(request: Request) -> ModelService:
    """Dependency to get model service from app state"""
    model_service = getattr(request.app.state, 'model_service', None)
    if not model_service:
        raise ModelNotLoadedError()
    return model_service

@router.post("/recommendations/{user_id}", response_model=RecommendationResponse)
async def get_user_recommendations(
    user_id: str,
    request_data: RecommendationRequest,
    model_service: ModelService = Depends(get_model_service)
):
    """
    Get personalized recommendations for a user
    
    This endpoint provides personalized item recommendations using a hybrid approach
    that combines collaborative filtering and content-based methods.
    
    - **user_id**: Unique identifier for the user
    - **n_items**: Number of recommendations to return (1-100)
    - **include_explanation**: Whether to include recommendation explanations
    """
    start_time = time.time()
    
    try:
        logger.info("Getting recommendations", user_id=user_id, n_items=request_data.n_items)
        
        # Get recommendations from model
        item_ids, is_cold_start, algorithm_used = await model_service.get_recommendations(
            user_id=user_id,
            n_items=request_data.n_items,
            include_explanation=request_data.include_explanation
        )
        
        # Prepare recommendation items with ratings and explanations
        recommendations = []
        for rank, item_id in enumerate(item_ids, 1):
            try:
                # Get predicted rating for this item
                predicted_rating, confidence, method = await model_service.predict_rating(
                    user_id=user_id,
                    item_id=item_id
                )
                
                explanation = None
                if request_data.include_explanation:
                    explanation = await model_service.explain_recommendation(user_id, item_id)
                
                recommendations.append(RecommendationItem(
                    item_id=item_id,
                    predicted_rating=predicted_rating,
                    confidence=confidence,
                    explanation=explanation,
                    rank=rank
                ))
                
            except Exception as e:
                logger.warning("Failed to get rating for item", 
                             user_id=user_id, 
                             item_id=item_id, 
                             error=str(e))
                # Include item with default values if rating prediction fails
                recommendations.append(RecommendationItem(
                    item_id=item_id,
                    predicted_rating=3.0,
                    confidence=0.5,
                    explanation="Rating prediction unavailable",
                    rank=rank
                ))
        
        processing_time = time.time() - start_time
        
        response = RecommendationResponse(
            success=True,
            user_id=user_id,
            recommendations=recommendations,
            total_recommendations=len(recommendations),
            is_cold_start=is_cold_start,
            algorithm_used=algorithm_used,
            processing_time=processing_time
        )
        
        # Track analytics
        analytics_store.track_request("recommendations", user_id=user_id, 
                                    response_time=processing_time, success=True)
        
        logger.info("Recommendations generated successfully",
                   user_id=user_id,
                   count=len(recommendations),
                   processing_time=processing_time)
        
        return response
        
    except Exception as e:
        processing_time = time.time() - start_time
        analytics_store.track_request("recommendations", user_id=user_id, 
                                    response_time=processing_time, success=False)
        
        logger.error("Recommendation generation failed",
                    user_id=user_id,
                    error=str(e),
                    processing_time=processing_time)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate recommendations: {str(e)}"
        )

@router.post("/predict", response_model=RatingPredictionResponse)
async def predict_rating(
    request_data: RatingPredictionRequest,
    model_service: ModelService = Depends(get_model_service)
):
    """
    Predict rating for a user-item pair
    
    This endpoint predicts how a user would rate a specific item using the hybrid
    recommendation model.
    
    - **user_id**: User identifier
    - **item_id**: Item identifier  
    - **user_history**: Optional user interaction history for better predictions
    """
    start_time = time.time()
    
    try:
        logger.info("Predicting rating", 
                   user_id=request_data.user_id, 
                   item_id=request_data.item_id)
        
        predicted_rating, confidence, method = await model_service.predict_rating(
            user_id=request_data.user_id,
            item_id=request_data.item_id,
            user_history=request_data.user_history
        )
        
        explanation = await model_service.explain_recommendation(
            request_data.user_id, 
            request_data.item_id
        )
        
        processing_time = time.time() - start_time
        
        response = RatingPredictionResponse(
            success=True,
            user_id=request_data.user_id,
            item_id=request_data.item_id,
            predicted_rating=predicted_rating,
            confidence=confidence,
            method_used=method,
            explanation=explanation,
            processing_time=processing_time
        )
        
        # Track analytics
        analytics_store.track_request("predict", user_id=request_data.user_id, 
                                    item_id=request_data.item_id,
                                    response_time=processing_time, success=True)
        
        logger.info("Rating predicted successfully",
                   user_id=request_data.user_id,
                   item_id=request_data.item_id,
                   rating=predicted_rating,
                   processing_time=processing_time)
        
        return response
        
    except Exception as e:
        processing_time = time.time() - start_time
        analytics_store.track_request("predict", user_id=request_data.user_id, 
                                    item_id=request_data.item_id,
                                    response_time=processing_time, success=False)
        
        logger.error("Rating prediction failed",
                    user_id=request_data.user_id,
                    item_id=request_data.item_id,
                    error=str(e),
                    processing_time=processing_time)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to predict rating: {str(e)}"
        )

@router.post("/batch/predict", response_model=BatchPredictionResponse)
async def batch_predict_ratings(
    request_data: BatchPredictionRequest,
    model_service: ModelService = Depends(get_model_service)
):
    """
    Predict ratings for multiple user-item pairs in batch
    
    This endpoint allows efficient batch processing of multiple rating predictions.
    Maximum batch size is limited by configuration.
    """
    start_time = time.time()
    
    try:
        logger.info("Batch rating prediction", batch_size=len(request_data.predictions))
        
        predictions = []
        successful = 0
        failed = 0
        
        for pred_request in request_data.predictions:
            try:
                predicted_rating, confidence, method = await model_service.predict_rating(
                    user_id=pred_request.user_id,
                    item_id=pred_request.item_id,
                    user_history=pred_request.user_history
                )
                
                prediction_response = RatingPredictionResponse(
                    success=True,
                    user_id=pred_request.user_id,
                    item_id=pred_request.item_id,
                    predicted_rating=predicted_rating,
                    confidence=confidence,
                    method_used=method,
                    explanation=None,  # Skip explanations in batch for performance
                    processing_time=0.0  # Individual timing not tracked in batch
                )
                predictions.append(prediction_response)
                successful += 1
                
            except Exception as e:
                logger.warning("Individual prediction failed in batch",
                             user_id=pred_request.user_id,
                             item_id=pred_request.item_id,
                             error=str(e))
                
                prediction_response = RatingPredictionResponse(
                    success=False,
                    user_id=pred_request.user_id,
                    item_id=pred_request.item_id,
                    predicted_rating=0.0,
                    confidence=0.0,
                    method_used="failed",
                    explanation=f"Prediction failed: {str(e)}",
                    processing_time=0.0
                )
                predictions.append(prediction_response)
                failed += 1
        
        processing_time = time.time() - start_time
        
        response = BatchPredictionResponse(
            success=failed == 0,
            predictions=predictions,
            total_predictions=len(predictions),
            successful_predictions=successful,
            failed_predictions=failed,
            processing_time=processing_time
        )
        
        # Track analytics
        analytics_store.track_request("batch_predict", response_time=processing_time, 
                                    success=(failed == 0))
        
        logger.info("Batch prediction completed",
                   total=len(predictions),
                   successful=successful,
                   failed=failed,
                   processing_time=processing_time)
        
        return response
        
    except Exception as e:
        processing_time = time.time() - start_time
        analytics_store.track_request("batch_predict", response_time=processing_time, 
                                    success=False)
        
        logger.error("Batch prediction failed", error=str(e), processing_time=processing_time)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch prediction failed: {str(e)}"
        )

@router.get("/similar/{item_id}", response_model=SimilarItemsResponse)
async def get_similar_items(
    item_id: str,
    n_items: int = 5,
    model_service: ModelService = Depends(get_model_service)
):
    """
    Get similar items based on content similarity
    
    This endpoint returns items similar to the target item based on content features
    such as descriptions, categories, and other item attributes.
    
    - **item_id**: Target item identifier
    - **n_items**: Number of similar items to return (1-20)
    """
    start_time = time.time()
    
    try:
        logger.info("Getting similar items", item_id=item_id, n_items=n_items)
        
        similar_item_ids = await model_service.get_similar_items(item_id, n_items)
        
        # Convert to response format with similarity scores
        similar_items = []
        for rank, similar_item_id in enumerate(similar_item_ids, 1):
            similar_items.append(SimilarItem(
                item_id=similar_item_id,
                similarity_score=1.0 - (rank - 1) * 0.1,  # Decreasing similarity by rank
                rank=rank
            ))
        
        processing_time = time.time() - start_time
        
        response = SimilarItemsResponse(
            success=True,
            target_item_id=item_id,
            similar_items=similar_items,
            total_items=len(similar_items),
            algorithm="content_based",
            processing_time=processing_time
        )
        
        # Track analytics
        analytics_store.track_request("similar", item_id=item_id, 
                                    response_time=processing_time, success=True)
        
        logger.info("Similar items retrieved successfully",
                   item_id=item_id,
                   count=len(similar_items),
                   processing_time=processing_time)
        
        return response
        
    except Exception as e:
        processing_time = time.time() - start_time
        analytics_store.track_request("similar", item_id=item_id, 
                                    response_time=processing_time, success=False)
        
        logger.error("Similar items retrieval failed",
                    item_id=item_id,
                    error=str(e),
                    processing_time=processing_time)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to get similar items: {str(e)}"
        )

@router.post("/feedback")
async def submit_user_feedback(
    request_data: UserFeedbackRequest,
    model_service: ModelService = Depends(get_model_service)
):
    """
    Submit user feedback on recommendations
    
    This endpoint collects user feedback that can be used to improve the recommendation
    system through online learning or model retraining.
    
    - **user_id**: User identifier
    - **item_id**: Item identifier
    - **feedback_type**: Type of feedback (like, dislike, click, purchase, view)
    - **rating**: Optional explicit rating
    - **timestamp**: Optional timestamp of the interaction
    """
    try:
        logger.info("Received user feedback",
                   user_id=request_data.user_id,
                   item_id=request_data.item_id,
                   feedback_type=request_data.feedback_type)
        
        # In a production system, you would:
        # 1. Store the feedback in a database
        # 2. Update user profiles
        # 3. Trigger online learning updates
        # 4. Queue for model retraining if needed
        
        # Track analytics
        analytics_store.track_request("feedback", user_id=request_data.user_id, 
                                    item_id=request_data.item_id, success=True)
        
        logger.info("User feedback processed",
                   user_id=request_data.user_id,
                   item_id=request_data.item_id,
                   feedback_type=request_data.feedback_type,
                   rating=request_data.rating)
        
        return {
            "success": True,
            "message": "Feedback received and processed",
            "user_id": request_data.user_id,
            "item_id": request_data.item_id,
            "feedback_type": request_data.feedback_type
        }
        
    except Exception as e:
        analytics_store.track_request("feedback", user_id=request_data.user_id, 
                                    item_id=request_data.item_id, success=False)
        
        logger.error("Feedback processing failed", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to process feedback: {str(e)}"
        )