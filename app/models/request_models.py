from pydantic import BaseModel, Field, validator
from typing import List, Optional, Dict, Any
from app.core.config import settings

class RecommendationRequest(BaseModel):
    """Request model for user recommendations"""
    user_id: str = Field(..., description="Unique user identifier")
    n_items: int = Field(
        default=settings.DEFAULT_RECOMMENDATIONS,
        ge=1,
        le=settings.MAX_RECOMMENDATIONS,
        description="Number of recommendations to return"
    )
    include_explanation: bool = Field(
        default=False,
        description="Whether to include recommendation explanations"
    )

class RatingPredictionRequest(BaseModel):
    """Request model for rating prediction"""
    user_id: str = Field(..., description="Unique user identifier")
    item_id: str = Field(..., description="Unique item identifier")
    user_history: Optional[Dict[str, List[Any]]] = Field(
        default=None,
        description="User's interaction history for content-based prediction"
    )

class BatchPredictionRequest(BaseModel):
    """Request model for batch rating predictions"""
    predictions: List[RatingPredictionRequest] = Field(
        ...,
        min_items=1,
        max_items=settings.MAX_BATCH_SIZE,
        description="List of prediction requests"
    )

class SimilarItemsRequest(BaseModel):
    """Request model for similar items"""
    item_id: str = Field(..., description="Target item identifier")
    n_items: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of similar items to return"
    )

class UserFeedbackRequest(BaseModel):
    """Request model for user feedback on recommendations"""
    user_id: str = Field(..., description="User identifier")
    item_id: str = Field(..., description="Item identifier")
    feedback_type: str = Field(
        ...,
        pattern="^(like|dislike|click|purchase|view)$",
        description="Type of feedback"
    )
    rating: Optional[float] = Field(
        None,
        ge=1.0,
        le=5.0,
        description="Optional rating value"
    )
    timestamp: Optional[str] = Field(
        None,
        description="ISO timestamp of feedback"
    )

class ModelUpdateRequest(BaseModel):
    """Request model for model updates"""
    retrain: bool = Field(
        default=False,
        description="Whether to trigger model retraining"
    )
    model_path: Optional[str] = Field(
        None,
        description="Optional new model path to load"
    )