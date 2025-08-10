from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime

class RecommendationItem(BaseModel):
    """Individual recommendation item"""
    item_id: str = Field(..., description="Item identifier")
    predicted_rating: float = Field(..., description="Predicted rating for the user")
    confidence: float = Field(..., description="Confidence score for the prediction")
    explanation: Optional[str] = Field(None, description="Human-readable explanation")
    rank: int = Field(..., description="Rank in the recommendation list")

class RecommendationResponse(BaseModel):
    """Response model for recommendations"""
    success: bool = Field(..., description="Whether the request was successful")
    user_id: str = Field(..., description="User identifier")
    recommendations: List[RecommendationItem] = Field(..., description="List of recommendations")
    total_recommendations: int = Field(..., description="Total number of recommendations returned")
    is_cold_start: bool = Field(..., description="Whether this is a cold start user")
    algorithm_used: str = Field(..., description="Primary algorithm used for recommendations")
    processing_time: float = Field(..., description="Processing time in seconds")
    timestamp: datetime = Field(default_factory=datetime.utcnow)

class RatingPredictionResponse(BaseModel):
    """Response model for rating prediction"""
    success: bool = Field(..., description="Whether the prediction was successful")
    user_id: str = Field(..., description="User identifier")
    item_id: str = Field(..., description="Item identifier")
    predicted_rating: float = Field(..., description="Predicted rating")
    confidence: float = Field(..., description="Confidence in the prediction")
    method_used: str = Field(..., description="Prediction method used")
    explanation: Optional[str] = Field(None, description="Prediction explanation")
    processing_time: float = Field(..., description="Processing time in seconds")
    timestamp: datetime = Field(default_factory=datetime.utcnow)

class BatchPredictionResponse(BaseModel):
    """Response model for batch predictions"""
    success: bool = Field(..., description="Whether all predictions were successful")
    predictions: List[RatingPredictionResponse] = Field(..., description="Individual predictions")
    total_predictions: int = Field(..., description="Total number of predictions")
    successful_predictions: int = Field(..., description="Number of successful predictions")
    failed_predictions: int = Field(..., description="Number of failed predictions")
    processing_time: float = Field(..., description="Total processing time in seconds")
    timestamp: datetime = Field(default_factory=datetime.utcnow)

class SimilarItem(BaseModel):
    """Individual similar item"""
    item_id: str = Field(..., description="Item identifier")
    similarity_score: float = Field(..., description="Similarity score")
    rank: int = Field(..., description="Rank in similarity list")

class SimilarItemsResponse(BaseModel):
    """Response model for similar items"""
    success: bool = Field(..., description="Whether the request was successful")
    target_item_id: str = Field(..., description="Target item identifier")
    similar_items: List[SimilarItem] = Field(..., description="List of similar items")
    total_items: int = Field(..., description="Total number of similar items returned")
    algorithm: str = Field(..., description="Similarity algorithm used")
    processing_time: float = Field(..., description="Processing time in seconds")
    timestamp: datetime = Field(default_factory=datetime.utcnow)

class ModelStats(BaseModel):
    """Model statistics and metadata"""
    total_users: int = Field(..., description="Total users in training data")
    total_items: int = Field(..., description="Total items in training data")
    global_mean_rating: float = Field(..., description="Global mean rating")
    model_alpha: float = Field(..., description="Hybrid model alpha parameter")
    latent_factors: int = Field(..., description="Number of latent factors")
    model_version: str = Field(default="1.0.0", description="Model version")
    last_trained: Optional[datetime] = Field(None, description="Last training timestamp")
    performance_metrics: Optional[Dict[str, float]] = Field(None, description="Model performance metrics")

class HealthResponse(BaseModel):
    """Health check response"""
    status: str = Field(..., description="Service status")
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    uptime: float = Field(..., description="Service uptime in seconds")
    model_loaded: bool = Field(..., description="Whether model is loaded")
    cache_connected: bool = Field(..., description="Whether cache is connected")
    version: str = Field(default="1.0.0", description="API version")

class AnalyticsDashboard(BaseModel):
    """Analytics dashboard data"""
    total_requests: int = Field(..., description="Total API requests")
    total_recommendations: int = Field(..., description="Total recommendations served")
    total_predictions: int = Field(..., description="Total predictions made")
    average_response_time: float = Field(..., description="Average response time")
    top_users: List[Dict[str, Any]] = Field(..., description="Top active users")
    top_items: List[Dict[str, Any]] = Field(..., description="Top recommended items")
    error_rate: float = Field(..., description="API error rate")
    cache_hit_rate: float = Field(..., description="Cache hit rate")
    timestamp: datetime = Field(default_factory=datetime.utcnow)

class ErrorResponse(BaseModel):
    """Error response model"""
    error: bool = Field(default=True, description="Indicates this is an error response")
    error_code: str = Field(..., description="Error code identifier")
    message: str = Field(..., description="Human-readable error message")
    type: str = Field(..., description="Error type category")
    details: Optional[Dict[str, Any]] = Field(None, description="Additional error details")
    timestamp: datetime = Field(default_factory=datetime.utcnow)