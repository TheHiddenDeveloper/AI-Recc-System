from fastapi import FastAPI, Request, HTTPException, status
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
import structlog
from typing import Any, Dict

logger = structlog.get_logger()

class RecommendationError(Exception):
    """Base exception for recommendation system errors"""
    def __init__(self, message: str, error_code: str = "RECOMMENDATION_ERROR"):
        self.message = message
        self.error_code = error_code
        super().__init__(self.message)

class ModelNotLoadedError(RecommendationError):
    """Raised when model is not loaded"""
    def __init__(self):
        super().__init__("Model not loaded", "MODEL_NOT_LOADED")

class UserNotFoundError(RecommendationError):
    """Raised when user is not found in training data"""
    def __init__(self, user_id: str):
        super().__init__(f"User {user_id} not found", "USER_NOT_FOUND")

class ItemNotFoundError(RecommendationError):
    """Raised when item is not found in training data"""
    def __init__(self, item_id: str):
        super().__init__(f"Item {item_id} not found", "ITEM_NOT_FOUND")

class PredictionError(RecommendationError):
    """Raised when prediction fails"""
    def __init__(self, message: str):
        super().__init__(f"Prediction failed: {message}", "PREDICTION_ERROR")

class CacheError(RecommendationError):
    """Raised when cache operations fail"""
    def __init__(self, message: str):
        super().__init__(f"Cache error: {message}", "CACHE_ERROR")

def setup_exception_handlers(app: FastAPI) -> None:
    """Setup global exception handlers"""
    
    @app.exception_handler(RecommendationError)
    async def recommendation_exception_handler(request: Request, exc: RecommendationError):
        logger.error(
            "Recommendation error occurred",
            error_code=exc.error_code,
            message=exc.message,
            path=request.url.path
        )
        
        status_code = status.HTTP_400_BAD_REQUEST
        if isinstance(exc, ModelNotLoadedError):
            status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        elif isinstance(exc, (UserNotFoundError, ItemNotFoundError)):
            status_code = status.HTTP_404_NOT_FOUND
        elif isinstance(exc, PredictionError):
            status_code = status.HTTP_422_UNPROCESSABLE_ENTITY
        
        return JSONResponse(
            status_code=status_code,
            content={
                "error": True,
                "error_code": exc.error_code,
                "message": exc.message,
                "type": "recommendation_error"
            }
        )
    
    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        logger.error(
            "Validation error occurred",
            errors=exc.errors(),
            path=request.url.path
        )
        
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "error": True,
                "error_code": "VALIDATION_ERROR",
                "message": "Request validation failed",
                "details": exc.errors(),
                "type": "validation_error"
            }
        )
    
    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException):
        logger.error(
            "HTTP error occurred",
            status_code=exc.status_code,
            detail=exc.detail,
            path=request.url.path
        )
        
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": True,
                "error_code": "HTTP_ERROR",
                "message": exc.detail,
                "type": "http_error"
            }
        )
    
    @app.exception_handler(Exception)
    async def general_exception_handler(request: Request, exc: Exception):
        logger.error(
            "Unexpected error occurred",
            error=str(exc),
            type=type(exc).__name__,
            path=request.url.path
        )
        
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "error": True,
                "error_code": "INTERNAL_ERROR",
                "message": "An unexpected error occurred",
                "type": "internal_error"
            }
        )