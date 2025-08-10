from fastapi import APIRouter, Request, Depends
import time
import structlog
from datetime import datetime

from app.models.response_models import HealthResponse, ModelStats
from app.services.model_service import ModelService
from app.services.cache_service import CacheService

logger = structlog.get_logger()
router = APIRouter()

# Track startup time
_startup_time = time.time()

def get_services(request: Request):
    """Get model and cache services from app state"""
    model_service = getattr(request.app.state, 'model_service', None)
    cache_service = getattr(request.app.state, 'cache_service', None)
    return model_service, cache_service

@router.get("/health", response_model=HealthResponse)
async def health_check(
    request: Request,
    services = Depends(get_services)
):
    """
    Health check endpoint
    
    Returns the current status of the recommendation system including:
    - Service uptime
    - Model loading status
    - Cache connection status
    - API version
    """
    model_service, cache_service = services
    
    uptime = time.time() - _startup_time
    model_loaded = model_service is not None and model_service.is_loaded
    cache_connected = cache_service is not None and cache_service.is_connected
    
    status = "healthy"
    if not model_loaded:
        status = "degraded"
    
    response = HealthResponse(
        status=status,
        uptime=uptime,
        model_loaded=model_loaded,
        cache_connected=cache_connected,
        version="1.0.0"
    )
    
    logger.info("Health check performed", 
               status=status, 
               uptime=uptime, 
               model_loaded=model_loaded,
               cache_connected=cache_connected)
    
    return response

@router.get("/model/stats", response_model=ModelStats)
async def get_model_statistics(
    services = Depends(get_services)
):
    """
    Get detailed model statistics and metadata
    
    Returns comprehensive information about the loaded model including:
    - Training data statistics
    - Model parameters
    - Performance metrics
    - Usage statistics
    """
    model_service, cache_service = services
    
    if not model_service or not model_service.is_loaded:
        return ModelStats(
            total_users=0,
            total_items=0,
            global_mean_rating=0.0,
            model_alpha=0.0,
            latent_factors=0,
            model_version="unknown",
            last_trained=None,
            performance_metrics=None
        )
    
    try:
        stats = model_service.get_model_stats()
        
        response = ModelStats(
            total_users=stats.get('total_users', 0),
            total_items=stats.get('total_items', 0),
            global_mean_rating=stats.get('global_mean_rating', 0.0),
            model_alpha=stats.get('model_alpha', 0.0),
            latent_factors=stats.get('latent_factors', 0),
            model_version="1.0.0",
            last_trained=None,  # Would be set from model metadata
            performance_metrics={
                "predictions_made": stats.get('predictions_made', 0),
                "recommendations_made": stats.get('recommendations_made', 0),
                "model_size_mb": 0.0  # Would calculate from model file
            }
        )
        
        logger.info("Model statistics retrieved", 
                   total_users=response.total_users,
                   total_items=response.total_items)
        
        return response
        
    except Exception as e:
        logger.error("Failed to get model statistics", error=str(e))
        # Return empty stats rather than error
        return ModelStats(
            total_users=0,
            total_items=0,
            global_mean_rating=0.0,
            model_alpha=0.0,
            latent_factors=0,
            model_version="error",
            last_trained=None,
            performance_metrics=None
        )

@router.get("/cache/stats")
async def get_cache_statistics(services = Depends(get_services)):
    """
    Get cache performance statistics
    
    Returns Redis cache statistics including:
    - Connection status
    - Hit/miss ratios
    - Memory usage
    - Command statistics
    """
    model_service, cache_service = services
    
    if not cache_service:
        return {
            "connected": False,
            "message": "Cache service not available"
        }
    
    try:
        cache_stats = await cache_service.get_stats()
        
        logger.info("Cache statistics retrieved", connected=cache_stats.get('connected', False))
        
        return {
            "success": True,
            **cache_stats
        }
        
    except Exception as e:
        logger.error("Failed to get cache statistics", error=str(e))
        return {
            "success": False,
            "connected": False,
            "error": str(e)
        }

@router.post("/cache/clear")
async def clear_cache(
    pattern: str = "*",
    services = Depends(get_services)
):
    """
    Clear cache entries matching pattern
    
    Clears cached recommendations and predictions. Use with caution in production.
    
    - **pattern**: Pattern to match keys for deletion (default: "*" for all)
    """
    model_service, cache_service = services
    
    if not cache_service:
        return {
            "success": False,
            "message": "Cache service not available"
        }
    
    try:
        cleared_count = await cache_service.clear_pattern(pattern)
        
        logger.info("Cache cleared", pattern=pattern, cleared_count=cleared_count)
        
        return {
            "success": True,
            "message": f"Cleared {cleared_count} cache entries",
            "pattern": pattern,
            "cleared_count": cleared_count
        }
        
    except Exception as e:
        logger.error("Failed to clear cache", pattern=pattern, error=str(e))
        return {
            "success": False,
            "error": str(e),
            "pattern": pattern
        }