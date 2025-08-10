from fastapi import APIRouter, Request, Depends
import structlog
from datetime import datetime
from typing import Dict, Any

from app.models.response_models import AnalyticsDashboard

logger = structlog.get_logger()
router = APIRouter()

# In production, these would come from a proper analytics database
_analytics_data = {
    "total_requests": 0,
    "total_recommendations": 0,
    "total_predictions": 0,
    "response_times": [],
    "user_requests": {},
    "item_requests": {},
    "errors": 0
}

def get_services(request: Request):
    """Get services from app state"""
    model_service = getattr(request.app.state, 'model_service', None)
    cache_service = getattr(request.app.state, 'cache_service', None)
    return model_service, cache_service

@router.get("/analytics/dashboard", response_model=AnalyticsDashboard)
async def get_analytics_dashboard(services = Depends(get_services)):
    """
    Get comprehensive analytics dashboard
    
    Returns analytics data including:
    - Request statistics
    - Performance metrics
    - Top users and items
    - Error rates
    - Cache performance
    """
    model_service, cache_service = services
    
    try:
        # Get model statistics
        model_stats = {}
        if model_service and model_service.is_loaded:
            model_stats = model_service.get_model_stats()
        
        # Get cache statistics
        cache_stats = {}
        if cache_service:
            cache_stats = await cache_service.get_stats()
        
        # Calculate metrics
        avg_response_time = (
            sum(_analytics_data["response_times"]) / len(_analytics_data["response_times"])
            if _analytics_data["response_times"] else 0.0
        )
        
        total_requests = _analytics_data["total_requests"]
        error_rate = _analytics_data["errors"] / total_requests if total_requests > 0 else 0.0
        
        # Get top users and items
        top_users = [
            {"user_id": user_id, "request_count": count}
            for user_id, count in sorted(
                _analytics_data["user_requests"].items(), 
                key=lambda x: x[1], 
                reverse=True
            )[:10]
        ]
        
        top_items = [
            {"item_id": item_id, "request_count": count}
            for item_id, count in sorted(
                _analytics_data["item_requests"].items(),
                key=lambda x: x[1],
                reverse=True
            )[:10]
        ]
        
        # Calculate cache hit rate
        cache_hit_rate = 0.0
        if cache_stats.get("connected") and cache_stats.get("keyspace_hits", 0) > 0:
            hits = cache_stats.get("keyspace_hits", 0)
            misses = cache_stats.get("keyspace_misses", 0)
            cache_hit_rate = hits / (hits + misses) if (hits + misses) > 0 else 0.0
        
        dashboard = AnalyticsDashboard(
            total_requests=total_requests,
            total_recommendations=model_stats.get("recommendations_made", 0),
            total_predictions=model_stats.get("predictions_made", 0),
            average_response_time=avg_response_time,
            top_users=top_users,
            top_items=top_items,
            error_rate=error_rate,
            cache_hit_rate=cache_hit_rate
        )
        
        logger.info("Analytics dashboard retrieved")
        
        return dashboard
        
    except Exception as e:
        logger.error("Failed to get analytics dashboard", error=str(e))
        
        # Return empty dashboard on error
        return AnalyticsDashboard(
            total_requests=0,
            total_recommendations=0,
            total_predictions=0,
            average_response_time=0.0,
            top_users=[],
            top_items=[],
            error_rate=0.0,
            cache_hit_rate=0.0
        )

@router.get("/analytics/metrics")
async def get_raw_metrics():
    """
    Get raw analytics metrics
    
    Returns raw analytics data for monitoring and alerting systems.
    """
    try:
        return {
            "success": True,
            "data": _analytics_data,
            "timestamp": datetime.utcnow().isoformat()
        }
    except Exception as e:
        logger.error("Failed to get raw metrics", error=str(e))
        return {
            "success": False,
            "error": str(e),
            "timestamp": datetime.utcnow().isoformat()
        }

# Utility function to track analytics (would be called from middleware)
def track_request(
    endpoint: str,
    user_id: str = None,
    item_id: str = None,
    response_time: float = 0.0,
    success: bool = True
):
    """Track request analytics"""
    global _analytics_data
    
    _analytics_data["total_requests"] += 1
    _analytics_data["response_times"].append(response_time)
    
    if endpoint == "recommendations":
        _analytics_data["total_recommendations"] += 1
    elif endpoint == "predict":
        _analytics_data["total_predictions"] += 1
    
    if user_id:
        _analytics_data["user_requests"][user_id] = (
            _analytics_data["user_requests"].get(user_id, 0) + 1
        )
    
    if item_id:
        _analytics_data["item_requests"][item_id] = (
            _analytics_data["item_requests"].get(item_id, 0) + 1
        )
    
    if not success:
        _analytics_data["errors"] += 1
    
    # Keep only last 1000 response times for memory efficiency
    if len(_analytics_data["response_times"]) > 1000:
        _analytics_data["response_times"] = _analytics_data["response_times"][-1000:]