from fastapi import APIRouter, Request, Depends
import structlog
from datetime import datetime
from typing import Dict, Any

from app.models.response_models import AnalyticsDashboard

logger = structlog.get_logger()
router = APIRouter()

# Analytics data - in production this would come from a proper analytics database
class AnalyticsStore:
    def __init__(self):
        self.total_requests = 0
        self.total_recommendations = 0
        self.total_predictions = 0
        self.response_times = []
        self.user_requests = {}
        self.item_requests = {}
        self.errors = 0
    
    def track_request(self, endpoint: str, user_id: str = None, item_id: str = None, 
                     response_time: float = 0.0, success: bool = True):
        """Track request analytics"""
        self.total_requests += 1
        self.response_times.append(response_time)
        
        if endpoint == "recommendations":
            self.total_recommendations += 1
        elif endpoint == "predict":
            self.total_predictions += 1
        
        if user_id:
            self.user_requests[user_id] = self.user_requests.get(user_id, 0) + 1
        
        if item_id:
            self.item_requests[item_id] = self.item_requests.get(item_id, 0) + 1
        
        if not success:
            self.errors += 1
        
        # Keep only last 1000 response times for memory efficiency
        if len(self.response_times) > 1000:
            self.response_times = self.response_times[-1000:]

analytics_store = AnalyticsStore()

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
            sum(analytics_store.response_times) / len(analytics_store.response_times)
            if analytics_store.response_times else 0.0
        )
        
        total_requests = analytics_store.total_requests
        error_rate = analytics_store.errors / total_requests if total_requests > 0 else 0.0
        
        # Get top users and items
        top_users = [
            {"user_id": user_id, "request_count": count}
            for user_id, count in sorted(
                analytics_store.user_requests.items(), 
                key=lambda x: x[1], 
                reverse=True
            )[:10]
        ]
        
        top_items = [
            {"item_id": item_id, "request_count": count}
            for item_id, count in sorted(
                analytics_store.item_requests.items(),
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
            "data": {
                "total_requests": analytics_store.total_requests,
                "total_recommendations": analytics_store.total_recommendations,
                "total_predictions": analytics_store.total_predictions,
                "response_times": analytics_store.response_times[-100:],  # Last 100 for API response
                "user_requests": dict(list(analytics_store.user_requests.items())[:50]),  # Top 50
                "item_requests": dict(list(analytics_store.item_requests.items())[:50]),  # Top 50
                "errors": analytics_store.errors
            },
            "timestamp": datetime.utcnow().isoformat()
        }
    except Exception as e:
        logger.error("Failed to get raw metrics", error=str(e))
        return {
            "success": False,
            "error": str(e),
            "timestamp": datetime.utcnow().isoformat()
        }