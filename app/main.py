from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn
import asyncio
import structlog
from contextlib import asynccontextmanager
import os
from typing import Optional

from app.api.routes import recommendations, health, analytics
from app.core.config import settings
from app.core.exceptions import setup_exception_handlers
from app.core.middleware import setup_middleware
from app.services.model_service import ModelService
from app.services.cache_service import CacheService

# Configure structured logging
structlog.configure(
    processors=[
        structlog.stdlib.filter_by_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.UnicodeDecoder(),
        structlog.processors.JSONRenderer()
    ],
    context_class=dict,
    logger_factory=structlog.stdlib.LoggerFactory(),
    cache_logger_on_first_use=True,
)

logger = structlog.get_logger()

# Global services
model_service: Optional[ModelService] = None
cache_service: Optional[CacheService] = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifespan - startup and shutdown events"""
    global model_service, cache_service
    
    logger.info("🚀 Starting AI Recommendation System API")
    
    try:
        # Initialize cache service
        cache_service = CacheService(
            redis_url=settings.REDIS_URL,
            default_ttl=settings.CACHE_TTL
        )
        await cache_service.connect()
        logger.info("✅ Cache service connected")
        
        # Initialize model service
        model_service = ModelService(
            model_path=settings.MODEL_PATH,
            cache_service=cache_service
        )
        await model_service.load_model()
        logger.info("✅ Model service loaded")
        
        # Store services in app state
        app.state.model_service = model_service
        app.state.cache_service = cache_service
        
        logger.info("🎯 API startup completed successfully")
        yield
        
    except Exception as e:
        logger.error("❌ Failed to start API", error=str(e))
        raise
    finally:
        # Cleanup
        logger.info("🔄 Shutting down services")
        if cache_service:
            await cache_service.disconnect()
        logger.info("✅ API shutdown completed")

# Create FastAPI app
app = FastAPI(
    title="AI Recommendation System API",
    description="Production-ready hybrid recommendation system combining collaborative filtering and content-based approaches",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan
)

# Setup middleware
setup_middleware(app)

# Setup exception handlers
setup_exception_handlers(app)

# Include API routes
app.include_router(recommendations.router, prefix="/api/v1", tags=["Recommendations"])
app.include_router(health.router, prefix="/api/v1", tags=["Health"])
app.include_router(analytics.router, prefix="/api/v1", tags=["Analytics"])

@app.get("/", response_model=dict)
async def root():
    """Root endpoint with API information"""
    return {
        "service": "AI Recommendation System API",
        "version": "1.0.0",
        "status": "operational",
        "docs_url": "/docs",
        "health_check": "/api/v1/health",
        "endpoints": {
            "recommendations": "/api/v1/recommendations/{user_id}",
            "rating_prediction": "/api/v1/predict",
            "similar_items": "/api/v1/similar/{item_id}",
            "batch_predictions": "/api/v1/batch/predict",
            "model_stats": "/api/v1/model/stats",
            "analytics": "/api/v1/analytics/dashboard"
        }
    }

if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
        log_level="info",
        workers=1 if settings.DEBUG else 4
    )