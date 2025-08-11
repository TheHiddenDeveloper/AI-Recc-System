from pydantic_settings import BaseSettings
from typing import Optional
import os

class Settings(BaseSettings):
    """Application settings with environment variable support"""
    
    # API Configuration
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    DEBUG: bool = False
    
    # Model Configuration
    MODEL_PATH: str = "models/hybrid_recommender_optimized.npz"
    MAX_RECOMMENDATIONS: int = 100
    DEFAULT_RECOMMENDATIONS: int = 10
    PREDICTION_THRESHOLD: float = 0.5
    
    # Cache Configuration
    REDIS_URL: str = "redis://localhost:6379"
    CACHE_TTL: int = 3600  # 1 hour
    ENABLE_CACHING: bool = True
    
    # Performance Settings
    MAX_BATCH_SIZE: int = 1000
    REQUEST_TIMEOUT: int = 30
    MAX_WORKERS: int = 4
    
    # Security
    API_KEY: Optional[str] = None
    CORS_ORIGINS: list = ["*"]
    RATE_LIMIT_REQUESTS: int = 100
    RATE_LIMIT_MINUTES: int = 1
    
    # Monitoring
    ENABLE_METRICS: bool = True
    LOG_LEVEL: str = "INFO"
    
    # Business Rules
    MIN_USER_HISTORY: int = 1
    SIMILARITY_THRESHOLD: float = 0.1
    QUALITY_THRESHOLD: float = 3.0
    
    class Config:
        env_file = ".env"
        case_sensitive = True

settings = Settings()