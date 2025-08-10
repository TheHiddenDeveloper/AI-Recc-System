import numpy as np
import structlog
from typing import List, Dict, Any, Optional, Tuple
import asyncio
import time
from pathlib import Path

from app.core.exceptions import ModelNotLoadedError, PredictionError, UserNotFoundError, ItemNotFoundError
from app.services.cache_service import CacheService

logger = structlog.get_logger()

class ModelService:
    """Service for managing the recommendation model"""
    
    def __init__(self, model_path: str, cache_service: Optional[CacheService] = None):
        self.model_path = model_path
        self.cache_service = cache_service
        self.model = None
        self.is_loaded = False
        self.load_time = None
        self.prediction_count = 0
        self.recommendation_count = 0
    
    async def load_model(self) -> None:
        """Load the trained model from file"""
        try:
            logger.info("Loading recommendation model", model_path=self.model_path)
            
            if not Path(self.model_path).exists():
                raise FileNotFoundError(f"Model file not found: {self.model_path}")
            
            # Import the ProductionRecommender class (assuming it's available)
            # In a real deployment, you'd have the model class available
            from app.ml.production_recommender import ProductionRecommender
            
            # Load model in a thread pool to avoid blocking
            loop = asyncio.get_event_loop()
            self.model = await loop.run_in_executor(
                None, ProductionRecommender, self.model_path
            )
            
            self.is_loaded = True
            self.load_time = time.time()
            
            logger.info("Model loaded successfully", 
                       model_stats=self.model.get_model_stats())
            
        except Exception as e:
            logger.error("Failed to load model", error=str(e))
            raise ModelNotLoadedError()
    
    def _check_model_loaded(self) -> None:
        """Check if model is loaded, raise exception if not"""
        if not self.is_loaded or self.model is None:
            raise ModelNotLoadedError()
    
    async def predict_rating(
        self, 
        user_id: str, 
        item_id: str, 
        user_history: Optional[Dict[str, List[Any]]] = None
    ) -> Tuple[float, float, str]:
        """
        Predict rating for user-item pair
        
        Returns:
            Tuple of (predicted_rating, confidence, method_used)
        """
        self._check_model_loaded()
        
        try:
            # Check cache first
            cache_key = f"prediction:{user_id}:{item_id}"
            if self.cache_service:
                cached_result = await self.cache_service.get(cache_key)
                if cached_result:
                    return cached_result
            
            start_time = time.time()
            
            # Make prediction using the model
            loop = asyncio.get_event_loop()
            predicted_rating = await loop.run_in_executor(
                None, 
                self.model.predict_rating, 
                user_id, 
                item_id, 
                user_history
            )
            
            processing_time = time.time() - start_time
            
            # Determine method and confidence
            is_known_user = user_id in self.model.model.user_to_idx
            is_known_item = item_id in self.model.model.item_to_idx
            
            if is_known_user and is_known_item:
                method = "hybrid"
                confidence = 0.8
            elif is_known_user or is_known_item:
                method = "content_based" if is_known_item else "user_based"
                confidence = 0.6
            else:
                method = "global_average"
                confidence = 0.3
            
            result = (float(predicted_rating), confidence, method)
            
            # Cache the result
            if self.cache_service:
                await self.cache_service.set(cache_key, result, ttl=1800)  # 30 minutes
            
            self.prediction_count += 1
            
            logger.debug("Rating predicted", 
                        user_id=user_id,
                        item_id=item_id,
                        rating=predicted_rating,
                        method=method,
                        processing_time=processing_time)
            
            return result
            
        except Exception as e:
            logger.error("Rating prediction failed", 
                        user_id=user_id,
                        item_id=item_id,
                        error=str(e))
            raise PredictionError(f"Rating prediction failed: {str(e)}")
    
    async def get_recommendations(
        self, 
        user_id: str, 
        n_items: int = 10,
        include_explanation: bool = False
    ) -> Tuple[List[str], bool, str]:
        """
        Get recommendations for a user
        
        Returns:
            Tuple of (item_ids, is_cold_start, algorithm_used)
        """
        self._check_model_loaded()
        
        try:
            # Check cache first
            cache_key = f"recommendations:{user_id}:{n_items}"
            if self.cache_service:
                cached_result = await self.cache_service.get(cache_key)
                if cached_result:
                    return cached_result
            
            start_time = time.time()
            
            # Get recommendations from model
            loop = asyncio.get_event_loop()
            recommendations = await loop.run_in_executor(
                None,
                self.model.get_recommendations,
                user_id,
                n_items
            )
            
            processing_time = time.time() - start_time
            
            # Determine if cold start
            is_cold_start = user_id not in self.model.model.user_to_idx
            algorithm_used = "popularity" if is_cold_start else "hybrid"
            
            result = (recommendations, is_cold_start, algorithm_used)
            
            # Cache the result
            if self.cache_service:
                await self.cache_service.set(cache_key, result, ttl=3600)  # 1 hour
            
            self.recommendation_count += 1
            
            logger.debug("Recommendations generated",
                        user_id=user_id,
                        n_items=len(recommendations),
                        is_cold_start=is_cold_start,
                        processing_time=processing_time)
            
            return result
            
        except Exception as e:
            logger.error("Recommendation generation failed",
                        user_id=user_id,
                        error=str(e))
            raise PredictionError(f"Recommendation generation failed: {str(e)}")
    
    async def get_similar_items(self, item_id: str, n_items: int = 5) -> List[str]:
        """Get similar items based on content"""
        self._check_model_loaded()
        
        try:
            # Check if item exists
            if item_id not in self.model.model.content_item_to_idx:
                raise ItemNotFoundError(item_id)
            
            # Check cache first
            cache_key = f"similar:{item_id}:{n_items}"
            if self.cache_service:
                cached_result = await self.cache_service.get(cache_key)
                if cached_result:
                    return cached_result
            
            start_time = time.time()
            
            # Get similar items from model
            loop = asyncio.get_event_loop()
            similar_items = await loop.run_in_executor(
                None,
                self.model.get_similar_items,
                item_id,
                n_items
            )
            
            processing_time = time.time() - start_time
            
            # Cache the result
            if self.cache_service:
                await self.cache_service.set(cache_key, similar_items, ttl=7200)  # 2 hours
            
            logger.debug("Similar items found",
                        item_id=item_id,
                        n_items=len(similar_items),
                        processing_time=processing_time)
            
            return similar_items
            
        except ItemNotFoundError:
            raise
        except Exception as e:
            logger.error("Similar items retrieval failed",
                        item_id=item_id,
                        error=str(e))
            raise PredictionError(f"Similar items retrieval failed: {str(e)}")
    
    async def explain_recommendation(self, user_id: str, item_id: str) -> str:
        """Get explanation for a recommendation"""
        self._check_model_loaded()
        
        try:
            loop = asyncio.get_event_loop()
            explanation = await loop.run_in_executor(
                None,
                self.model.explain_recommendation,
                user_id,
                item_id
            )
            
            return explanation
            
        except Exception as e:
            logger.error("Explanation generation failed",
                        user_id=user_id,
                        item_id=item_id,
                        error=str(e))
            return "Unable to generate explanation for this recommendation."
    
    def get_model_stats(self) -> Dict[str, Any]:
        """Get model statistics"""
        self._check_model_loaded()
        
        stats = self.model.get_model_stats()
        stats.update({
            "model_loaded": self.is_loaded,
            "load_time": self.load_time,
            "predictions_made": self.prediction_count,
            "recommendations_made": self.recommendation_count,
            "model_path": self.model_path
        })
        
        return stats
    
    async def batch_predict(
        self, 
        requests: List[Dict[str, Any]]
    ) -> List[Tuple[float, float, str]]:
        """Batch prediction for multiple user-item pairs"""
        self._check_model_loaded()
        
        try:
            results = []
            for request in requests:
                user_id = request["user_id"]
                item_id = request["item_id"]
                user_history = request.get("user_history")
                
                result = await self.predict_rating(user_id, item_id, user_history)
                results.append(result)
            
            return results
            
        except Exception as e:
            logger.error("Batch prediction failed", error=str(e))
            raise PredictionError(f"Batch prediction failed: {str(e)}")