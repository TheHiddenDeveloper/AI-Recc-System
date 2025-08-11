"""
Production Recommender Class

This module contains the production version of the recommendation system
that loads and uses your trained hybrid model.
"""

import numpy as np
from typing import List, Dict, Any, Optional
import structlog
from scipy.sparse import csr_matrix

logger = structlog.get_logger()

class ProductionRecommender:
    """Production-ready recommender with your trained model"""
    
    def __init__(self, model_path: str):
        """Initialize with saved model"""
        self.model_path = model_path
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load the trained model from file"""
        try:
            logger.info("Loading production model", model_path=self.model_path)
            
            # Load the actual model data
            data = np.load(self.model_path, allow_pickle=True)
            
            # Create model object to hold the data
            self.model = type('HybridModel', (), {})()
            
            # Load model components
            self.model.user_factors = data['user_factors']
            self.model.item_factors = data['item_factors']
            self.model.user_bias = data['user_bias']
            self.model.item_bias = data['item_bias']
            self.model.global_mean = float(data['global_mean'])
            
            # Reconstruct sparse content similarity matrix
            self.model.content_similarity = csr_matrix(
                (data['content_similarity_data'], 
                 data['content_similarity_indices'], 
                 data['content_similarity_indptr']),
                shape=tuple(data['content_similarity_shape'])
            ).toarray()
            
            # Load mappings
            self.model.user_to_idx = data['user_to_idx'].item()
            self.model.item_to_idx = data['item_to_idx'].item()
            self.model.content_item_to_idx = data['content_item_to_idx'].item()
            self.model.idx_to_user = data['idx_to_user'].item()
            self.model.idx_to_item = data['idx_to_item'].item()
            
            # Load parameters
            self.model.alpha = float(data['alpha'])
            self.model.n_factors = int(data['n_factors'])
            
            logger.info("Production model loaded successfully",
                       users=len(self.model.user_to_idx),
                       items=len(self.model.item_to_idx),
                       factors=self.model.n_factors)
            
        except Exception as e:
            logger.error("Failed to load production model", error=str(e))
            raise
    
    def _predict_collaborative(self, user_idx: int, item_idx: int) -> float:
        """Predict rating using collaborative filtering"""
        if user_idx >= len(self.model.user_factors) or item_idx >= len(self.model.item_factors):
            return self.model.global_mean
        
        # Reconstruct sigma matrix
        sigma = np.eye(self.model.n_factors)
        
        pred = (self.model.global_mean + 
                self.model.user_bias[user_idx] + 
                self.model.item_bias[item_idx] + 
                np.dot(self.model.user_factors[user_idx], 
                       np.dot(sigma, self.model.item_factors[item_idx])))
        
        return np.clip(pred, 1, 5)
    
    def _predict_content_based(self, target_item: str, user_items: List[str], user_ratings: List[float]) -> float:
        """Predict rating using content-based filtering"""
        if target_item not in self.model.content_item_to_idx:
            return 3.0
        
        target_idx = self.model.content_item_to_idx[target_item]
        similarities = []
        ratings = []
        
        for item, rating in zip(user_items, user_ratings):
            if item in self.model.content_item_to_idx:
                item_idx = self.model.content_item_to_idx[item]
                sim = self.model.content_similarity[target_idx, item_idx]
                similarities.append(sim)
                ratings.append(rating)
        
        if not similarities:
            return 3.0
        
        similarities = np.array(similarities)
        ratings = np.array(ratings)
        
        if np.sum(similarities) == 0:
            return np.mean(ratings)
        
        return np.average(ratings, weights=similarities)
    
    def predict_rating(self, user_id: str, item_id: str, user_history: Optional[Dict] = None) -> float:
        """Predict single rating using hybrid approach"""
        try:
            # Collaborative filtering prediction
            if user_id in self.model.user_to_idx and item_id in self.model.item_to_idx:
                user_idx = self.model.user_to_idx[user_id]
                item_idx = self.model.item_to_idx[item_id]
                cf_pred = self._predict_collaborative(user_idx, item_idx)
            else:
                cf_pred = self.model.global_mean
            
            # Content-based prediction
            if user_history and 'items' in user_history and 'ratings' in user_history:
                cb_pred = self._predict_content_based(
                    item_id, 
                    user_history['items'], 
                    user_history['ratings']
                )
            else:
                cb_pred = 3.0
            
            # Hybrid combination
            hybrid_pred = self.model.alpha * cf_pred + (1 - self.model.alpha) * cb_pred
            
            return float(np.clip(hybrid_pred, 1, 5))
            
        except Exception as e:
            logger.error("Rating prediction failed", error=str(e))
            return self.model.global_mean
    
    def get_recommendations(self, user_id: str, n_items: int = 10) -> List[str]:
        """Get recommendations for user"""
        try:
            if user_id not in self.model.user_to_idx:
                # Cold start: return popular items
                # This would need to be implemented based on your training data
                # For now, return a subset of available items
                all_items = list(self.model.item_to_idx.keys())
                return all_items[:n_items]
            
            user_idx = self.model.user_to_idx[user_id]
            
            # Get all items user hasn't interacted with
            # This would need user interaction history from your system
            all_items = list(self.model.item_to_idx.keys())
            
            # Predict ratings for all items
            predictions = []
            for item_id in all_items:
                if item_id in self.model.item_to_idx:
                    item_idx = self.model.item_to_idx[item_id]
                    pred = self._predict_collaborative(user_idx, item_idx)
                    predictions.append((item_id, pred))
            
            # Sort by predicted rating and return top N
            predictions.sort(key=lambda x: x[1], reverse=True)
            return [item_id for item_id, _ in predictions[:n_items]]
            
        except Exception as e:
            logger.error("Recommendation generation failed", error=str(e))
            # Return fallback recommendations
            all_items = list(self.model.item_to_idx.keys())
            return all_items[:n_items]
    
    def get_similar_items(self, item_id: str, n_items: int = 5) -> List[str]:
        """Get similar items based on content"""
        try:
            if item_id not in self.model.content_item_to_idx:
                return []
            
            item_idx = self.model.content_item_to_idx[item_id]
            similarities = self.model.content_similarity[item_idx]
            
            # Get top similar items (excluding the item itself)
            similar_indices = np.argsort(similarities)[::-1][1:n_items+1]
            
            # Convert indices back to item IDs
            idx_to_content_item = {v: k for k, v in self.model.content_item_to_idx.items()}
            similar_items = [idx_to_content_item[idx] for idx in similar_indices 
                           if idx in idx_to_content_item]
            
            return similar_items[:n_items]
            
        except Exception as e:
            logger.error("Similar items retrieval failed", error=str(e))
            return []
    
    def explain_recommendation(self, user_id: str, item_id: str) -> str:
        """Provide explanation for recommendation"""
        try:
            if user_id not in self.model.user_to_idx:
                return f"This item '{item_id}' is recommended because it's popular among users with similar preferences."
            
            if item_id not in self.model.item_to_idx:
                return f"This item '{item_id}' is recommended based on content similarity to items you've liked."
            
            user_idx = self.model.user_to_idx[user_id]
            item_idx = self.model.item_to_idx[item_id]
            
            cf_score = self._predict_collaborative(user_idx, item_idx)
            final_score = self.model.alpha * cf_score + (1-self.model.alpha) * 3.0
            
            return f"Predicted rating: {final_score:.2f}/5.0. Based on your preferences and similar users' ratings."
            
        except Exception as e:
            logger.error("Explanation generation failed", error=str(e))
            return "Unable to generate explanation for this recommendation."
    
    def get_model_stats(self) -> Dict[str, Any]:
        """Get model statistics"""
        try:
            return {
                'total_users': len(self.model.user_to_idx),
                'total_items': len(self.model.item_to_idx),
                'global_mean_rating': float(self.model.global_mean),
                'model_alpha': float(self.model.alpha),
                'latent_factors': int(self.model.n_factors),
                'content_items': len(self.model.content_item_to_idx)
            }
        except Exception as e:
            logger.error("Failed to get model stats", error=str(e))
            return {
                'total_users': 0,
                'total_items': 0,
                'global_mean_rating': 0.0,
                'model_alpha': 0.0,
                'latent_factors': 0,
                'content_items': 0
            }