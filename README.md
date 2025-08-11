# AI Recommendation System API

A production-ready FastAPI backend for serving hybrid recommendation system predictions using your trained model from the notebook.

## 🚀 Features

- **Hybrid Recommendations**: Uses your trained model combining collaborative filtering and content-based approaches
- **Real-time Predictions**: Fast rating predictions for user-item pairs
- **Batch Processing**: Efficient batch prediction capabilities
- **Similar Items**: Content-based item similarity recommendations
- **Caching Layer**: Redis caching for improved performance
- **Comprehensive Monitoring**: Health checks, analytics, and performance metrics
- **Production Ready**: Optimized for your trained model with Docker support, logging, error handling

## 📋 Prerequisites

- Python 3.9+
- Redis (for caching)
- Your trained model file (`hybrid_recommender_optimized.npz`) from the notebook

## 🛠️ Installation

### Option 1: Docker (Recommended)

1. **Clone and setup**:
```bash
git clone <your-repo>
cd ai-recommendation-api
```

2. **Place your trained model**:
```bash
# Copy your trained model from the notebook to the models directory
cp /path/to/your/hybrid_recommender_optimized.npz ./models/
```

3. **Run with Docker Compose**:
```bash
docker-compose up --build
```

### Option 2: Local Development

1. **Install dependencies**:
```bash
pip install -r requirements.txt
```

2. **Setup environment**:
```bash
cp .env.example .env
# Edit .env with your configuration
```

3. **Start Redis**:
```bash
# Using Docker
docker run -d -p 6379:6379 redis:7-alpine

# Or install locally
# Ubuntu: sudo apt install redis-server
# To confirm you have installed it, run 
# redis-cli ping
# Then:sudo service redis-server start

# macOS: brew install redis
```


4. **Run the API**:
```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

## 📚 API Documentation

Once running, visit:
- **Interactive API Docs**: http://localhost:8000/docs
- **ReDoc Documentation**: http://localhost:8000/redoc
- **Health Check**: http://localhost:8000/api/v1/health

## 🔧 API Endpoints

### Core Recommendation Endpoints

#### Get User Recommendations
```http
POST /api/v1/recommendations/user123
Content-Type: application/json

{
  "n_items": 10,
  "include_explanation": true
}
```

#### Predict Rating
```http
POST /api/v1/predict
Content-Type: application/json

{
  "user_id": "user123",
  "item_id": "item456",
  "user_history": {
    "items": ["item1", "item2"],
    "ratings": [4.5, 3.0]
  }
}
```

#### Get Similar Items
```http
GET /api/v1/similar/B001E4KFG0?n_items=5
```

#### Batch Predictions
```http
POST /api/v1/batch/predict
Content-Type: application/json

{
  "predictions": [
    {"user_id": "user1", "item_id": "item1"},
    {"user_id": "user2", "item_id": "item2"}
  ]
}
```

### Monitoring Endpoints

#### Health Check
```http
GET /api/v1/health
```

#### Model Statistics
```http
GET /api/v1/model/stats
```

#### Analytics Dashboard
```http
GET /api/v1/analytics/dashboard
```

## ⚙️ Configuration

### Environment Variables

Key configuration options in `.env`:

```env
# API Settings
HOST=0.0.0.0
PORT=8000
DEBUG=false

# Model Configuration
MODEL_PATH=models/hybrid_recommender_optimized.npz
MAX_RECOMMENDATIONS=100
DEFAULT_RECOMMENDATIONS=10

# Redis Cache
REDIS_URL=redis://localhost:6379
CACHE_TTL=3600

# Performance
MAX_BATCH_SIZE=1000
REQUEST_TIMEOUT=30
```

## 🏗️ Project Structure

```
app/
├── main.py                 # FastAPI application setup
├── core/
│   ├── config.py          # Configuration management
│   ├── exceptions.py      # Custom exceptions
│   └── middleware.py      # Request/response middleware
├── models/
│   ├── request_models.py  # Pydantic request models
│   └── response_models.py # Pydantic response models
├── services/
│   ├── model_service.py   # Model loading and prediction
│   └── cache_service.py   # Redis caching service
├── api/routes/
│   ├── recommendations.py # Recommendation endpoints
│   ├── health.py         # Health and monitoring
│   └── analytics.py      # Analytics and metrics
└── ml/
    └── production_recommender.py # Production model wrapper
```

## 🔄 Integration with Your Notebook

Your trained model is automatically integrated:

1. **Export your model**: Your notebook already saves the model as `hybrid_recommender_optimized.npz`

2. **Copy model file**:
```bash
cp /path/to/your/hybrid_recommender_optimized.npz ./models/
```

3. **Start the API**: The production class automatically loads your model with all trained parameters

## 📊 Monitoring and Analytics

The API provides comprehensive monitoring:

- **Health Checks**: Service status and component health
- **Performance Metrics**: Response times, request counts
- **Model Statistics**: Prediction accuracy, model parameters
- **Cache Performance**: Hit rates, memory usage
- **Business Metrics**: Recommendation coverage, diversity

## 🚀 Production Deployment

### Performance Tips

1. **Enable caching**: Use Redis for frequently accessed predictions
2. **Batch requests**: Use batch prediction endpoints for multiple predictions
3. **Resource monitoring**: Monitor memory usage and response times
4. **Load balancing**: Run multiple API instances behind a load balancer

### Security

- Set `API_KEY` for authentication (optional)
- Configure `CORS_ORIGINS` appropriately
- Use HTTPS in production
- Implement rate limiting

### Scaling

- **Horizontal scaling**: Run multiple API instances
- **Database integration**: Store user interactions and feedback
- **Model updates**: Retrain your notebook model and replace the .npz file
- **Monitoring**: Use APM tools for production monitoring

## 🤝 API Usage Examples

### Python Client Example
```python
import requests

# Get recommendations
response = requests.post(
    "http://localhost:8000/api/v1/recommendations/A1RSDE90N6RSZF",
    json={"n_items": 5, "include_explanation": True}
)
recommendations = response.json()

# Predict rating
response = requests.post(
    "http://localhost:8000/api/v1/predict",
    json={
        "user_id": "A1RSDE90N6RSZF",
        "item_id": "B001E4KFG0"
    }
)
prediction = response.json()
```

### JavaScript Client Example
```javascript
// Get recommendations
const response = await fetch('/api/v1/recommendations/A1RSDE90N6RSZF', {
  method: 'POST',
  headers: {'Content-Type': 'application/json'},
  body: JSON.stringify({n_items: 5, include_explanation: true})
});
const recommendations = await response.json();
```

## 📈 Next Steps

1. **Database Integration**: Add persistent storage for user interactions
2. **Real-time Learning**: Implement online learning capabilities  
3. **A/B Testing**: Add experimentation framework
4. **Advanced Features**: Add contextual recommendations, multi-armed bandits

## 🐛 Troubleshooting

### Common Issues

1. **Model not loading**: Check model file path and format
2. **Redis connection**: Ensure Redis is running and accessible
3. **Performance issues**: Ensure Redis caching is enabled and use batch endpoints
4. **Memory usage**: Monitor model size and request patterns

### Logs

Check application logs for detailed error information:
```bash
# Docker logs
docker-compose logs -f api

# Local development
# Logs are printed to stdout with structured JSON format
```

## 📧 Support

For issues and questions:
1. Check the API documentation at `/docs`
2. Review the health check endpoint `/api/v1/health`
3. Check application logs for error details
4. Monitor the analytics dashboard `/api/v1/analytics/dashboard`