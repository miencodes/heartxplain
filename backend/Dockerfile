# Backend Dockerfile for HeartXplain API
FROM python:3.9

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE 1
ENV PYTHONUNBUFFERED 1
ENV HOST 0.0.0.0
ENV PORT 8000

# Install minimal system dependencies (full image already has built-in tools)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Install 'uv' for lightning-fast package installation
RUN pip install --no-cache-dir uv

# Checkpoint 1: Core API Framework (FastAPI, Uvicorn)
RUN uv pip install --system --no-cache \
    fastapi uvicorn python-multipart python-dotenv google-generativeai

# Checkpoint 2: Data & Science Foundation (Pandas, Numpy, Scikit-Learn)
RUN uv pip install --system --no-cache \
    "pandas>=2.0.0" "numpy>=1.26.0,<2.0.0" "scikit-learn>=1.3.0" joblib matplotlib

# Checkpoint 3: Heavy AI Engine (XGBoost - The largest download)
RUN uv pip install --system --no-cache \
    "xgboost>=2.0.0"

# Checkpoint 4: Explainability & Metrics (SHAP, Fairlearn, Mapie, Numba)
RUN uv pip install --system --no-cache \
    "shap>=0.43.0" "lime>=0.2.0.1" "mapie>=0.8.0" "fairlearn>=0.10.0" "numba>=0.59.0" "llvmlite>=0.42.0"

# Copy application files
COPY . .

# Expose the API port
EXPOSE 8000

# Command to run the application
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
