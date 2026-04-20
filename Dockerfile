# Stage 1: Build Frontend
FROM node:20-slim as build-frontend
WORKDIR /frontend
COPY frontend/package*.json ./
RUN npm install
COPY frontend/ .
# Inject production API URL (relative to root)
ENV VITE_API_URL=/api
RUN npm run build

# Stage 2: Final Production Image
FROM python:3.10-slim
WORKDIR /app

# Install system dependencies for scientific libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install python dependencies
RUN pip install --no-cache-dir uv
COPY backend/requirements.txt ./
RUN uv pip install --system --no-cache -r requirements.txt

# Create static directory and copy built frontend assets
RUN mkdir -p /app/static
COPY --from=build-frontend /frontend/dist /app/static

# Copy all backend files (models, data, code)
COPY backend/ .

# Setup user for Hugging Face Spaces (UID 1000)
# Hugging Face Spaces require the app to run as UID 1000
RUN useradd -m -u 1000 user
RUN chown -R user:user /app
USER user

# Set environment variables for Hugging Face
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONPATH=/app

EXPOSE 7860
ENV PORT=7860

# Run the FastAPI server
# We serve the frontend via StaticFiles (mounted in main.py) and the API via the routes
CMD ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]
