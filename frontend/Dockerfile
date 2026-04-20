# Frontend Dockerfile for HeartXplain Dashboard
FROM node:20-slim

# Set working directory
WORKDIR /app

# Install dependencies first (for caching)
COPY package*.json ./
RUN npm install

# Copy application files
COPY . .

# Expose Vite dev server port
EXPOSE 5173

# Define the build-time environment variable for dev usage
# Note: In production builds, this is baked in. In dev, Vite picks it up from the host.
ENV VITE_API_URL=http://localhost:8000

# Start Vite in development mode, listening on all interfaces
CMD ["npm", "run", "dev", "--", "--host", "0.0.0.0"]
