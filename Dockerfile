# Smart Traffic Enforcement - Docker Image
# Build: docker build -t smart-traffic-enforcement .
# Run: docker run -d --name traffic -p 8501:8501 \
#   -v $(pwd)/data:/app/data \
#   -v $(pwd)/models:/app/models \
#   -v $(pwd)/reports:/app/reports \
#   smart-traffic-enforcement

FROM python:3.12-slim

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Create app user
RUN useradd -m -u 1000 appuser

# Set working directory
WORKDIR /app

# Copy requirements first for better caching
COPY smart_traffic_enforcement/requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY smart_traffic_enforcement/ ./smart_traffic_enforcement/
COPY PRODUCT_REQUIREMENTS_DOCUMENT.md .
COPY TECHNICAL_REQUIREMENTS_DOCUMENT.md .
COPY README.md .

# Create necessary directories
RUN mkdir -p /app/data/db /app/data/violations_img /app/models /app/reports

# Set ownership
RUN chown -R appuser:appuser /app

# Switch to non-root user
USER appuser

# Expose Streamlit port
EXPOSE 8501

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

# Run Streamlit
CMD ["streamlit", "run", "smart_traffic_enforcement/app.py", \
     "--server.port=8501", "--server.address=0.0.0.0", \
     "--server.headless=true", "--server.enableCORS=false", \
     "--server.enableXsrfProtection=false"]
