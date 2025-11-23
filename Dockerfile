# ===========================
# 1) Base image (Python 3.12)
# ===========================
FROM python:3.12-slim

# Avoid bytecode files and enable unbuffered logs
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# ===========================
# 2) System dependencies
# - build-essential: for packages that need compilation (spaCy, etc.)
# - tini: proper PID 1 init for clean shutdowns
# ===========================
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential tini && \
    rm -rf /var/lib/apt/lists/*

# ===========================
# 3) Working directory
# ===========================
WORKDIR /app

# ===========================
# 4) Core ML deps first (CPU wheels)
# - Install numpy first, then torch/torchvision CPU wheels for reliability
# - Keep torch out of requirements.txt to avoid conflicts
# ===========================
RUN pip install --no-cache-dir "numpy<2.0" \
 && pip install --no-cache-dir torch==2.2.2 torchvision==0.17.2 \
      --index-url https://download.pytorch.org/whl/cpu

# ===========================
# 5) App dependencies (from requirements.txt)
# - requirements.txt SHOULD NOT include torch/torchvision
# - If your requirements includes the spaCy model wheel URL, no extra download needed
# ===========================
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ===========================
# 6) Copy application code
# ===========================
COPY ./app ./app
COPY ./helper_lib ./helper_lib
COPY ./models ./models
COPY ./gan ./gan

# ===========================
# 7) Artifacts
# - Ensure output directories exist
# - Copy trained weights into the image so the API is ready right after build
# ===========================
RUN mkdir -p /app/artifacts/checkpoints /app/artifacts/samples
COPY ./artifacts/checkpoints /app/artifacts/checkpoints
COPY ./artifacts/generator.pt /app/artifacts/generator.pt


# ===========================
# 8) Networking and startup
# ===========================
EXPOSE 8000
ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
