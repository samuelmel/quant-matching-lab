# Multi-stage single-container build for 24/7 Paper-Live Cloud Runner + React Dashboard
# Works out-of-the-box on Railway, Render, Fly.io, or local Docker/Podman

# --- Stage 1: Build React + Tailwind Frontend ---
FROM node:22-slim AS frontend-builder
WORKDIR /build/frontend
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm install --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# --- Stage 2: Python 3.12 FastAPI + APScheduler Runtime ---
FROM python:3.12-slim AS runtime
WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000 \
    PAPER_LIVE_DATA_DIR=/app/data/cloud_runner \
    FRONTEND_DIST_DIR=/app/frontend/dist \
    ENABLE_CROSS_SECTIONAL=false

# Install uv for fast, reproducible Python dependency installs
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

COPY services/cloud_runner/requirements.txt ./services/cloud_runner/requirements.txt
RUN uv pip install --system --no-cache -r services/cloud_runner/requirements.txt

COPY services/cloud_runner/ ./services/cloud_runner/
COPY --from=frontend-builder /build/frontend/dist ./frontend/dist

RUN mkdir -p /app/data/cloud_runner

EXPOSE 8000

CMD ["sh", "-c", "uvicorn services.cloud_runner.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
