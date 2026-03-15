# ══════════════════════════════════════════════
# DeepDive v3.0 — Application Image
# Backend (FastAPI) + Frontend (React SPA)
# ══════════════════════════════════════════════
# 빌드 옵션:
#   GPU 서버: docker build -t deepdive .
#   CPU 서버: docker build --build-arg USE_CPU=true -t deepdive .
# ══════════════════════════════════════════════
FROM python:3.11-slim AS base

ARG USE_CPU=false

WORKDIR /app

# ── 시스템 의존성 ──
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# ── Python 의존성 (캐시 레이어) ──
COPY backend/requirements.txt /app/requirements.txt
COPY backend/requirements-cpu.txt /app/requirements-cpu.txt

# CPU 모드: PyTorch CPU 전용 (~800MB), GPU 모드: CUDA 포함 (~4GB)
RUN if [ "$USE_CPU" = "true" ]; then \
      pip install --no-cache-dir -r requirements.txt \
        --extra-index-url https://download.pytorch.org/whl/cpu; \
    else \
      pip install --no-cache-dir -r requirements.txt; \
    fi

# ── 소스 코드 복사 ──
COPY backend/ /app/backend/
COPY frontend/ /app/frontend/

# ── 런타임 디렉토리 ──
RUN mkdir -p /app/uploads/reports

# ── 환경 변수 ──
ENV PYTHONPATH=/app/backend
ENV UPLOAD_DIR=/app/uploads

EXPOSE 8000

# ── 헬스체크 ──
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
  CMD curl -sf http://localhost:8000/api/health || exit 1

# ── 실행 ──
# workers=2: 소규모~중규모 트래픽에 적합
# limit-max-requests: 메모리 누수 방지용 워커 재시작
CMD ["uvicorn", "app.main:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "2", \
     "--limit-max-requests", "10000", \
     "--access-log"]
