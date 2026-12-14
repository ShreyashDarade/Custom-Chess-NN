# Python ML service (gRPC :50051). Build context: repository root.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update \
 && apt-get install -y --no-install-recommends stockfish \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# CPU wheels keep the image small; use a CUDA base image + default torch wheel for GPU hosts.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch
COPY ml/pyproject.toml ml/pyproject.toml
COPY ml/src ml/src
RUN pip install ./ml

ENV CHESS_ML_DATA_DIR=/app/data CHESS_ML_ARTIFACTS_DIR=/app/artifacts
EXPOSE 50051
CMD ["python", "-m", "chess_ml.rpc.server"]
