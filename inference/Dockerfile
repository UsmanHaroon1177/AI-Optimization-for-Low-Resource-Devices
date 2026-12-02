# SkinSense inference service (FastAPI + MobileNetV3 student + Whisper Urdu ASR) on ONNX Runtime, CPU-only, no PyTorch.
# Build from the repo root's deploy/docker-compose.yml, or: docker build -t skinsense-inference inference/
# Model weights are Git LFS files: run `git lfs pull` before building, or startup fails on an LFS pointer.

# Stage 1: the symptom-text encoder. Google's official 8-bit EmbeddingGemma 2 ONNX (Apache 2.0) is downloaded at a
# pinned revision and cut down to the English + Urdu vocabulary (build_text_encoder.py), so the 242 MB result never
# goes into Git. Needs network access at build time; without it the build fails here.
FROM python:3.11-slim AS text-encoder
ARG EG2_REVISION=daa72c51243991dfcaf9f9137d2c573d8f7790c0
RUN pip install --no-cache-dir onnx numpy huggingface_hub
WORKDIR /build
COPY build_text_encoder.py ./
COPY models/text/eg2_en_ur_kept_ids.npy ./models/text/
RUN python build_text_encoder.py --revision ${EG2_REVISION}

# Stage 2: the service.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY server.py quality.py whisper_onnx.py text_encoder.py symptom_fusion.py ./
COPY models/ ./models/
COPY --from=text-encoder /build/models/text/embeddinggemma-2-en-ur ./models/text/embeddinggemma-2-en-ur

RUN useradd --system --uid 10001 --home /app skinsense \
    && mkdir -p /data/heatmaps \
    && chown -R skinsense /data
USER skinsense

ENV INFERENCE_PORT=5001 \
    HEATMAP_DIR=/data/heatmaps \
    INFERENCE_THREADS=4
EXPOSE 5001

# The models load in a few seconds; the start period leaves room for a slow disk.
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import json,urllib.request,sys; d=json.load(urllib.request.urlopen('http://localhost:5001/health', timeout=8)); sys.exit(0 if d.get('model_loaded') else 1)"

# One worker on purpose: each worker loads its own copy of the models.
CMD ["sh", "-c", "exec uvicorn server:app --host 0.0.0.0 --port ${INFERENCE_PORT} --workers 1 --timeout-keep-alive 75"]
