# Official Python 3.12 Bookworm, pinned to its Linux amd64 image manifest.
FROM --platform=linux/amd64 python:3.12-slim-bookworm@sha256:1475c4f5b6bcb7d35e57661d6f5d7429ec4041275633c15f2b49350ac898276d

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CORPUS_CPU_MODEL_DIR=/opt/e5-model \
    TOKENIZERS_PARALLELISM=false \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OMP_NUM_THREADS=2 \
    HF_HUB_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    PORT=8080

# ONNX Runtime's Linux wheel needs libstdc++; no compiler or full application.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libstdc++6 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY deploy/query_encoder/requirements.txt /app/deploy/query_encoder/requirements.txt
RUN python -m pip install --no-cache-dir -r /app/deploy/query_encoder/requirements.txt

COPY scripts/__init__.py /app/scripts/__init__.py
COPY scripts/corpus/core.py scripts/corpus/cpu_e5.py /app/scripts/corpus/
COPY scripts/corpus/profiles/ /app/scripts/corpus/profiles/
COPY deploy/synology/evidence/source-files.json deploy/synology/evidence/id-audit.json /app/deploy/synology/evidence/

# Build-time public downloads only. The shared helper validates the canonical
# artifacts and publishes each file atomically. No model constants are copied.
RUN python -c "from scripts.corpus.core import configuration, digest; from scripts.corpus.cpu_e5 import MODEL, download_assets; cfg = configuration(MODEL); download_assets(cfg, '/opt/e5-model', tokenizer_only=False); print('baked_config_hash=' + digest(cfg))" \
    && chmod -R a=rX /opt/e5-model

COPY deploy/query_encoder/server.py deploy/query_encoder/private_http_probe.py deploy/query_encoder/fp32_reference.json /app/deploy/query_encoder/
USER 65534:65534
EXPOSE 8080
CMD ["python", "-m", "deploy.query_encoder.server"]
