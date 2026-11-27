# Buffy search API. The index is built *before* `docker build` (python -m pipeline.build)
# and baked in, together with the int8 model, so the container never touches the network.
FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf
WORKDIR /app
COPY requirements-service.txt .
RUN pip install -r requirements-service.txt

# Download only the two model files the service uses (~340 MB), not the whole repo.
FROM base AS model
COPY pipeline/__init__.py pipeline/config.py pipeline/
RUN python -c "from huggingface_hub import hf_hub_download as d; from pipeline.config import MODEL as m; \
[d(m['hf_id'], f) for f in (m['onnx_file'], 'tokenizer.json')]"

FROM base
ARG GIT_SHA=dev
COPY --from=model /opt/hf /opt/hf
COPY pipeline/ pipeline/
COPY service/ service/
COPY data/index/ data/index/
RUN useradd --system --uid 10001 buffy && chown -R buffy /app
USER buffy
ENV HF_HUB_OFFLINE=1 INDEX_DIR=/app/data/index EMBED_THREADS=2 GIT_SHA=${GIT_SHA}
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"
CMD ["uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-server-header"]
