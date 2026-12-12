# One image: frontend + backend + BGE-M3 + Docling (linux/amd64, CPU only)
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DEFAULT_TIMEOUT=60 PIP_RETRIES=10 HF_HOME=/models/hf HF_HUB_DISABLE_TELEMETRY=1
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# CPU builds of torch are several GB smaller than the default ones
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
WORKDIR /srv
COPY requirements.txt requirements-docling.txt ./
RUN pip install -r requirements.txt -r requirements-docling.txt --extra-index-url https://download.pytorch.org/whl/cpu

# BGE-M3 stored as half-precision safetensors (1.1 GB instead of 2.3 GB)
COPY deploy/fetch_model.py deploy/
RUN python deploy/fetch_model.py /models/bge-m3

COPY app ./app
COPY frontend ./frontend
COPY deploy/warm.py deploy/
# downloads Docling's models and fails the build if extraction, OCR or embedding is broken
RUN python deploy/warm.py

ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    EMBEDDING_MODEL=/models/bge-m3 DOCLING_PYTHON=/usr/local/bin/python DOCLING_THREADS=2 \
    MAX_UPLOAD_MB=95 MAX_MEDIA_UPLOAD_MB=95 REQUIRE_PASSWORD=true CORS_ORIGINS=https://same-origin.invalid
RUN useradd --create-home app && mkdir -p /srv/storage && chown app /srv/storage
USER app
# same checks again as the real user, with downloads disabled
RUN python deploy/warm.py
EXPOSE 8080
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080", "--no-server-header"]
