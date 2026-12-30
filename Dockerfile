FROM python:3.13-slim-bookworm

# shared libraries needed by OpenCV (local OCR fallback)
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MODEL_DIR=/opt/models

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# download the embedding model at build time, so that running needs no download
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5', cache_dir='/opt/models')"

COPY . .

ENTRYPOINT ["python", "run.py"]
CMD ["eval", "--labels", "labels/", "--output", "metrics.json"]
