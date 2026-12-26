FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 FASTEMBED_CACHE_PATH=/app/.models
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
COPY data/docs ./data/docs
# Download the embedding and reranker models and build the index at build time, so the container starts fast.
RUN python -m app.index \
 && python -c "from fastembed.rerank.cross_encoder import TextCrossEncoder; from app.retriever import DEFAULT_RERANKER; TextCrossEncoder(DEFAULT_RERANKER)"
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
