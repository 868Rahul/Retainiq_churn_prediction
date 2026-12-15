FROM python:3.13-slim
WORKDIR /app
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN sed -i 's/^xgboost==/xgboost-cpu==/' requirements.txt && pip install --no-cache-dir -r requirements.txt
COPY retainiq retainiq
COPY api api
COPY dashboard dashboard
COPY params.yaml .
CMD ["python","-m","uvicorn","api.main:app","--host","0.0.0.0"]
