FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY requirements.txt .
# The CPU builds of the tree models need the OpenMP runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
# Stream only the shared API block to pip. The host runs dbt and the Parquet loader.
RUN sed -n '/^# Dependencies for API/,/^# End API/p' requirements.txt \
    | python -m pip install --no-cache-dir --only-binary=:all: -r /dev/stdin \
    && python -m pip check \
    && python -c "import fastapi, uvicorn, pydantic, sqlalchemy, psycopg2, dotenv, pandas, sklearn, joblib, boto3, yaml, lightgbm, xgboost" \
    && useradd --create-home --uid 10001 service
COPY api/ api/
COPY ml/src/ ml/src/
COPY src/utils/storage.py src/utils/storage.py
USER service
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).close()"
CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
