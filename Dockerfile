# syntax=docker/dockerfile:1.7
# Two-stage build: install deps once, then bake the trained pipeline into the
# final image so the REST endpoint comes up ready-to-serve. For a real
# deployment the registry would live outside the image; baking it in keeps
# the academic submission fully self-contained.

FROM python:3.12-slim AS builder

WORKDIR /app
COPY mlops/requirements.txt mlops/requirements.txt
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir 'setuptools<81' \
 && pip install --no-cache-dir -r mlops/requirements.txt

FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MLFLOW_TRACKING_URI="sqlite:///mlops/artifacts/mlflow.db"

COPY --from=builder /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

COPY mlops/ mlops/
COPY test_payload.json .

# Bake the lifecycle: data prep -> 5 train runs -> 2 hyperopt families ->
# v1/v2 registry transition -> batch predict -> drift monitoring -> importance.
# After this, the production-aliased model is loadable straight from disk.
RUN bash mlops/run_all.sh

EXPOSE 5001
CMD ["mlflow", "models", "serve", \
     "-m", "models:/conveyor-anomaly-detector@production", \
     "--env-manager", "local", \
     "--host", "0.0.0.0", \
     "--port", "5001"]
