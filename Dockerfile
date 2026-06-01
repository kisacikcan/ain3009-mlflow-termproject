# syntax=docker/dockerfile:1.7
# Two stage build. The first stage installs the python dependencies. The
# second stage copies them in, runs the full pipeline once at build time
# and ends up with a model that is ready to serve. In a real deployment
# the registry would be outside the image, but baking it in here keeps
# the project self contained for the submission.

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

# Run the full pipeline at build time: data prep, 5 train runs,
# 2 hyperopt families, v1 and v2 registry, batch predict, drift and
# importance. After this, the production model can be loaded from disk.
RUN bash mlops/run_all.sh

EXPOSE 5001
CMD ["mlflow", "models", "serve", \
     "-m", "models:/lineprotect-anomaly-detector@production", \
     "--env-manager", "local", \
     "--host", "0.0.0.0", \
     "--port", "5001"]
