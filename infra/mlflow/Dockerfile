# infra/mlflow/Dockerfile → image for the MLflow tracking server (mlflow-init uses it too)

FROM python:3.12-slim
# → start from a small official Python 3.12 image

RUN pip install --no-cache-dir "mlflow[auth]==3.18.0" boto3==1.44.19
# → install MLflow with its login system ("[auth]"), same version as requirements.txt,
#   and boto3, which MLflow needs to write to MinIO

COPY basic_auth.ini /etc/mlflow/basic_auth.ini
# → copy the login settings (no passwords inside) into the image
ENV MLFLOW_AUTH_CONFIG_PATH=/etc/mlflow/basic_auth.ini
# → tell MLflow where those login settings are

RUN mkdir -p /mlflow
# → folder where the SQLite databases will live (mounted as a volume in docker-compose)

EXPOSE 5000
# → documents that the server listens on port 5000 (the real command is in docker-compose.yml)
