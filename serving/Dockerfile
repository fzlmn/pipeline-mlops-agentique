# serving/Dockerfile → image of the model API. Agent Release builds it with one model version
# copied into model/ next to this file (it does that in a temporary folder, not here).

FROM python:3.12-slim
# → small official Python image, same Python version as the project

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# → installed first: this layer is cached, so a new model version only rebuilds the layers below

RUN useradd --create-home api
# → a normal user: the API does not need to run as root

COPY app.py .
COPY model/ /model/
# → the model downloaded from MLflow by Agent Release

ARG MODEL_NAME=unknown
ARG MODEL_VERSION=unknown
ENV MODEL_NAME=${MODEL_NAME} MODEL_VERSION=${MODEL_VERSION} \
    MLFLOW_DISABLE_AGENT_HINT=1 MLFLOW_DISABLE_TELEMETRY=true DO_NOT_TRACK=true
# → which model this image serves (shown by / and /health); no usage data sent to MLflow

USER api
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
# → start the API on port 8000 inside the container
