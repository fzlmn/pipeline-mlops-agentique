# infra/trigger/Dockerfile → image of the CI/CD trigger (MinIO upload event → GitHub Actions)
FROM python:3.12-slim
# → small official Python image; relay.py only uses the standard library, nothing to install
WORKDIR /app
COPY relay.py .
USER nobody
# → no need for root to forward an event
EXPOSE 8080
CMD ["python", "-u", "relay.py"]
# → -u: print the log lines immediately (docker compose logs trigger)
