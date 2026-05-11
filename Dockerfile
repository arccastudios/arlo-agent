FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    bash curl git && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml ./
COPY src ./src

RUN pip install --no-cache-dir .

COPY templates ./templates

ENV VPS_WORKSPACE_DIR=/workspace
EXPOSE 8080

CMD ["python", "-m", "arlo_runtime"]
