FROM python:3.13-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    BAYMAX_OLLAMA_BASE_URL=http://host.docker.internal:11434

COPY pyproject.toml README.md ./
COPY src ./src
COPY workspace/SOUL.md ./workspace/SOUL.md

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir .

EXPOSE 8000

CMD ["baymax-api", "--host", "0.0.0.0", "--port", "8000"]

