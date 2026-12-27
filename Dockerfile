# Untested: no Docker on the machine this was written on. See README "Limitations".
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GDQA_DATA_DIR=/app/data \
    GDQA_LOG_DIR=/app/logs

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY grounded_qa ./grounded_qa
RUN pip install --no-cache-dir ".[claude,bedrock]" \
    && useradd --create-home --uid 10001 app \
    && mkdir -p /app/data /app/logs \
    && chown -R app:app /app/data /app/logs
USER app

EXPOSE 8000
VOLUME ["/app/data", "/app/logs"]
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["python", "-m", "grounded_qa", "--host", "0.0.0.0", "--port", "8000"]
