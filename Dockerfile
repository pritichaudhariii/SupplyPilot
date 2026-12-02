FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY supplypilot ./supplypilot
RUN pip install --no-cache-dir ".[api]"

ENV SUPPLYPILOT_STATE_DIR=/data
VOLUME ["/data"]
EXPOSE 8000
CMD ["uvicorn", "supplypilot.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
