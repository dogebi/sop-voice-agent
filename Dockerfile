FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml README.md ./
COPY app ./app
COPY web ./web
COPY agents ./agents
COPY sop ./sop

RUN pip install --no-cache-dir .

EXPOSE 8000

# One worker: call state is in process memory (see README, "설계 결정과 한계").
CMD ["uvicorn", "app.server:app", "--host", "0.0.0.0", "--port", "8000"]
