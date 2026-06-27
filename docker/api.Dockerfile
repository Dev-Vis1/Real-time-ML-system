FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements/serving.txt /tmp/serving.txt
RUN pip install --upgrade pip && pip install -r /tmp/serving.txt

COPY src/serving /app/serving

EXPOSE 8000

ENV PYTHONPATH=/app

CMD ["uvicorn", "serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
