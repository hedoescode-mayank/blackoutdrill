FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml ./
COPY blackoutdrill ./blackoutdrill
COPY services ./services

RUN pip install --no-cache-dir "numpy>=1.26" "scipy>=1.11" fastapi httpx uvicorn pydantic

EXPOSE 8000 8001 8002 8003
