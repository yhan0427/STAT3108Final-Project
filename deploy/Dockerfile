FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src
WORKDIR /app
COPY deploy/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --only-binary=:all: -r /app/requirements.txt
COPY src/volrisk /app/src/volrisk
USER 10001:10001
EXPOSE 8766
CMD ["python", "-m", "volrisk.server", "--bind", "0.0.0.0", "--port", "8766", "--root", "/workspace-data"]
