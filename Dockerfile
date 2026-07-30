FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

COPY requirements.txt pyproject.toml .
RUN pip install --no-cache-dir -r requirements.txt && pip install --no-cache-dir .

COPY app.py .
COPY src ./src
COPY artifacts ./artifacts

EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
