FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
COPY src ./src
COPY backend ./backend
COPY saved_models ./saved_models
ENV MODEL_DIR=/app/saved_models LIVE_SDN_ENABLED=false
EXPOSE 8000
CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
