FROM python:3.12-slim-bookworm
ENV LANDING_DIR=/app/landing PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
COPY landing ./landing
COPY backend ./backend
COPY kaggle ./kaggle
COPY app.py ./
RUN pip install --no-cache-dir . && useradd --create-home --uid 10001 app
USER app
EXPOSE 8765
ENTRYPOINT ["uvicorn", "app:app"]
CMD ["--host", "0.0.0.0", "--port", "8765", "--no-access-log"]
