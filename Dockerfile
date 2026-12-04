FROM python:3.12-slim-bookworm
ENV LANDING_DIR=/app/landing PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
COPY landing ./landing
RUN pip install --no-deps . && pip install 'Pillow>=10'
RUN useradd --create-home --uid 10001 app
USER app
EXPOSE 8765
HEALTHCHECK --interval=15s --timeout=5s --start-period=10s CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/api/health', timeout=3).read()"]
ENTRYPOINT ["fakeddit", "serve-gateway"]
CMD ["--web-host", "0.0.0.0"]
