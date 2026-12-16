# Playwright's image ships Chromium and its system libraries; the tag matches playwright==1.65.2
# in requirements.txt so the bundled browser build is the one that Playwright version expects.
FROM mcr.microsoft.com/playwright/python:v1.65.2-noble

# HOME=/tmp: the container runs as your host user ID (see docker-compose.yml), which has no home
# directory inside the image; Streamlit and Chromium need a writable one.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    HOME=/tmp \
    EDGAR_DATA_DIR=/app/data

WORKDIR /app

# Install dependencies first so code edits don't invalidate this cached layer.
COPY requirements.txt .
RUN python3 -m pip install -r requirements.txt

COPY . .

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=4)" || exit 1

CMD ["python3", "-m", "streamlit", "run", "app.py", \
     "--server.address=0.0.0.0", "--server.port=8501", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]
