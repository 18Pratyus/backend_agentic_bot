# Playwright's own image, not a plain python one: it already ships Chromium
# plus every OS library Chromium needs, matching our playwright==1.62.0 pin
# exactly. Hand-installing those ~50 libs on python:3.11-slim is the
# alternative and it's not worth it.
FROM mcr.microsoft.com/playwright/python:v1.62.0-noble AS builder

WORKDIR /app
COPY requirements.txt .
# --prefix, not a venv: copying /install into the runtime stage below is a
# straight directory copy since both stages share the same base image (same
# glibc/Python build), so nothing needs re-linking.
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt


FROM mcr.microsoft.com/playwright/python:v1.62.0-noble

# opencv-python (non-headless, pulled in transitively — see requirements.txt)
# needs libGL at import time; the playwright image doesn't include it since
# Chromium itself doesn't need it.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /install /usr/local
WORKDIR /app
COPY . .

WORKDIR /app/host-app
EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
