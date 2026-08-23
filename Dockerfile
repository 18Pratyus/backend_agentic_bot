# Playwright's own image, not a plain python one: it already ships Chromium
# plus every OS library Chromium needs, matching our playwright==1.62.0 pin
# exactly. Hand-installing those ~50 libs on python:3.11-slim is the
# alternative and it's not worth it.
FROM mcr.microsoft.com/playwright/python:v1.62.0-noble

# Single stage on purpose. A builder stage would save nothing here — both
# stages share this same base image, --no-cache-dir already prevents cache
# bloat, and the wheels are prebuilt so no toolchain gets discarded. What it
# DID cost was real: every package existed twice on disk mid-build, which is
# what filled the VM's OS disk.

# opencv-python (non-headless, pulled in transitively — see requirements.txt)
# needs libGL at import time; the playwright image doesn't include it since
# Chromium itself doesn't need it.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .

# torch and torchvision come from PyTorch's CPU-only index BEFORE the rest of
# requirements.txt. From PyPI, `pip install torch` means the CUDA build: ~5GB
# of bundled NVIDIA libraries (libtorch_cuda.so and friends) that a VM with no
# GPU can never execute. The CPU wheels are a fraction of that and are what
# actually runs here. Installing them first means pip sees the pins already
# satisfied when ultralytics/easyocr ask for torch on the next line.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        torch==2.13.0 torchvision==0.28.0

RUN pip install --no-cache-dir -r requirements.txt

# Set explicitly rather than inheriting whatever the base image uses, so the
# install below and the browser server at runtime resolve the same directory
# by construction. mcp_client/config.py forwards this variable into the
# browser server's subprocess, which otherwise would not see it at all.
ENV PLAYWRIGHT_BROWSERS_PATH=/ms-playwright

# Downloading here binds the browser to the exact playwright build that will
# launch it. --with-deps is unnecessary: the base image already carries every
# OS library Chromium links against, which is why we chose it.
RUN playwright install chromium

COPY . .

WORKDIR /app/host-app
EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
