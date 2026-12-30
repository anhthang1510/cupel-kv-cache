# Cupel (v21) — Reproducible NVIDIA A100 80GB BF16 Container (Ubuntu 24.04 + CUDA 12.6)
FROM nvidia/cuda:12.6.0-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 python3.11-venv python3-pip git curl default-jre-headless \
    && rm -rf /var/lib/apt/lists/*

RUN ln -sf /usr/bin/python3.11 /usr/bin/python && ln -sf /usr/bin/python3.11 /usr/bin/python3

WORKDIR /workspace/cupel
COPY requirements-gpu.txt ./
RUN pip install --upgrade pip && pip install -r requirements-gpu.txt

COPY . .

# Verify CPU verification & integration stages during container build / healthcheck
CMD ["python", "cupel_cli.py", "--mode", "verify_all"]
