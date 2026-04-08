# ─────────────────────────────────────────────────────────────────────────────
# Hall Monitor – Jetson Nano Docker Image
#
# Base: nvcr.io/nvidia/l4t-ml:r32.7.1-py3
#   JetPack 4.6  (L4T r32.7.1), Python 3.6
#   OpenCV 4.5 with CUDA + GStreamer — pre-built by NVIDIA
#   TensorRT, cuDNN — pre-installed
#
# NO MediaPipe (no aarch64 wheel for JetPack 4.x)
# NO TensorFlow / PyTorch needed
# Hand gesture → pure OpenCV (skin seg + convex hull defects)
# ─────────────────────────────────────────────────────────────────────────────

FROM nvcr.io/nvidia/l4t-ml:r32.7.1-py3

LABEL description="Hall Monitor: people detection + gesture zoom, Jetson Nano"

ENV DEBIAN_FRONTEND=noninteractive
ENV DISPLAY=:0

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-pip \
    python3-dev \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgl1-mesa-glx \
    v4l-utils \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Only numpy needed — OpenCV already present in base image
RUN pip3 install --no-cache-dir numpy

WORKDIR /app
COPY app.py          /app/app.py
COPY models/         /app/models/
COPY scripts/        /app/scripts/

RUN chmod +x /app/scripts/download_models.sh
RUN /app/scripts/download_models.sh

CMD ["python3", "/app/app.py"]
