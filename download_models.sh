#!/bin/bash
# Download MobileNet-SSD Caffe model if not present
set -e

PROTO="/app/models/MobileNetSSD_deploy.prototxt"
WEIGHTS="/app/models/MobileNetSSD_deploy.caffemodel"

mkdir -p /app/models

if [ ! -f "$PROTO" ]; then
    echo "[INFO] Downloading MobileNetSSD prototxt …"
    wget -q -O "$PROTO" \
      "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/deploy.prototxt"
fi

if [ ! -f "$WEIGHTS" ]; then
    echo "[INFO] Downloading MobileNetSSD caffemodel (~23 MB) …"
    wget -q -O "$WEIGHTS" \
      "https://drive.google.com/uc?export=download&id=0B3gersZ2cHIxRm5PMWRoTkdHdHc"

    # Mirror if above fails
    if [ ! -s "$WEIGHTS" ]; then
        echo "[WARN] Primary mirror failed, trying secondary …"
        wget -q -O "$WEIGHTS" \
          "https://github.com/nikmart/pi-object-detection/raw/master/MobileNetSSD_deploy.caffemodel"
    fi
fi

echo "[INFO] Models ready."
