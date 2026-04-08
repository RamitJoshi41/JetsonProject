# Hall Monitor – Jetson Nano

People-counting app: dynamic color overlay + hand-gesture zoom.
**No MediaPipe. No TensorFlow. No PyTorch. Pure OpenCV.**

---

## Behaviour

| Condition | Frame tint |
|-----------|-----------|
| 0 people  | Blue overlay |
| ≥1 people | Red overlay — deeper red as count rises |

---

## Hand Gesture Zoom

Show your hand in the **bottom-right corner** of the frame:

| Gesture | Action |
|---------|--------|
| Open hand (≥3 fingers) | Zoom in |
| Fist (≤1 finger) | Zoom out |
| 2 fingers | No change |
| `+` / `-` keys | Manual zoom |

Detection uses **YCrCb skin segmentation + convex hull defects** —
runs entirely with OpenCV, no extra packages.

---

## Tech stack (all Jetson-safe)

| Component | Technology | Why it works on Jetson |
|-----------|-----------|------------------------|
| People detection | MobileNet-SSD (Caffe) via `cv2.dnn` | CUDA-accelerated, no PyTorch/TF |
| Hand detection | OpenCV skin mask + convex hull | Built into OpenCV, zero deps |
| Camera | GStreamer CSI + USB fallback | Native Jetson hardware ISP |
| Base image | `nvcr.io/nvidia/l4t-ml:r32.7.1-py3` | JetPack 4.6, OpenCV+CUDA pre-built |

**Why NOT MediaPipe:** No official aarch64 wheel for JetPack 4.x.
The `mediapipe-rpi` wheel targets 32-bit ARMv7, not Jetson's 64-bit aarch64.

---

## Requirements on host

- Jetson Nano, JetPack 4.6 (L4T r32.7.1)
- `nvidia-container-runtime` installed
- Camera: CSI (e.g. IMX219) or USB
- Display: HDMI monitor or SSH with `-X`

---

## Build & Run

```bash
# Allow X11 access
xhost +local:docker

# Build image and start
docker-compose up --build

# Or run directly
docker run --rm \
  --runtime nvidia \
  --device /dev/video0 \
  -e DISPLAY=$DISPLAY \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  --privileged \
  hall_monitor:jetson
```

---

## Manual model download (if wget fails inside Docker)

```bash
mkdir -p models

wget -O models/MobileNetSSD_deploy.prototxt \
  https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/deploy.prototxt

wget -O models/MobileNetSSD_deploy.caffemodel \
  https://github.com/nikmart/pi-object-detection/raw/master/MobileNetSSD_deploy.caffemodel
```

---

## Tuning (edit `app.py`)

| Variable | Default | Effect |
|----------|---------|--------|
| `DETECT_CONF` | 0.45 | Person confidence threshold |
| `ZOOM_MIN/MAX` | 1.0 / 4.0 | Zoom range |
| `ZOOM_STEP` | 0.07 | Zoom speed per frame |
| `SKIN_LOWER/UPPER` | YCrCb range | Adjust for your lighting |
| `HAND_MIN_AREA` | 6000 px² | Min blob size for hand |
| `OVERLAY_ALPHA` | 0.35 | Color overlay strength |
