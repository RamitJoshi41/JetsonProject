#!/usr/bin/env python3
"""
Hall Monitor - Jetson Nano
- People detection : MobileNet-SSD via OpenCV DNN (CUDA)
- Hand gesture zoom: OpenCV skin-color segmentation + convex hull defects
  Open hand (>=3 fingers visible) → zoom in
  Fist      (<=1 finger  visible) → zoom out
- Color overlay: red (people present) / blue (empty hall)

NO MediaPipe. NO TensorFlow. NO PyTorch.
Pure OpenCV — already CUDA-built on Jetson JetPack 4.6.
"""

import cv2
import numpy as np
import time
import os
import math

# ── Model paths ────────────────────────────────────────────────────────────────
MODEL_DIR = "/app/models"
PROTO     = os.path.join(MODEL_DIR, "MobileNetSSD_deploy.prototxt")
WEIGHTS   = os.path.join(MODEL_DIR, "MobileNetSSD_deploy.caffemodel")

PERSON_IDX = 15   # MobileNet-SSD label index for "person"

# ── Config ─────────────────────────────────────────────────────────────────────
DETECT_CONF   = 0.45
FRAME_W       = 640
FRAME_H       = 480
ZOOM_MIN      = 1.0
ZOOM_MAX      = 4.0
ZOOM_STEP     = 0.07      # per-frame delta while gesture is held
OVERLAY_ALPHA = 0.35

# Hand ROI: bottom-right quadrant
# User shows hand here → avoids false positives from detected people
HAND_ROI_X = FRAME_W // 2
HAND_ROI_Y = FRAME_H // 2

# YCrCb skin color range (works under typical indoor lighting)
SKIN_LOWER = np.array([0,   133, 77],  dtype=np.uint8)
SKIN_UPPER = np.array([255, 173, 127], dtype=np.uint8)

HAND_MIN_AREA = 6000   # px² — ignore smaller blobs


# ══════════════════════════════════════════════════════════════════════════════
# People detection
# ══════════════════════════════════════════════════════════════════════════════

def load_model():
    net = cv2.dnn.readNetFromCaffe(PROTO, WEIGHTS)
    try:
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
        print("[INFO] CUDA backend active")
    except Exception:
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        print("[INFO] CPU backend active")
    return net


def detect_people(net, frame):
    blob = cv2.dnn.blobFromImage(
        cv2.resize(frame, (300, 300)), 0.007843, (300, 300), 127.5
    )
    net.setInput(blob)
    det = net.forward()
    h, w = frame.shape[:2]
    count, boxes = 0, []
    for i in range(det.shape[2]):
        conf  = float(det[0, 0, i, 2])
        label = int(det[0, 0, i, 1])
        if conf > DETECT_CONF and label == PERSON_IDX:
            box = (det[0, 0, i, 3:7] * np.array([w, h, w, h])).astype(int)
            boxes.append((*box, conf))
            count += 1
    return count, boxes


# ══════════════════════════════════════════════════════════════════════════════
# Hand gesture — pure OpenCV, zero extra deps
# ══════════════════════════════════════════════════════════════════════════════

def skin_mask(roi):
    """YCrCb skin segmentation + morphological cleanup."""
    ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
    mask  = cv2.inRange(ycrcb, SKIN_LOWER, SKIN_UPPER)
    k     = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask  = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k, iterations=2)
    mask  = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=3)
    return mask


def count_fingers(contour):
    """
    Count extended fingers via convex hull defects.
    Each deep valley between hull points = one finger gap.
    Returns integer 0-5.
    """
    hull = cv2.convexHull(contour, returnPoints=False)
    if hull is None or len(hull) < 3:
        return 0
    try:
        defects = cv2.convexityDefects(contour, hull)
    except cv2.error:
        return 0
    if defects is None:
        return 0

    gaps = 0
    for i in range(defects.shape[0]):
        s, e, f, d = defects[i, 0]
        start = tuple(contour[s][0])
        end   = tuple(contour[e][0])
        far   = tuple(contour[f][0])

        # Angle at valley via law of cosines
        a = math.dist(start, end)
        b = math.dist(far, start)
        c = math.dist(far, end)
        denom = 2 * b * c
        if denom == 0:
            continue
        cos_val = max(-1.0, min(1.0, (b**2 + c**2 - a**2) / denom))
        angle   = math.acos(cos_val)

        # Sharp angle + deep defect = real finger gap
        if angle <= math.radians(90) and d > 10000:
            gaps += 1

    # gaps between N fingers = N-1  →  fingers = gaps + 1, capped at 5
    return min(gaps + 1, 5)


def detect_hand_gesture(frame):
    """
    Analyses bottom-right ROI for a hand.
    Returns (finger_count | None, annotated_roi_patch).
    """
    roi  = frame[HAND_ROI_Y:, HAND_ROI_X:].copy()
    mask = skin_mask(roi)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, roi

    hand = max(contours, key=cv2.contourArea)
    if cv2.contourArea(hand) < HAND_MIN_AREA:
        return None, roi

    # Draw hand outline and hull on ROI for visual feedback
    cv2.drawContours(roi, [hand], -1, (0, 200, 255), 2)
    hull_pts = cv2.convexHull(hand)
    cv2.drawContours(roi, [hull_pts], -1, (255, 100, 0), 2)

    fingers = count_fingers(hand)
    return fingers, roi


# ══════════════════════════════════════════════════════════════════════════════
# Zoom
# ══════════════════════════════════════════════════════════════════════════════

def apply_zoom(frame, zoom):
    if zoom <= 1.0:
        return frame
    h, w   = frame.shape[:2]
    cw, ch = int(w / zoom), int(h / zoom)
    x1     = max(w // 2 - cw // 2, 0)
    y1     = max(h // 2 - ch // 2, 0)
    return cv2.resize(frame[y1:y1+ch, x1:x1+cw], (w, h))


# ══════════════════════════════════════════════════════════════════════════════
# Color overlay
# ══════════════════════════════════════════════════════════════════════════════

def color_overlay(frame, count):
    overlay = frame.copy()
    if count == 0:
        # Blue tint — empty hall
        overlay[:, :, 0] = np.clip(overlay[:, :, 0].astype(np.int16) + 90, 0, 255)
    else:
        # Red tint — deeper as count rises
        s = min(count * 35, 130)
        overlay[:, :, 2] = np.clip(overlay[:, :, 2].astype(np.int16) + s, 0, 255)
    return cv2.addWeighted(overlay, OVERLAY_ALPHA, frame, 1 - OVERLAY_ALPHA, 0)


# ══════════════════════════════════════════════════════════════════════════════
# HUD
# ══════════════════════════════════════════════════════════════════════════════

def draw_hud(frame, count, zoom, fps, gesture_label):
    h, w = frame.shape[:2]
    # Top bar
    cv2.rectangle(frame, (0, 0), (w, 52), (0, 0, 0), -1)
    cv2.putText(frame, f"People: {count}",   (10,  36), cv2.FONT_HERSHEY_SIMPLEX, 1.0,  (255,255,255), 2)
    cv2.putText(frame, f"Zoom: {zoom:.1f}x", (230, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0,255,180),   2)
    cv2.putText(frame, f"FPS: {fps:4.1f}",   (430, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8,  (180,180,180), 2)

    # Hand ROI border + label
    cv2.rectangle(frame, (HAND_ROI_X, HAND_ROI_Y), (w-1, h-1), (0, 200, 255), 1)
    cv2.putText(frame, "HAND ROI", (HAND_ROI_X + 4, HAND_ROI_Y + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)

    # Gesture label at bottom
    if gesture_label:
        cv2.putText(frame, gesture_label, (10, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("[INFO] Loading MobileNet-SSD …")
    net = load_model()

    # Jetson CSI camera first, USB fallback
    gst = (
        "nvarguscamerasrc ! "
        "video/x-raw(memory:NVMM),width=640,height=480,format=NV12,framerate=30/1 ! "
        "nvvidconv ! video/x-raw,format=BGRx ! "
        "videoconvert ! video/x-raw,format=BGR ! appsink drop=1"
    )
    cap = cv2.VideoCapture(gst, cv2.CAP_GSTREAMER)
    if not cap.isOpened():
        print("[WARN] CSI pipeline failed → trying /dev/video0")
        cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
    assert cap.isOpened(), "[ERR] Cannot open any camera"

    zoom      = 1.0
    prev_time = time.time()

    print("[INFO] Running. Keys: Q=quit  +/- manual zoom")
    print("[INFO] OPEN HAND in bottom-right corner → zoom in")
    print("[INFO] FIST      in bottom-right corner → zoom out")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERR] Frame grab failed"); break

        # ── People ────────────────────────────────────────────────────────────
        person_count, boxes = detect_people(net, frame)

        # ── Hand gesture ──────────────────────────────────────────────────────
        fingers, hand_roi_vis = detect_hand_gesture(frame)
        gesture_label = None

        if fingers is not None:
            if fingers >= 3:
                zoom          = min(zoom + ZOOM_STEP, ZOOM_MAX)
                gesture_label = f"OPEN HAND ({fingers} fingers) → ZOOM IN"
            elif fingers <= 1:
                zoom          = max(zoom - ZOOM_STEP, ZOOM_MIN)
                gesture_label = f"FIST ({fingers} fingers) → ZOOM OUT"
            else:
                gesture_label = f"{fingers} fingers — hold gesture"

        # Paste annotated ROI back into frame
        frame[HAND_ROI_Y:, HAND_ROI_X:] = hand_roi_vis

        # ── Zoom then overlay ─────────────────────────────────────────────────
        frame = apply_zoom(frame, zoom)
        frame = color_overlay(frame, person_count)

        # ── Person bounding boxes ─────────────────────────────────────────────
        for (x1, y1, x2, y2, conf) in boxes:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"P {conf:.2f}", (x1, max(y1 - 5, 0)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)

        # ── FPS & HUD ─────────────────────────────────────────────────────────
        now       = time.time()
        fps       = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now

        draw_hud(frame, person_count, zoom, fps, gesture_label)
        cv2.imshow("Hall Monitor", frame)

        key = cv2.waitKey(1) & 0xFF
        if   key == ord('q'):              break
        elif key in (ord('+'), ord('=')):  zoom = min(zoom + 0.2, ZOOM_MAX)
        elif key in (ord('-'), ord('_')):  zoom = max(zoom - 0.2, ZOOM_MIN)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
