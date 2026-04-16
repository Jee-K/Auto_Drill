"""
Blackfly S - Real-Time YOLOv8 Detection Viewer
================================================
Controls:
  Q         - Quit
  D         - Toggle detection on/off
  C         - Cycle YOLO confidence threshold (0.3 / 0.5 / 0.7)
  F         - Toggle FPS overlay
  S         - Save current frame as PNG
  SPACE     - Pause / Resume
"""

import cv2
import numpy as np
import time
from ultralytics import YOLO
from datetime import datetime
import PySpin

# ─────────────────────────────────────────────
# CONFIG — edit these to match your setup
# ─────────────────────────────────────────────
MODEL_PATH      = "yolov8n.pt"      # or path to your custom .pt / .onnx
RESOLUTION      = (1280, 720)       # (width, height) — must be valid for your camera
TARGET_FPS      = 30.0
DETECT_EVERY_N  = 2                 # run YOLO every N frames (reduce CPU load)
CONF_LEVELS     = [0.3, 0.5, 0.7]  # cycled with C key
WINDOW_NAME     = "Blackfly S | YOLOv8 Detection"

# COCO class colors (BGR) — randomized per class for clarity
np.random.seed(42)
COLORS = {i: tuple(int(x) for x in np.random.randint(50, 230, 3)) for i in range(80)}


# ─────────────────────────────────────────────
# CAMERA SETUP
# ─────────────────────────────────────────────
def init_camera():
    system   = PySpin.System.GetInstance()
    cam_list = system.GetCameras()

    if cam_list.GetSize() == 0:
        cam_list.Clear()
        system.ReleaseInstance()
        raise RuntimeError("No FLIR cameras detected. Check USB connection.")

    cam = cam_list.GetByIndex(0)
    cam.Init()

    # Continuous acquisition
    cam.AcquisitionMode.SetValue(PySpin.AcquisitionMode_Continuous)

    # Pixel format
    try:
        cam.PixelFormat.SetValue(PySpin.PixelFormat_BGR8)
    except PySpin.SpinnakerException:
        cam.PixelFormat.SetValue(PySpin.PixelFormat_RGB8)
        print("[WARN] BGR8 unavailable, using RGB8 — colors may be swapped")

    # Resolution
    try:
        cam.Width.SetValue(RESOLUTION[0])
        cam.Height.SetValue(RESOLUTION[1])
    except PySpin.SpinnakerException:
        print(f"[WARN] Could not set resolution {RESOLUTION}, using camera default")

    # Frame rate
    try:
        cam.AcquisitionFrameRateEnable.SetValue(True)
        cam.AcquisitionFrameRate.SetValue(TARGET_FPS)
    except PySpin.SpinnakerException:
        print("[WARN] Could not set frame rate, using camera default")

    # Auto exposure
    try:
        cam.ExposureAuto.SetValue(PySpin.ExposureAuto_Continuous)
    except PySpin.SpinnakerException:
        pass

    cam.BeginAcquisition()
    print(f"[OK] Camera initialized: {RESOLUTION[0]}x{RESOLUTION[1]} @ {TARGET_FPS} FPS target")
    return cam, system, cam_list


def get_frame(cam):
    """Grab one frame from the camera. Returns numpy array or None."""
    try:
        image_result = cam.GetNextImage(1000)
        if image_result.IsIncomplete():
            image_result.Release()
            return None
        frame = image_result.GetNDArray().copy()
        image_result.Release()
        return frame
    except PySpin.SpinnakerException as e:
        print(f"[ERROR] Frame grab failed: {e}")
        return None


def release_camera(cam, cam_list, system):
    cam.EndAcquisition()
    cam.DeInit()
    cam_list.Clear()
    system.ReleaseInstance()
    print("[OK] Camera released")


# ─────────────────────────────────────────────
# DRAWING
# ─────────────────────────────────────────────
def draw_detections(frame, results, model_names, conf_thresh):
    """Draw bounding boxes and labels on frame."""
    boxes = results[0].boxes
    count = 0

    for box in boxes:
        conf     = float(box.conf[0])
        cls_id   = int(box.cls[0])
        cls_name = model_names[cls_id]

        if conf < conf_thresh:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        color = COLORS.get(cls_id, (0, 255, 0))

        # Box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Label background
        label     = f"{cls_name} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)

        # Label text
        cv2.putText(frame, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        count += 1

    return frame, count


def draw_hud(frame, fps, detection_on, conf_thresh, paused, det_count, show_fps):
    """Draw HUD overlay in top-left corner."""
    h, w = frame.shape[:2]
    overlay = frame.copy()

    # Semi-transparent HUD background
    cv2.rectangle(overlay, (0, 0), (280, 110), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    status_color = (0, 255, 80) if detection_on else (80, 80, 80)
    pause_color  = (0, 140, 255) if paused else (200, 200, 200)

    lines = [
        (f"STATUS: {'DETECTING' if detection_on else 'OFF'}", status_color),
        (f"CONF THRESH: {conf_thresh:.1f}  [C to cycle]",     (200, 200, 100)),
        (f"DETECTIONS: {det_count}",                           (200, 200, 200)),
        (f"{'PAUSED' if paused else 'LIVE'}",                  pause_color),
    ]
    if show_fps:
        lines.insert(0, (f"FPS: {fps:.1f}", (100, 220, 255)))

    for i, (text, color) in enumerate(lines):
        cv2.putText(frame, text, (10, 22 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)

    # Controls hint at bottom
    hint = "Q:Quit  D:Detect  C:Conf  F:FPS  S:Save  SPACE:Pause"
    cv2.putText(frame, hint, (10, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 150, 150), 1, cv2.LINE_AA)

    return frame


# ─────────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────────
def run():
    print(f"[INIT] Loading YOLO model: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)
    print("[OK] Model loaded")

    cam, system, cam_list = init_camera()

    # State
    detection_on  = True
    show_fps      = True
    paused        = False
    conf_idx      = 1                   # default 0.5
    frame_count   = 0
    det_count     = 0
    last_results  = None
    last_frame    = None

    # FPS tracking
    fps           = 0.0
    fps_timer     = time.time()
    fps_count     = 0

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, RESOLUTION[0], RESOLUTION[1])

    print("\n[RUNNING] Press Q to quit\n")

    while True:
        if not paused:
            frame = get_frame(cam)
            if frame is None:
                continue

            # Convert RGB → BGR if camera returned RGB
            if frame.shape[2] == 3:
                pass  # already BGR if PixelFormat_BGR8 succeeded
            last_frame = frame.copy()

            # FPS
            fps_count += 1
            elapsed = time.time() - fps_timer
            if elapsed >= 0.5:
                fps       = fps_count / elapsed
                fps_count = 0
                fps_timer = time.time()

            # YOLO inference (every N frames)
            conf_thresh = CONF_LEVELS[conf_idx]
            if detection_on and frame_count % DETECT_EVERY_N == 0:
                last_results = model(frame, verbose=False, conf=0.25, imgsz=640)

            frame_count += 1

        else:
            frame = last_frame.copy() if last_frame is not None else np.zeros(
                (RESOLUTION[1], RESOLUTION[0], 3), dtype=np.uint8)

        # Draw detections on a copy
        display = frame.copy()
        det_count = 0
        if detection_on and last_results is not None:
            display, det_count = draw_detections(
                display, last_results, model.names, CONF_LEVELS[conf_idx])

        # HUD
        display = draw_hud(display, fps, detection_on,
                           CONF_LEVELS[conf_idx], paused, det_count, show_fps)

        cv2.imshow(WINDOW_NAME, display)

        # ── KEY HANDLING ──
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            print("[EXIT] Quitting...")
            break

        elif key == ord('d'):
            detection_on = not detection_on
            last_results = None
            det_count    = 0
            print(f"[KEY] Detection {'ON' if detection_on else 'OFF'}")

        elif key == ord('c'):
            conf_idx = (conf_idx + 1) % len(CONF_LEVELS)
            print(f"[KEY] Confidence threshold → {CONF_LEVELS[conf_idx]:.1f}")

        elif key == ord('f'):
            show_fps = not show_fps

        elif key == ord('s'):
            ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"capture_{ts}.png"
            cv2.imwrite(filename, display)
            print(f"[SAVE] Frame saved: {filename}")

        elif key == ord(' '):
            paused = not paused
            print(f"[KEY] {'Paused' if paused else 'Resumed'}")

    # Cleanup
    release_camera(cam, cam_list, system)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run()