"""
Blackfly S - Real-Time YOLOv8-World Detection Viewer
=====================================================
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
import os
import urllib.request

# ─────────────────────────────────────────────
# CONFIG — edit these to match your setup
# ─────────────────────────────────────────────
MODEL_PATH      = "yolov8s-worldv2.pt"
MODEL_URL       = ""  # optional fallback URL if file is missing
MODEL_PROMPT    = "chair, blue robotic end effector with drill bit, wood panel"
MODEL_CLASSES   = [c.strip() for c in MODEL_PROMPT.split(",") if c.strip()]
RESOLUTION      = None          # None = use camera max (widest FoV); or set e.g. (1280, 720)
TARGET_FPS      = 30.0
DETECT_EVERY_N  = 3             # run YOLO every N frames (increase to reduce latency)
INFER_SIZE      = 320           # YOLO inference resolution — lower = faster (try 320 or 416)
CONF_LEVELS     = [0.3, 0.5, 0.7]
WINDOW_NAME     = "Blackfly S | YOLOv8-World Detection"

np.random.seed(42)
COLORS = {}  # populated after model load


def download_model(url, local_path=None):
    if local_path is None:
        local_path = os.path.basename(url)
    if os.path.exists(local_path):
        print(f"[OK] Model already present: {local_path}")
        return local_path
    print(f"[INIT] Downloading model from {url} ...")
    urllib.request.urlretrieve(url, local_path)
    print(f"[OK] Download complete: {local_path}")
    return local_path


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

    # Reset offsets first to avoid out-of-bounds when changing resolution
    try:
        cam.OffsetX.SetValue(0)
        cam.OffsetY.SetValue(0)
    except PySpin.SpinnakerException:
        pass

    # Resolution — use max sensor size for widest FoV, or override with RESOLUTION
    try:
        if RESOLUTION is None:
            w = cam.Width.GetMax()
            h = cam.Height.GetMax()
        else:
            w, h = RESOLUTION
        cam.Width.SetValue(w)
        cam.Height.SetValue(h)
        print(f"[INFO] Resolution set to {w}x{h}")
    except PySpin.SpinnakerException:
        w = cam.Width.GetValue()
        h = cam.Height.GetValue()
        print(f"[WARN] Could not set resolution, using camera default {w}x{h}")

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

    # FIX: Do NOT set PixelFormat — stream in native format and convert in get_frame()
    try:
        fmt = cam.PixelFormat.GetCurrentEntry().GetSymbolic()
        print(f"[INFO] Camera pixel format: {fmt}")
    except PySpin.SpinnakerException:
        pass

    cam.BeginAcquisition()
    print(f"[OK] Camera initialized: {w}x{h} @ {TARGET_FPS} FPS target")
    return cam, system, cam_list


_processor = None  # ImageProcessor instance (created once, reused)

def get_frame(cam):
    """Grab one frame, return BGR numpy array or None."""
    global _processor
    try:
        image_result = cam.GetNextImage(1000)
        if image_result.IsIncomplete():
            image_result.Release()
            return None

        fmt = image_result.GetPixelFormatName()
        if fmt == "BGR8":
            # Camera already BGR8 — grab directly, no conversion needed
            frame = image_result.GetNDArray().copy()
        else:
            # Use ImageProcessor for Bayer, Mono, YUV, etc.
            if _processor is None:
                _processor = PySpin.ImageProcessor()
                _processor.SetColorProcessing(
                    PySpin.SPINNAKER_COLOR_PROCESSING_ALGORITHM_HQ_LINEAR)
            converted = _processor.Convert(image_result, PySpin.PixelFormat_BGR8)
            frame = converted.GetNDArray().copy()

        image_result.Release()
        return frame
    except PySpin.SpinnakerException as e:
        print(f"[ERROR] Frame grab failed: {e}")
        return None


def release_camera(cam, cam_list, system):
    try:
        cam.EndAcquisition()
    except PySpin.SpinnakerException:
        pass
    cam.DeInit()
    cam_list.Clear()
    system.ReleaseInstance()
    print("[OK] Camera released")


# ─────────────────────────────────────────────
# DRAWING
# ─────────────────────────────────────────────
def draw_detections(frame, results, model_names, conf_thresh):
    h, w = frame.shape[:2]
    boxes = results[0].boxes
    count = 0

    # Results came from a square INFER_SIZE crop — scale coords back to display frame
    infer_h, infer_w = results[0].orig_shape
    sx = w / infer_w
    sy = h / infer_h

    for box in boxes:
        conf     = float(box.conf[0])
        cls_id   = int(box.cls[0])
        cls_name = model_names[cls_id]

        if conf < conf_thresh:
            continue

        x1, y1, x2, y2 = box.xyxy[0].tolist()
        x1, x2 = int(x1 * sx), int(x2 * sx)
        y1, y2 = int(y1 * sy), int(y2 * sy)
        color = COLORS.get(cls_id, (0, 255, 0))

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        label = f"{cls_name} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
        cv2.putText(frame, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        count += 1

    return frame, count


def draw_hud(frame, fps, detection_on, conf_thresh, paused, det_count, show_fps):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (300, 130), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    status_color = (0, 255, 80) if detection_on else (80, 80, 80)
    pause_color  = (0, 140, 255) if paused else (200, 200, 200)

    lines = [
        (f"STATUS: {'DETECTING' if detection_on else 'OFF'}", status_color),
        (f"CLASSES: {', '.join(MODEL_CLASSES)}",              (180, 180, 255)),
        (f"CONF THRESH: {conf_thresh:.1f}  [C to cycle]",     (200, 200, 100)),
        (f"DETECTIONS: {det_count}",                           (200, 200, 200)),
        (f"{'PAUSED' if paused else 'LIVE'}",                  pause_color),
    ]
    if show_fps:
        lines.insert(0, (f"FPS: {fps:.1f}", (100, 220, 255)))

    for i, (text, color) in enumerate(lines):
        cv2.putText(frame, text, (10, 22 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 1, cv2.LINE_AA)

    hint = "Q:Quit  D:Detect  C:Conf  F:FPS  S:Save  SPACE:Pause"
    cv2.putText(frame, hint, (10, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 150, 150), 1, cv2.LINE_AA)

    return frame


# ─────────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────────
def run():
    weights_path = MODEL_PATH
    if MODEL_PATH.startswith("http://") or MODEL_PATH.startswith("https://"):
        weights_path = download_model(MODEL_PATH)
    elif MODEL_URL and not os.path.exists(MODEL_PATH):
        weights_path = download_model(MODEL_URL, MODEL_PATH)

    print(f"[INIT] Loading YOLO model: {weights_path}")
    model = YOLO(weights_path)
    print("[OK] Model loaded")

    # Set open-vocab classes — requires CLIP (needs git in PATH to install)
    if MODEL_CLASSES:
        print(f"[INIT] Setting YOLO-world classes: {MODEL_CLASSES}")
        try:
            model.set_classes(MODEL_CLASSES)
            print("[OK] Classes set")
        except Exception as e:
            err = str(e).lower()
            if "clip" in err or "git" in err or "cannot find" in err:
                print("[WARN] CLIP not installed — open-vocab class setting skipped.")
                print("[WARN] To fix: install Git for Windows, add to PATH, then run:")
                print("[WARN]   pip install git+https://github.com/ultralytics/CLIP.git")
                print("[WARN] Falling back to default model classes.")
            else:
                raise

    global COLORS
    num_classes = len(model.names)
    COLORS = {i: tuple(int(x) for x in np.random.randint(50, 230, 3)) for i in range(num_classes)}

    cam, system, cam_list = init_camera()

    detection_on  = True
    show_fps      = True
    paused        = False
    conf_idx      = 1
    frame_count   = 0
    det_count     = 0
    last_results  = None
    last_frame    = None

    fps       = 0.0
    fps_timer = time.time()
    fps_count = 0

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 1280, 720)  # display window size (not capture resolution)
    print("\n[RUNNING] Press Q to quit\n")

    while True:
        if not paused:
            frame = get_frame(cam)
            if frame is None:
                continue

            last_frame = frame.copy()

            fps_count += 1
            elapsed = time.time() - fps_timer
            if elapsed >= 0.5:
                fps       = fps_count / elapsed
                fps_count = 0
                fps_timer = time.time()

            conf_thresh = CONF_LEVELS[conf_idx]
            if detection_on and frame_count % DETECT_EVERY_N == 0:
                # Downscale for inference only — display stays full resolution
                infer_frame = cv2.resize(frame, (INFER_SIZE, INFER_SIZE))
                last_results = model(infer_frame, verbose=False, conf=conf_thresh, imgsz=INFER_SIZE)

            frame_count += 1

        else:
            frame = last_frame.copy() if last_frame is not None else np.zeros(
                (720, 1280, 3), dtype=np.uint8)

        display   = frame.copy()
        det_count = 0
        if detection_on and last_results is not None:
            display, det_count = draw_detections(
                display, last_results, model.names, CONF_LEVELS[conf_idx])

        display = draw_hud(display, fps, detection_on,
                           CONF_LEVELS[conf_idx], paused, det_count, show_fps)

        cv2.imshow(WINDOW_NAME, display)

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
            conf_idx     = (conf_idx + 1) % len(CONF_LEVELS)
            last_results = None
            print(f"[KEY] Confidence threshold -> {CONF_LEVELS[conf_idx]:.1f}")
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

    release_camera(cam, cam_list, system)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run()