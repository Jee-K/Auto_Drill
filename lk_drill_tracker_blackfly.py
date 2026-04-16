"""
Blackfly S - Real-Time Lucas-Kanade Drill Tip Tracker
======================================================
Left-click the drill tip to initialize tracking.
Right-click twice to define the contact zone (two vertical lines).
The area between the two lines is the contact zone.

Controls:
  Left click  - Set / re-initialize drill tip
  Right click - Set zone line 1, then zone line 2 (alternates)
  T           - Toggle tip trail
  R           - Reset tracker
  S           - Save snapshot
  F           - Toggle FPS
  SPACE       - Pause / Resume
  Q / ESC     - Quit
"""

import cv2
import numpy as np
import time
import threading
from datetime import datetime
import serial
import PySpin

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
RESOLUTION          = None          # None = camera max (widest FoV); or (1280, 720)
TARGET_FPS          = 30.0
CONTACT_COOLDOWN_S  = 1.0
TRAIL_LENGTH        = 40

SERIAL_PORT         = "COM5"        # change to your Arduino port (e.g. "COM4" or "/dev/ttyUSB0")
BAUD_RATE           = 9600

# LK optical flow params — tuned for lower latency
LK_PARAMS = dict(
    winSize   = (15, 15),   # reduced from 21x21 for speed
    maxLevel  = 2,           # reduced from 3 for speed
    criteria  = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
)

WINDOW_NAME = "Blackfly S | LK Drill Tip Tracker"


# ─────────────────────────────────────────────
# THREADED FRAME GRABBER
# ─────────────────────────────────────────────
class FrameGrabber:
    """Grabs frames in a background thread so the main loop never blocks on I/O."""
    def __init__(self, cam):
        self.cam   = cam
        self.frame = None
        self.lock  = threading.Lock()
        self._stop = False
        threading.Thread(target=self._grab, daemon=True).start()

    def _grab(self):
        while not self._stop:
            f = get_frame(self.cam)
            if f is not None:
                with self.lock:
                    self.frame = f

    def read(self):
        with self.lock:
            return self.frame.copy() if self.frame is not None else None

    def stop(self):
        self._stop = True


# ─────────────────────────────────────────────
# CAMERA
# ─────────────────────────────────────────────
_processor = None

def init_camera():
    system   = PySpin.System.GetInstance()
    cam_list = system.GetCameras()

    if cam_list.GetSize() == 0:
        cam_list.Clear()
        system.ReleaseInstance()
        raise RuntimeError("No FLIR cameras detected. Check USB connection.")

    cam = cam_list.GetByIndex(0)
    cam.Init()
    cam.AcquisitionMode.SetValue(PySpin.AcquisitionMode_Continuous)

    try:
        cam.OffsetX.SetValue(0)
        cam.OffsetY.SetValue(0)
    except PySpin.SpinnakerException:
        pass

    try:
        if RESOLUTION is None:
            w = cam.Width.GetMax()
            h = cam.Height.GetMax()
        else:
            w, h = RESOLUTION
        cam.Width.SetValue(w)
        cam.Height.SetValue(h)
        print(f"[INFO] Resolution: {w}x{h}")
    except PySpin.SpinnakerException:
        w = cam.Width.GetValue()
        h = cam.Height.GetValue()
        print(f"[WARN] Using camera default resolution: {w}x{h}")

    try:
        cam.AcquisitionFrameRateEnable.SetValue(True)
        cam.AcquisitionFrameRate.SetValue(TARGET_FPS)
    except PySpin.SpinnakerException:
        print("[WARN] Could not set frame rate")

    try:
        cam.ExposureAuto.SetValue(PySpin.ExposureAuto_Continuous)
    except PySpin.SpinnakerException:
        pass

    try:
        fmt = cam.PixelFormat.GetCurrentEntry().GetSymbolic()
        print(f"[INFO] Pixel format: {fmt}")
    except PySpin.SpinnakerException:
        pass

    cam.BeginAcquisition()
    print(f"[OK] Camera initialized @ {TARGET_FPS} FPS target")
    return cam, system, cam_list, w, h


def get_frame(cam):
    global _processor
    try:
        image_result = cam.GetNextImage(1000)
        if image_result.IsIncomplete():
            image_result.Release()
            return None

        fmt = image_result.GetPixelFormatName()
        if fmt == "BGR8":
            frame = image_result.GetNDArray().copy()
        else:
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
def draw_contact_zone(frame, x1, x2, contact):
    if x1 is None or x2 is None:
        return
    h = frame.shape[0]
    xL, xR = min(x1, x2), max(x1, x2)
    overlay = frame.copy()
    color = (0, 0, 255) if contact else (0, 255, 255)
    cv2.rectangle(overlay, (xL, 0), (xR, h), color, -1)
    cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
    cv2.line(frame, (xL, 0), (xL, h), color, 2)
    cv2.line(frame, (xR, 0), (xR, h), color, 2)
    cv2.putText(frame, "ZONE", (xL + (xR - xL) // 2 - 20, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


def draw_tip(frame, tip, lost):
    if tip is None:
        return
    color = (0, 0, 255) if lost else (0, 80, 255)
    cv2.circle(frame, tip, 8, color, -1)
    cv2.circle(frame, tip, 10, (255, 255, 255), 2)
    label = "LOST" if lost else f"TIP {tip}"
    cv2.putText(frame, label, (tip[0] + 12, tip[1] + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


def draw_trail(frame, trail):
    pts = list(trail)
    for i in range(1, len(pts)):
        alpha = i / len(pts)
        color = (int(255 * alpha), int(100 * alpha), 50)
        cv2.line(frame, pts[i - 1], pts[i], color, 2)


def draw_contact_flash(frame, contact):
    if not contact:
        return frame
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 255), -1)
    cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
    cv2.putText(frame, "CONTACT!", (w // 2 - 90, h // 2),
                cv2.FONT_HERSHEY_DUPLEX, 1.8, (0, 0, 255), 3, cv2.LINE_AA)
    return frame


def draw_hud(frame, fps, show_fps, tip, zone_x1, zone_x2, tracking, paused, contact):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (340, 155), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    tip_str = f"({tip[0]}, {tip[1]})" if tip else "— click to set —"

    if zone_x1 is None:
        zone_str = "— R-click to set line 1 —"
    elif zone_x2 is None:
        zone_str = f"line1={zone_x1}  — R-click for line 2 —"
    else:
        xL, xR = min(zone_x1, zone_x2), max(zone_x1, zone_x2)
        zone_str = f"[{xL}, {xR}]  ({xR - xL}px wide)"

    dist_str = "—"
    if tip and zone_x1 is not None and zone_x2 is not None:
        xL, xR   = min(zone_x1, zone_x2), max(zone_x1, zone_x2)
        inside   = xL <= tip[0] <= xR
        dist     = min(abs(tip[0] - xL), abs(tip[0] - xR))
        dist_str = f"{'inside' if inside else 'outside'}  (edge {dist}px)"

    track_color = (0, 255, 80) if tracking else (0, 80, 255)
    track_label = "TRACKING" if tracking else "LOST — re-click tip"

    lines = [
        (f"TRACKER: {track_label}",  track_color),
        (f"TIP:     {tip_str}",      (0, 80, 255)),
        (f"ZONE:    {zone_str}",     (0, 255, 255)),
        (f"DIST:    {dist_str}",     (200, 200, 200)),
        (f"CONTACT: {'YES' if contact else 'NO'}",
         (0, 0, 255) if contact else (100, 100, 100)),
        (f"{'PAUSED' if paused else 'LIVE'}",
         (0, 140, 255) if paused else (0, 255, 80)),
    ]
    if show_fps:
        lines.insert(0, (f"FPS: {fps:.1f}", (100, 220, 255)))

    for i, (text, color) in enumerate(lines):
        cv2.putText(frame, text, (10, 22 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)

    hint = "L-click:Tip  R-click:Zone line 1/2  SPACE:Pause  T:Trail  R:Reset  S:Save  Q:Quit"
    cv2.putText(frame, hint, (10, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.36, (130, 130, 130), 1, cv2.LINE_AA)


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def run():
    cam, system, cam_list, cam_w, cam_h = init_camera()

    # Wait for first frame via grabber
    grabber = FrameGrabber(cam)
    frame = None
    for _ in range(30):
        frame = grabber.read()
        if frame is not None:
            break
        time.sleep(0.05)
    if frame is None:
        raise RuntimeError("Could not grab initial frame from camera.")

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 1280, 720)

    # Serial connection to Arduino
    ser = None
    try:
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
        time.sleep(2)
        print(f"[SERIAL] Connected on {SERIAL_PORT} @ {BAUD_RATE} baud")
    except serial.SerialException as e:
        print(f"[SERIAL] Could not open port: {e}  — running without motor control")

    def send_motor(on: bool):
        if ser and ser.is_open:
            ser.write(b'1' if on else b'0')

    # State
    tip          = None
    prev_gray    = None
    prev_pt      = None
    tracking     = False
    zone_x1      = None
    zone_x2      = None
    next_click   = 1
    trail        = []
    show_trail   = True
    paused       = False
    show_fps     = True
    contact      = False
    prev_contact = False
    last_contact = 0.0
    fps          = 0.0
    fps_timer    = time.time()
    fps_count    = 0

    print("\n[RUNNING] Left-click the drill tip to start tracking.")
    print("          Right-click twice to define the contact zone.\n")

    def on_mouse(event, x, y, flags, param):
        nonlocal tip, prev_gray, prev_pt, tracking, trail
        nonlocal zone_x1, zone_x2, next_click

        if event == cv2.EVENT_LBUTTONDOWN:
            gray      = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            prev_gray = gray.copy()
            prev_pt   = np.array([[x, y]], dtype=np.float32)
            tip       = (x, y)
            tracking  = True
            trail     = [tip]
            print(f"[TRACKER] Initialized at ({x}, {y})")

        elif event == cv2.EVENT_RBUTTONDOWN:
            if next_click == 1:
                zone_x1    = x
                zone_x2    = None
                next_click = 2
                print(f"[ZONE] Line 1 set at x={x}  — right-click again for line 2")
            else:
                zone_x2    = x
                next_click = 1
                xL, xR = min(zone_x1, zone_x2), max(zone_x1, zone_x2)
                print(f"[ZONE] Line 2 set at x={x}  — zone=[{xL}, {xR}] ({xR - xL}px wide)")

    cv2.setMouseCallback(WINDOW_NAME, on_mouse)

    while True:
        if not paused:
            # ── Non-blocking: always get the latest frame from the grabber ──
            new_frame = grabber.read()
            if new_frame is not None:
                frame = new_frame

            fps_count += 1
            elapsed = time.time() - fps_timer
            if elapsed >= 0.5:
                fps       = fps_count / elapsed
                fps_count = 0
                fps_timer = time.time()

            # LK tracking
            if tracking and prev_pt is not None and prev_gray is not None:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                next_pt, status, _ = cv2.calcOpticalFlowPyrLK(
                    prev_gray, gray, prev_pt, None, **LK_PARAMS)

                if status is not None and status[0][0] == 1:
                    x, y      = next_pt[0].ravel()
                    tip       = (int(x), int(y))
                    prev_pt   = next_pt
                    prev_gray = gray.copy()

                    if show_trail:
                        trail.append(tip)
                        if len(trail) > TRAIL_LENGTH:
                            trail.pop(0)

                    if zone_x1 is not None and zone_x2 is not None:
                        xL, xR  = min(zone_x1, zone_x2), max(zone_x1, zone_x2)
                        in_zone = xL <= tip[0] <= xR

                        now = time.time()
                        if in_zone and not contact:
                            if (now - last_contact) > CONTACT_COOLDOWN_S:
                                last_contact = now
                                ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                                print(f"[CONTACT] tip={tip}  zone=[{xL},{xR}]  t={ts}")
                        contact = in_zone
                    else:
                        contact = False

                    if contact and not prev_contact:
                        send_motor(True)
                        print("[MOTOR] ON")
                    elif not contact and prev_contact:
                        send_motor(False)
                        print("[MOTOR] OFF")
                    prev_contact = contact

                else:
                    tracking = False
                    contact  = False
                    print("[TRACKER] Lost — left-click tip to re-initialize")

        # Draw
        display = frame.copy() if frame is not None else np.zeros(
            (cam_h, cam_w, 3), dtype=np.uint8)

        if show_trail and len(trail) > 1:
            draw_trail(display, trail)

        draw_contact_zone(display, zone_x1, zone_x2, contact)
        draw_tip(display, tip, not tracking)
        display = draw_contact_flash(display, contact)
        draw_hud(display, fps, show_fps, tip, zone_x1, zone_x2, tracking, paused, contact)

        cv2.imshow(WINDOW_NAME, display)

        key = cv2.waitKey(1) & 0xFF

        if key in (ord('q'), 27):
            print("[EXIT] Quitting...")
            break

        elif key == ord(' '):
            paused = not paused
            print(f"[KEY] {'Paused' if paused else 'Resumed'}")

        elif key == ord('r'):
            tip        = None
            prev_pt    = None
            prev_gray  = None
            tracking   = False
            trail      = []
            contact    = False
            zone_x1    = None
            zone_x2    = None
            next_click = 1
            print("[KEY] Reset — left-click to re-initialize tip")

        elif key == ord('t'):
            show_trail = not show_trail
            trail      = []
            print(f"[KEY] Trail {'ON' if show_trail else 'OFF'}")

        elif key == ord('s'):
            fname = f"lk_capture_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            cv2.imwrite(fname, display)
            print(f"[SAVE] {fname}")

        elif key == ord('f'):
            show_fps = not show_fps

    grabber.stop()
    release_camera(cam, cam_list, system)
    if ser and ser.is_open:
        send_motor(False)
        ser.close()
        print("[SERIAL] Port closed")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run()