#!/usr/bin/env python3
"""Low-latency live camera viewer for the arm's USB webcam.

Latency fixes applied:
  * MJPEG at 640x480 (compressed on the camera, light on USB 2.0)
  * Background thread that always keeps only the NEWEST frame (no stale buffer)
  * Camera's dynamic frame rate disabled so low light can't drop the FPS

Usage:
  python3 live_view.py                 # show window, press q or Esc to quit
  python3 live_view.py --device 0 --width 640 --height 480
  python3 live_view.py --test 90       # no window: grab 90 frames and print stats
"""
import argparse
import subprocess
import threading
import time

import cv2


class LatestFrameCamera:
    """Reads the camera in a background thread and keeps only the latest frame."""

    def __init__(self, device=0, width=640, height=480, fps=30):
        self.device = device
        self.cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open /dev/video{device}")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        # Note: don't set CAP_PROP_BUFFERSIZE=1 here. With a single driver buffer the
        # camera drops every other frame (30 -> 15 fps). The reader thread below already
        # guarantees we only ever use the newest frame.
        self._set_ctrl("exposure_dynamic_framerate", 0)

        self._lock = threading.Lock()
        self._frame = None
        self._frame_time = 0.0
        self._frame_id = 0
        self._running = True
        self.capture_fps = 0.0
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _set_ctrl(self, name, value):
        # Silently ignored on cameras that don't have this control.
        subprocess.run(["v4l2-ctl", "-d", f"/dev/video{self.device}", "-c", f"{name}={value}"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def _reader(self):
        count, t0 = 0, time.time()
        while self._running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            now = time.time()
            with self._lock:
                self._frame, self._frame_time = frame, now
                self._frame_id += 1
            count += 1
            if now - t0 >= 1.0:
                self.capture_fps = count / (now - t0)
                count, t0 = 0, now

    def read(self):
        """Return (frame_id, frame, age_seconds). frame is None until the first frame arrives."""
        with self._lock:
            if self._frame is None:
                return 0, None, 0.0
            return self._frame_id, self._frame.copy(), time.time() - self._frame_time

    def release(self):
        self._running = False
        self._thread.join(timeout=1)
        self.cap.release()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--test", type=int, metavar="N", help="headless: read N frames, print stats, exit")
    args = ap.parse_args()

    cam = LatestFrameCamera(args.device, args.width, args.height)
    try:
        if args.test:
            last_id, got, ages, t0 = 0, 0, [], time.time()
            while got < args.test and time.time() - t0 < 30:
                fid, frame, age = cam.read()
                if frame is not None and fid != last_id:
                    last_id, got = fid, got + 1
                    ages.append(age)
                time.sleep(0.002)
            print(f"frames={got} size={frame.shape[1]}x{frame.shape[0]} capture_fps={cam.capture_fps:.1f} "
                  f"avg_frame_age={1000 * sum(ages) / len(ages):.1f}ms")
            return

        win = "Arm camera (q to quit)"
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
        shown, disp_fps, t0 = 0, 0.0, time.time()
        last_id = 0
        while True:
            fid, frame, age = cam.read()
            if frame is not None and fid != last_id:
                last_id = fid
                shown += 1
                if time.time() - t0 >= 1.0:
                    disp_fps, shown, t0 = shown / (time.time() - t0), 0, time.time()
                text = f"camera {cam.capture_fps:4.1f} fps | display {disp_fps:4.1f} fps | frame age {age * 1000:3.0f} ms"
                cv2.putText(frame, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
                cv2.putText(frame, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)
                cv2.imshow(win, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
