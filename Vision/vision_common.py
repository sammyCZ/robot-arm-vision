"""Shared helpers for the overhead-camera vision code.

World frame = arm frame (mm): origin at the centre of the arm base on the mat,
+X right, +Y away from the arm, +Z up -- exactly the calibration graph's axes.
"""
import json
import math
import os
import queue
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(HERE, "vision_config.json")
INTRINSICS_PATH = os.path.join(HERE, "camera_intrinsics.json")


# --------------------------------------------------------------------------- config
def load_config(path=CONFIG_PATH):
    with open(path) as f:
        return json.load(f)


def save_config(cfg, path=CONFIG_PATH):
    text = json.dumps(cfg, indent=2)
    # keep plain number lists like [100, 120, 50] on one line
    text = re.sub(r"\[\s+([-\d.eE+]+(?:,\s+[-\d.eE+]+)*)\s+\]",
                  lambda m: "[" + ", ".join(p.strip() for p in m.group(1).split(",")) + "]", text)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(text + "\n")
    os.replace(tmp, path)


def quiet_native_stderr():
    """The C270 emits 'Corrupt JPEG data: N extraneous bytes' on every frame.
    It is a harmless firmware quirk, printed by libjpeg straight to fd 2.
    Point fd 2 at /dev/null but keep Python's own stderr (tracebacks) working."""
    try:
        saved = os.dup(2)
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, 2)
        os.close(devnull)
        sys.stderr = os.fdopen(saved, "w", buffering=1)
    except OSError:
        pass


# --------------------------------------------------------------------------- camera
def open_camera(cfg):
    cam = cfg["camera"]
    cap = cv2.VideoCapture(cam["index"], cv2.CAP_V4L2)
    if not cap.isOpened():
        raise RuntimeError("Could not open camera index %s" % cam["index"])
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam["width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam["height"])
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("Camera opened but returned no frame")
    h, w = frame.shape[:2]
    if (w, h) != (cam["width"], cam["height"]):
        print("WARNING: camera gave %dx%d, config asks for %dx%d" % (w, h, cam["width"], cam["height"]))
    return cap


def load_intrinsics(width, height):
    """Returns (K, dist, calibrated?). Falls back to a rough C270 guess."""
    if os.path.exists(INTRINSICS_PATH):
        with open(INTRINSICS_PATH) as f:
            d = json.load(f)
        K = np.array(d["K"], dtype=np.float64)
        dist = np.array(d["dist"], dtype=np.float64)
        if (d["width"], d["height"]) != (width, height):
            sx, sy = width / d["width"], height / d["height"]
            K[0, :] *= sx
            K[1, :] *= sy
            print("NOTE: lens calibration was done at %dx%d, scaled to %dx%d"
                  % (d["width"], d["height"], width, height))
        return K, dist, True
    # Rough guess from the Logitech C270 spec: 55 deg DIAGONAL field of view, no distortion.
    # (An earlier guess of 60 deg horizontal put the camera ~23% too close.)
    f = (math.hypot(width, height) / 2) / math.tan(math.radians(55 / 2))
    K = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]], dtype=np.float64)
    return K, np.zeros(5), False


# --------------------------------------------------------------------------- aruco / table pose
def make_aruco_detector(cfg):
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, cfg["aruco"]["dictionary"]))
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(dictionary, params)


TOP_DIRECTIONS = {"+Y": (0, 1), "-Y": (0, -1), "+X": (1, 0), "-X": (-1, 0)}


def marker_world_corners(center_xy, size, top="+Y"):
    """World corners in ArUco order (TL, TR, BR, BL) for a marker laid flat
    whose printed TOP arrow points in direction `top` ("+Y", "-Y", "+X", "-X")."""
    cx, cy = center_xy
    h = size / 2.0
    ux, uy = TOP_DIRECTIONS[top]          # marker "up" in world
    rx, ry = uy, -ux                      # marker "right" = up turned 90 deg clockwise
    pts = [(-rx + ux, -ry + uy), (rx + ux, ry + uy), (rx - ux, ry - uy), (-rx - ux, -ry - uy)]
    return np.array([[cx + h * a, cy + h * b, 0] for a, b in pts], dtype=np.float64)


class TablePose:
    """Camera pose relative to the mat, recomputed from the mat markers every frame."""

    MAX_REPROJ_PX = 4.0

    def __init__(self, cfg, K, dist):
        self.K, self.dist = K, dist
        a = cfg["aruco"]
        self.size = float(a["marker_size_mm"])
        self.min_markers = int(a["min_markers_for_pose"])
        self.mat = {int(k): v for k, v in a["mat_markers"].items()}
        tops = a.get("marker_top_direction", {})
        self.top = {k: tops.get(str(k), "+Y") for k in self.mat}
        self.rvec = self.tvec = self.R = self.cam_pos = None
        self.n_used = 0
        self.reproj = None
        self.per_marker_err = {}
        self.last_ok = 0.0

    @property
    def valid(self):
        return self.R is not None

    def update(self, corners, ids):
        """Returns True if a fresh pose was computed from this frame."""
        if ids is None:
            return False
        obj, img, used = [], [], []
        for c, i in zip(corners, ids.flatten()):
            if int(i) in self.mat:
                obj.append(marker_world_corners(self.mat[int(i)], self.size, self.top[int(i)]))
                img.append(c.reshape(4, 2))
                used.append(int(i))
        if len(used) < self.min_markers:
            return False
        obj = np.concatenate(obj)
        img = np.concatenate(img).astype(np.float64)
        ok, rvec, tvec = cv2.solvePnP(obj, img, self.K, self.dist, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            return False
        rvec, tvec = cv2.solvePnPRefineLM(obj, img, self.K, self.dist, rvec, tvec)
        R, _ = cv2.Rodrigues(rvec)
        cam_pos = (-R.T @ tvec).flatten()
        if cam_pos[2] <= 0:          # mirrored solution: camera "under" the table
            return False
        proj, _ = cv2.projectPoints(obj, rvec, tvec, self.K, self.dist)
        err = np.linalg.norm(proj.reshape(-1, 2) - img, axis=1)
        if err.mean() > self.MAX_REPROJ_PX * 3:
            return False
        self.per_marker_err = {mid: float(err[k * 4:(k + 1) * 4].mean()) for k, mid in enumerate(used)}
        self.rvec, self.tvec, self.R, self.cam_pos = rvec, tvec, R, cam_pos
        self.n_used = len(used)
        self.reproj = float(err.mean())
        self.last_ok = time.time()
        return True

    def pixel_to_world(self, u, v, z=0.0):
        """Intersect the camera ray through pixel (u, v) with the plane Z = z."""
        n = cv2.undistortPoints(np.array([[[u, v]]], dtype=np.float64), self.K, self.dist).reshape(2)
        ray = self.R.T @ np.array([n[0], n[1], 1.0])
        if abs(ray[2]) < 1e-9:
            return None
        s = (z - self.cam_pos[2]) / ray[2]
        return self.cam_pos + s * ray

    def world_to_pixel(self, pts):
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
        img, _ = cv2.projectPoints(pts, self.rvec, self.tvec, self.K, self.dist)
        return img.reshape(-1, 2)


# --------------------------------------------------------------------------- colour objects
def hsv_mask(hsv, ranges):
    mask = None
    for lo, hi in ranges:
        m = cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
        mask = m if mask is None else cv2.bitwise_or(mask, m)
    return mask


def find_color_objects(frame, ranges, min_area):
    """Returns (objects sorted biggest first, mask). Each object: dict with
    center (u, v), area, contour, rect (minAreaRect), circularity."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV)
    mask = hsv_mask(hsv, ranges)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        m = cv2.moments(c)
        if m["m00"] == 0:
            continue
        per = cv2.arcLength(c, True)
        out.append({
            "center": (m["m10"] / m["m00"], m["m01"] / m["m00"]),
            "area": area,
            "contour": c,
            "rect": cv2.minAreaRect(c),
            "circularity": 4 * math.pi * area / (per * per) if per else 0,
        })
    out.sort(key=lambda o: -o["area"])
    return out, mask


def sample_hsv_range(frame, u, v, patch=5):
    """HSV range(s) around the colour at pixel (u, v); handles red hue wrap-around."""
    h, w = frame.shape[:2]
    x0, x1 = max(0, u - patch), min(w, u + patch + 1)
    y0, y1 = max(0, v - patch), min(h, v + patch + 1)
    hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV).reshape(-1, 3)
    H, S, V = [int(x) for x in np.median(hsv, axis=0)]
    s_lo, v_lo = max(40, S - 70), max(40, V - 80)
    lo, hi = H - 10, H + 10
    if lo < 0:
        return [[[0, s_lo, v_lo], [hi, 255, 255]], [[180 + lo, s_lo, v_lo], [179, 255, 255]]], (H, S, V)
    if hi > 179:
        return [[[lo, s_lo, v_lo], [179, 255, 255]], [[0, s_lo, v_lo], [hi - 180, 255, 255]]], (H, S, V)
    return [[[lo, s_lo, v_lo], [hi, 255, 255]]], (H, S, V)


# --------------------------------------------------------------------------- arm reach (mirror of Server/Code/arm.py)
class ArmReach:
    """Pure-math copy of arm.py's coordinateToAngle + the limits main.py enforces,
    so we can say "reachable or not" without touching the motors."""
    L1 = L2 = 150.0
    LIMIT_A1 = (26, 150)    # 180 - angle3 - angle5
    LIMIT_A2 = (0, 110)     # angle3
    LIMIT_A3 = (-12, 110)   # angle5
    KEEP_OUT_RADIUS = 80.0  # main.py routes around this sphere

    def __init__(self, cfg):
        p = {}
        path = os.path.normpath(os.path.join(HERE, cfg["arm"]["parameter_json"]))
        try:
            with open(path) as f:
                p = json.load(f)
        except OSError:
            print("NOTE: could not read %s, using kit defaults for reach check" % path)
        self.clamp = float(p.get("Clamp Length", 47))
        self.origin_h = float(p.get("Original Height", 90))
        self.ground_h = float(p.get("Ground Height", 0))
        self.pen_h = float(p.get("Pen Height", 0))

    @staticmethod
    def _sides_to_angle(a, b, c):
        return math.degrees(math.acos((b * b + c * c - a * a) / abs(2 * b * c)))

    def check(self, x, y, z):
        """Returns (ok, reason)."""
        try:
            d1 = math.hypot(x, y) - self.clamp
            zh = z - self.origin_h - self.ground_h + self.pen_h
            hyp = math.hypot(d1, zh)
            a1 = self._sides_to_angle(self.L2, self.L1, hyp)
        except (ValueError, ZeroDivisionError):
            return False, "too far"
        a2 = math.degrees(math.atan2(abs(zh), d1))
        a3 = a1 + a2 if zh > 0 else a1 - a2
        a5 = 180 - (a3 + (180 - 2 * a1))
        lim = 180 - a3 - a5
        if not (self.LIMIT_A1[0] < lim < self.LIMIT_A1[1]):
            return False, "joint limit"
        if not (self.LIMIT_A2[0] < a3 < self.LIMIT_A2[1]) or not (self.LIMIT_A3[0] < a5 < self.LIMIT_A3[1]):
            return False, "joint limit"
        if math.sqrt(x * x + y * y + (z - self.origin_h) ** 2) < self.KEEP_OUT_RADIUS:
            return False, "too close to base"
        return True, "ok"

    def radial_band(self, z):
        """(min_r, max_r) of reachable horizontal distance at height z."""
        rs = [r for r in range(0, 450, 2) if self.check(0, r, z)[0]]
        return (rs[0], rs[-1]) if rs else None


# --------------------------------------------------------------------------- viewer (desktop window and/or browser)
_PAGE = """<!doctype html><html><head><meta name=viewport content="width=device-width">
<title>%(title)s</title><style>body{background:#111;color:#ddd;font-family:sans-serif;margin:8px}
img{max-width:100%%;cursor:crosshair;display:block}button{font-size:15px;margin:4px 4px 8px 0;padding:6px 12px}</style>
</head><body><div>%(buttons)s</div><img id=v src="/stream">
<p>Click the image to sample a colour (vision test) / see terminal for messages.</p>
<script>
const v=document.getElementById('v');
v.onclick=e=>{const r=v.getBoundingClientRect();
 fetch('/click?x='+Math.round((e.clientX-r.left)*v.naturalWidth/r.width)+'&y='+Math.round((e.clientY-r.top)*v.naturalHeight/r.height));};
function key(k){fetch('/key?k='+encodeURIComponent(k));}
</script></body></html>"""


class Viewer:
    """Shows frames in a desktop window (if a display exists) and/or streams
    them to http://<pi>:<port>/ for a browser. Collects key/click events."""

    def __init__(self, title, window=True, web_port=None, buttons=()):
        self.title = title
        self.events = queue.Queue()
        self.window = bool(window and os.environ.get("DISPLAY"))
        self.web = bool(web_port)
        self._jpeg = None
        self._cond = threading.Condition()
        if not self.window and not web_port:
            raise SystemExit("No display found. Run with --web 8080 and open http://<pi-ip>:8080 in a browser.")
        if self.window:
            cv2.namedWindow(title, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(title, 1280, 720)
            cv2.setMouseCallback(title, self._on_mouse)
        if web_port:
            self._start_web(int(web_port), buttons)

    def _on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.events.put(("click", x, y))

    def _start_web(self, port, buttons):
        viewer = self
        btn_html = "".join('<button onclick="key(\'%s\')">%s</button>' % (k, label) for k, label in buttons)
        page = (_PAGE % {"title": self.title, "buttons": btn_html}).encode()

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                url = urlparse(self.path)
                q = parse_qs(url.query)
                if url.path == "/":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.end_headers()
                    self.wfile.write(page)
                elif url.path == "/stream":
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.end_headers()
                    try:
                        while True:
                            with viewer._cond:
                                viewer._cond.wait(timeout=2)
                                jpg = viewer._jpeg
                            if jpg is None:
                                continue
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpg))
                            self.wfile.write(jpg + b"\r\n")
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                elif url.path == "/click":
                    viewer.events.put(("click", int(q["x"][0]), int(q["y"][0])))
                    self.send_response(204)
                    self.end_headers()
                elif url.path == "/key":
                    viewer.events.put(("key", q["k"][0][:1]))
                    self.send_response(204)
                    self.end_headers()
                else:
                    self.send_response(404)
                    self.end_headers()

        server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        print("Browser view: http://%s:%d/" % (_lan_ip(), port))

    def show(self, frame):
        if self.window:
            cv2.imshow(self.title, frame)
            k = cv2.waitKey(1)
            if k != -1:
                self.events.put(("key", chr(k & 0xFF)))
            try:
                if cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) < 1:
                    self.events.put(("key", "q"))
            except cv2.error:
                pass
        if self.web:
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
            if ok:
                with self._cond:
                    self._jpeg = buf.tobytes()
                    self._cond.notify_all()

    def poll(self):
        out = []
        while True:
            try:
                out.append(self.events.get_nowait())
            except queue.Empty:
                return out

    def close(self):
        if self.window:
            cv2.destroyAllWindows()


def _lan_ip():
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return "localhost"
    finally:
        s.close()


def put_text(img, text, org, color=(255, 255, 255), scale=0.6, thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)
