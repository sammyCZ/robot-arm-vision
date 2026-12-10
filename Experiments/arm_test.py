#!/usr/bin/env python3
"""Arm measurements for the report. Talks to the arm server (main.py) on port 5000
exactly like the Freenove app does, so every move still goes through the server's
safety and limit checks. Standard library only: runs on the Pi or on the Mac.

    python3 arm_test.py accuracy              # 5 calibration points + 4 other grid points, you measure each
    python3 arm_test.py repeat --n 10         # re-home, go to one target, you mark the spot; 10 times
    python3 arm_test.py queue                 # queue depth over time + move timings (no measuring)
    python3 arm_test.py check                 # connect, home, report; no test moves

Options: --host <pi-ip> (default 127.0.0.1, i.e. run on the Pi), --z <touch height>,
         --lift <mm above touch height for travel>, --out <folder> (default ~/report_data)

BEFORE RUNNING
  * Close / disconnect the Freenove app: the server accepts ONE client at a time.
  * The arm will home on its sensors (S10 F1) and then move. Keep the area clear.
  * For accuracy/repeat: tape paper on the grid and hold a pencil or fine marker in the
    gripper pointing down, OR just read where the tip sits on the printed grid.
  * --z is the arm Z where the tip touches the paper. Default: Z of the home point in
    Server/Code/Parameter.json (the height you calibrated at). Try a run with a larger
    --z first if you're unsure, and lower it in small steps.

How "move finished" is detected: the server only reports how many commands are WAITING
in its queue (S12 K<n>, every 100 ms); the command being executed is not counted. So each
move is followed by a 1 ms delay command (G4 T1): when the queue reads 0, the move before
it has finished. Times are therefore accurate to about +/-0.1 s.
"""
import argparse
import csv
import json
import math
import os
import socket
import statistics
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PARAM_JSON = os.path.join(HERE, "..", "Server", "Code", "Parameter.json")

CAL_POINTS = [("home", 0, 200), ("P1", -100, 200), ("P2", 100, 200), ("P3", 0, 150), ("P4", 0, 250)]
VAL_POINTS = [("V1", -50, 150), ("V2", 50, 150), ("V3", -50, 250), ("V4", 50, 250)]
QUEUE_PATH = [(-80, 180), (80, 180), (80, 240), (-80, 240)]


# --------------------------------------------------------------------------- reach check (copy of arm.py math + main.py limits)
class Reach:
    L1 = L2 = 150.0

    def __init__(self, params):
        self.clamp = float(params.get("Clamp Length", 47))
        self.origin_h = float(params.get("Original Height", 90))
        self.ground_h = float(params.get("Ground Height", 0))
        self.pen_h = float(params.get("Pen Height", 0))

    def check(self, x, y, z):
        try:
            d1 = math.hypot(x, y) - self.clamp
            zh = z - self.origin_h - self.ground_h + self.pen_h
            hyp = math.hypot(d1, zh)
            # arm.py sidesToAngle(L2, L1, hyp): law of cosines
            a1 = math.degrees(math.acos((self.L1 ** 2 + hyp ** 2 - self.L2 ** 2) / abs(2 * self.L1 * hyp)))
        except (ValueError, ZeroDivisionError):
            return False, "too far"
        a2 = math.degrees(math.atan2(abs(zh), d1))
        a3 = a1 + a2 if zh > 0 else a1 - a2
        a5 = 180 - (a3 + (180 - 2 * a1))
        if not 26 < 180 - a3 - a5 < 150 or not 0 < a3 < 110 or not -12 < a5 < 110:
            return False, "joint limit"
        if math.sqrt(x * x + y * y + (z - self.origin_h) ** 2) < 80:
            return False, "inside 80 mm keep-out sphere"
        return True, "ok"


# --------------------------------------------------------------------------- client
class ArmClient:
    def __init__(self, host, port=5000):
        self.t0 = time.monotonic()
        try:
            self.sock = socket.create_connection((host, port), timeout=3)
        except OSError as e:
            sys.exit("Could not connect to %s:%d (%s). Is the server running? (systemctl status robot-arm-server)"
                     % (host, port, e))
        self.sock.settimeout(None)
        self.sent = []          # (t, cmd)
        self.depth_log = []     # (t, depth)
        self.other = []         # (t, line) anything that isn't queue feedback
        self.closed = False
        self.lock = threading.Lock()
        threading.Thread(target=self._reader, daemon=True).start()

    def now(self):
        return time.monotonic() - self.t0

    def _reader(self):
        buf = ""
        while True:
            try:
                data = self.sock.recv(4096)
            except OSError:
                data = b""
            if not data:
                self.closed = True
                return
            buf += data.decode("utf-8", "replace")
            while "\n" in buf:
                line, buf = buf.split("\n", 1)
                line = line.strip()
                if not line:
                    continue
                t = self.now()
                with self.lock:
                    if line.startswith("S12 K"):
                        try:
                            self.depth_log.append((t, int(float(line[5:]))))
                        except ValueError:
                            self.other.append((t, line))
                    else:
                        self.other.append((t, line))
                        if not line.startswith("S14"):     # S14 = painting radius info, harmless
                            print("  server says:", line)

    def send(self, cmd, gap=0.05):
        # one command per write + a small gap: main.py drops a command split across two reads
        t = self.now()
        self.sock.sendall((cmd + "\r\n").encode())
        self.sent.append((t, cmd))
        time.sleep(gap)
        return t

    def enable_feedback(self):
        self.send("S12 K1")
        t_end = time.monotonic() + 3
        while time.monotonic() < t_end:
            if self.depth_log:
                return
            time.sleep(0.05)
        sys.exit("No queue feedback from the server within 3 s. Another client (the Freenove app?) is "
                 "probably connected; the server only serves one at a time. Disconnect it and retry.")

    def wait_idle(self, timeout=120.0):
        """Queue a 1 ms delay and wait until the server reports an empty queue."""
        n_other = len(self.other)
        t_mark = self.send("G4 T1", gap=0)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.closed:
                sys.exit("Server closed the connection.")
            with self.lock:
                done = [t for t, d in self.depth_log if t > t_mark + 0.3 and d == 0]
                refused = [l for _, l in self.other[n_other:] if not l.startswith("S14")]
            if refused:
                sys.exit("Server refused the commands (%s). Finish the arm set-up in the Freenove app "
                         "(enable motors, home, calibration) and try again." % refused[0])
            if done:
                return done[0]
            time.sleep(0.02)
        sys.exit("Timed out waiting for the arm to finish.")

    def home(self):
        """Enable motors and re-home on the IR sensors (S10 F1). Returns homing time in s."""
        self.send("S8 E0", gap=0.3)
        t = self.send("S10 F1")
        return self.wait_idle(timeout=180) - t

    def goto(self, x, y, z):
        t = self.send("G0 X%.1f Y%.1f Z%.1f" % (x, y, z))
        return self.wait_idle() - t

    def close(self):
        try:
            self.send("S12 K0", gap=0.1)
            self.sock.close()
        except OSError:
            pass


# --------------------------------------------------------------------------- helpers
def load_params():
    try:
        with open(PARAM_JSON) as f:
            return json.load(f)
    except OSError:
        print("NOTE: %s not found, using kit defaults (touch Z 85 mm)" % PARAM_JSON)
        return {}


def ask_xy(prompt):
    """Returns (x, y), None to skip, or 'r' to redo."""
    while True:
        s = input(prompt).strip().lower()
        if s == "":
            return None
        if s == "r":
            return "r"
        parts = s.replace(",", " ").split()
        try:
            if len(parts) == 2:
                return float(parts[0]), float(parts[1])
        except ValueError:
            pass
        print("    type two numbers like  -98 201  (Enter = fill in later, r = redo the move)")


def stats_line(name, xs):
    if not xs:
        return "%s: no data" % name
    return "%s: n=%d mean=%.2f median=%.2f max=%.2f min=%.2f" % (
        name, len(xs), statistics.fmean(xs), statistics.median(xs), max(xs), min(xs))


def write_csv(path, rows, fields):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print("wrote", path)


def save_summary(out, title, lines):
    text = "=== %s  %s\n%s\n\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), title, "\n".join(lines))
    print("\n" + text)
    with open(os.path.join(out, "arm_summary.txt"), "a") as f:
        f.write(text)


def confirm(msg):
    input(msg + "\nPress Enter to start (Ctrl+C to cancel)... ")


def check_points(reach, pts, z, lift):
    bad = []
    for name, x, y in pts:
        for zz in (z, z + lift):
            ok, why = reach.check(x, y, zz)
            if not ok:
                bad.append("%s (%g, %g, Z%g): %s" % (name, x, y, zz, why))
    if bad:
        sys.exit("These targets are outside what the arm allows:\n  " + "\n  ".join(bad))


# --------------------------------------------------------------------------- tests
def test_accuracy(arm, a, reach, stamp):
    pts = [(n, x, y, "calibration") for n, x, y in CAL_POINTS] + [(n, x, y, "validation") for n, x, y in VAL_POINTS]
    check_points(reach, [(n, x, y) for n, x, y, _ in pts], a.z, a.lift)
    confirm("ACCURACY: the arm visits %d grid points at Z=%g. At each one, read the tip's real X, Y on the "
            "grid (mm) and type it in." % (len(pts), a.z))
    print("Homing...")
    print("  homing took %.1f s" % arm.home())
    rows = []
    i = 0
    while i < len(pts):
        name, x, y, kind = pts[i]
        print("\n[%d/%d] %s -> (%g, %g)" % (i + 1, len(pts), name, x, y))
        arm.goto(x, y, a.z + a.lift)
        t_move = arm.goto(x, y, a.z)
        m = ask_xy("    measured X Y (mm), Enter = later, r = redo: ")
        arm.goto(x, y, a.z + a.lift)
        if m == "r":
            continue
        r = dict(point=name, kind=kind, cmd_x=x, cmd_y=y, cmd_z=a.z, meas_x="", meas_y="",
                 err_x="", err_y="", err_mm="", lower_time_s="%.2f" % t_move)
        if m:
            ex, ey = m[0] - x, m[1] - y
            r.update(meas_x=m[0], meas_y=m[1], err_x="%.2f" % ex, err_y="%.2f" % ey,
                     err_mm="%.2f" % math.hypot(ex, ey))
        rows.append(r)
        i += 1
    arm.goto(0, 200, a.z + a.lift)
    path = os.path.join(a.out, "arm_accuracy_%s.csv" % stamp)
    write_csv(path, rows, list(rows[0].keys()))
    lines = ["csv: %s" % path, "touch Z = %g mm" % a.z]
    for kind in ("calibration", "validation", None):
        errs = [float(r["err_mm"]) for r in rows if r["err_mm"] != "" and (kind is None or r["kind"] == kind)]
        lines.append(stats_line("position error mm (%s points)" % (kind or "all"), errs))
    lines.append("(empty rows: fill meas_x/meas_y in the CSV later; err = measured - commanded)")
    save_summary(a.out, "ACCURACY", lines)


def test_repeat(arm, a, reach, stamp):
    tx, ty = a.target
    check_points(reach, [("target", tx, ty)], a.z, a.lift)
    confirm("REPEATABILITY: %d trials. Each trial re-homes on the sensors, goes to (%g, %g, Z%g) and "
            "waits while you mark the spot (pencil dot) and optionally type its X Y." % (a.n, tx, ty, a.z))
    rows = []
    for k in range(1, a.n + 1):
        print("\n[trial %d/%d] homing..." % (k, a.n))
        t_home = arm.home()
        arm.goto(tx, ty, a.z + a.lift)
        arm.goto(tx, ty, a.z)
        m = ask_xy("    mark the spot. measured X Y (mm), Enter = measure the dots later: ")
        arm.goto(tx, ty, a.z + a.lift)
        r = dict(trial=k, home_time_s="%.2f" % t_home, cmd_x=tx, cmd_y=ty, cmd_z=a.z, meas_x="", meas_y="")
        if m and m != "r":
            r.update(meas_x=m[0], meas_y=m[1])
        rows.append(r)
    path = os.path.join(a.out, "arm_repeat_%s.csv" % stamp)
    write_csv(path, rows, list(rows[0].keys()))
    lines = ["csv: %s" % path, "target (%g, %g), touch Z %g mm, %d trials" % (tx, ty, a.z, a.n),
             stats_line("homing time s", [float(r["home_time_s"]) for r in rows])]
    pts = [(float(r["meas_x"]), float(r["meas_y"])) for r in rows if r["meas_x"] != ""]
    if len(pts) >= 2:
        mx = statistics.fmean(p[0] for p in pts)
        my = statistics.fmean(p[1] for p in pts)
        dev = [math.hypot(p[0] - mx, p[1] - my) for p in pts]
        lines += ["mean landing point: (%.2f, %.2f) mm -> offset from target %.2f mm" % (mx, my, math.hypot(mx - tx, my - ty)),
                  "std dev: X %.2f mm, Y %.2f mm" % (statistics.stdev(p[0] for p in pts), statistics.stdev(p[1] for p in pts)),
                  stats_line("distance from mean landing point mm (repeatability)", dev)]
    else:
        lines.append("(no measurements typed: measure the dots, fill meas_x/meas_y in the CSV)")
    save_summary(a.out, "REPEATABILITY", lines)


def svg_plot(path, depth_log, sent, title):
    W, H, L, R, T, B = 900, 360, 60, 20, 40, 50
    t_end = max([t for t, _ in depth_log] + [t for t, _ in sent]) or 1.0
    d_max = max([d for _, d in depth_log] + [1])
    sx = lambda t: L + (W - L - R) * t / t_end
    sy = lambda d: H - B - (H - T - B) * d / d_max
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" font-family="sans-serif" font-size="12">' % (W, H),
           '<rect width="100%" height="100%" fill="white"/>',
           '<text x="%d" y="22" font-size="15" font-weight="bold">%s</text>' % (L, title)]
    for d in range(d_max + 1):
        out.append('<line x1="%d" x2="%d" y1="%.1f" y2="%.1f" stroke="#e5e7eb"/>' % (L, W - R, sy(d), sy(d)))
        out.append('<text x="%d" y="%.1f" text-anchor="end">%d</text>' % (L - 6, sy(d) + 4, d))
    step = max(1, round(t_end / 10))
    for t in range(0, int(t_end) + 1, step):
        out.append('<text x="%.1f" y="%d" text-anchor="middle">%d</text>' % (sx(t), H - B + 18, t))
    out.append('<text x="%d" y="%d" text-anchor="middle">time (s)</text>' % ((L + W - R) // 2, H - 10))
    out.append('<text x="16" y="%d" transform="rotate(-90 16 %d)" text-anchor="middle">commands waiting</text>'
               % ((T + H - B) // 2, (T + H - B) // 2))
    for t, c in sent:
        if c.startswith("G0"):
            out.append('<line x1="%.1f" x2="%.1f" y1="%d" y2="%d" stroke="#f59e0b" stroke-width="1"/>' % (sx(t), sx(t), T, H - B))
    pts, prev = [], None
    for t, d in depth_log:
        if prev is not None:
            pts.append("%.1f,%.1f" % (sx(t), sy(prev)))
        pts.append("%.1f,%.1f" % (sx(t), sy(d)))
        prev = d
    out.append('<polyline fill="none" stroke="#1d4ed8" stroke-width="2" points="%s"/>' % " ".join(pts))
    out.append('<text x="%d" y="%d" fill="#b45309">orange lines = move commands sent</text>' % (W - 260, T - 8))
    out.append("</svg>")
    with open(path, "w") as f:
        f.write("\n".join(out))
    print("wrote", path)


def test_queue(arm, a, reach, stamp):
    z = a.z + a.lift
    path_pts = QUEUE_PATH * a.loops
    check_points(reach, [("p", x, y) for x, y in path_pts] + [("home", 0, 200)], z, 0)
    confirm("QUEUE: the arm homes, then gets %d moves sent in one burst (travel height Z=%g), "
            "then the same moves one at a time. Nothing to measure." % (len(path_pts), z))
    t_home0 = arm.now()
    t_home = arm.home()
    arm.goto(0, 200, z)
    # --- burst: everything at once, then watch the queue drain
    t_burst = arm.now()
    for x, y in path_pts:
        arm.send("G0 X%.1f Y%.1f Z%.1f" % (x, y, z), gap=0.01)
    t_burst_sent = arm.now()
    arm.send("G0 X0 Y200 Z%.1f" % z, gap=0.01)
    t_drained = arm.wait_idle()
    # --- one at a time
    moves = []
    prev = (0, 200)
    for x, y in path_pts[:len(QUEUE_PATH)] + [(0, 200)]:
        dt = arm.goto(x, y, z)
        moves.append(dict(from_x=prev[0], from_y=prev[1], to_x=x, to_y=y, z=z,
                          distance_mm="%.1f" % math.hypot(x - prev[0], y - prev[1]), time_s="%.2f" % dt))
        prev = (x, y)
    time.sleep(0.5)
    with arm.lock:
        dl = list(arm.depth_log)
    sent = list(arm.sent)
    base = os.path.join(a.out, "arm_queue_%s" % stamp)
    write_csv(base + "_depth.csv", [dict(t_s="%.3f" % t, depth=d) for t, d in dl], ["t_s", "depth"])
    write_csv(base + "_sent.csv", [dict(t_s="%.3f" % t, command=c) for t, c in sent], ["t_s", "command"])
    write_csv(base + "_moves.csv", moves, list(moves[0].keys()))
    svg_plot(base + "_depth.svg", dl, sent, "Server action-queue depth during the queue test")
    burst_depths = [d for t, d in dl if t_burst <= t <= t_drained]
    first_seen = next((t for t, d in dl if t > t_burst and d >= 1), None)
    gaps = [b[0] - a_[0] for a_, b in zip(dl, dl[1:])]
    lines = ["files: %s_{depth,sent,moves}.csv and _depth.svg" % base,
             "homing (S10 F1): %.1f s (started at t=%.1f s)" % (t_home, t_home0),
             "burst: %d move commands written in %.0f ms; peak queue depth seen %d; queue empty %.1f s after the burst"
             % (len(path_pts) + 1, 1000 * (t_burst_sent - t_burst), max(burst_depths or [0]), t_drained - t_burst),
             "first feedback showing the burst queued: %s" % (
                 "%.0f ms after the first send" % (1000 * (first_seen - t_burst)) if first_seen else "n/a"),
             stats_line("feedback interval ms (nominal 100)", [1000 * g for g in gaps]),
             stats_line("single-move time s", [float(m["time_s"]) for m in moves]),
             "note: times are +/-0.1 s (feedback period); queue depth excludes the command being executed"]
    save_summary(a.out, "QUEUE / TIMING", lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("test", choices=["accuracy", "repeat", "queue", "check"])
    ap.add_argument("--host", default="127.0.0.1", help="Pi address (default: this machine)")
    ap.add_argument("--port", type=int, default=5000, help=argparse.SUPPRESS)
    ap.add_argument("--z", type=float, help="arm Z where the tip touches the paper (default: home point Z)")
    ap.add_argument("--lift", type=float, default=20.0, help="travel height above --z (default 20 mm)")
    ap.add_argument("--n", type=int, default=10, help="repeat: number of trials")
    ap.add_argument("--target", default="0,200", help="repeat: target X,Y in mm (default 0,200)")
    ap.add_argument("--loops", type=int, default=2, help="queue: how many times to go round the square")
    ap.add_argument("--out", default=os.path.expanduser("~/report_data"), help="output folder")
    a = ap.parse_args()
    a.target = tuple(float(v) for v in a.target.split(","))
    params = load_params()
    if a.z is None:
        a.z = float(params.get("Home point", [0, 200, 85])[2])
    os.makedirs(a.out, exist_ok=True)
    reach = Reach(params)
    stamp = time.strftime("%Y%m%d_%H%M%S")

    arm = ArmClient(a.host, a.port)
    try:
        arm.enable_feedback()
        if a.test == "check":
            confirm("CHECK: the arm will enable its motors and home on its sensors.")
            print("homing took %.1f s; server is answering. Ready for tests." % arm.home())
        else:
            {"accuracy": test_accuracy, "repeat": test_repeat, "queue": test_queue}[a.test](arm, a, reach, stamp)
    except KeyboardInterrupt:
        print("\nStopped. (The server stops any move in progress when the client disconnects.)")
    finally:
        arm.close()


if __name__ == "__main__":
    main()
