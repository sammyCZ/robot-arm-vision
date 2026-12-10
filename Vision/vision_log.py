"""Per-frame CSV logging for vision_test.py (report data collection).

One CSV row per camera frame, plus a summary block appended to
<log_dir>/vision_summary.txt when the run ends.

Two experiments use it:
  * Marker detection vs camera placement: run once per placement with a label,
        python3 vision_test.py --log overhead_60cm --duration 30
    and compare "pose found" % and reprojection error between placements.
  * Localization accuracy: put the object on a known grid point and pass it,
        python3 vision_test.py --log taped_cam --truth -50,200 --duration 10
    The summary gives the error between the computed and the true X/Y.
"""
import csv
import math
import os
import statistics
import time

FIELDS = ["t_s", "label", "frame", "ids_seen", "n_mat_seen", "pose_fresh", "n_used", "reproj_px",
          "cam_x_mm", "cam_y_mm", "cam_z_mm", "cam_tilt_deg",
          "obj_found", "obj_x_mm", "obj_y_mm", "truth_x_mm", "truth_y_mm", "err_mm"]


def _pct(n, d):
    return 100.0 * n / d if d else 0.0


def _stats(xs):
    if not xs:
        return "n=0"
    xs = sorted(xs)
    p95 = xs[min(len(xs) - 1, int(round(0.95 * (len(xs) - 1))))]
    return "n=%d mean=%.2f median=%.2f p95=%.2f max=%.2f" % (
        len(xs), statistics.fmean(xs), statistics.median(xs), p95, xs[-1])


class FrameLogger:
    def __init__(self, label, log_dir, mat_ids, truth=None, note=""):
        os.makedirs(log_dir, exist_ok=True)
        self.label, self.log_dir, self.truth, self.note = label, log_dir, truth, note
        self.mat_ids = set(mat_ids)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in label)
        self.path = os.path.join(log_dir, "vision_%s_%s.csv" % (safe, stamp))
        self.f = open(self.path, "w", newline="")
        self.w = csv.DictWriter(self.f, fieldnames=FIELDS)
        self.w.writeheader()
        self.t0 = time.time()
        self.frame = 0
        self.rows = []
        self.id_counts = {i: 0 for i in sorted(self.mat_ids)}
        print("Logging every frame to", self.path)

    def log(self, ids, fresh, pose, obj_xy):
        """ids: detector ids (or None); fresh: pose.update() returned True this frame;
        obj_xy: (X, Y) of the main object computed with the current pose, or None."""
        seen = [] if ids is None else sorted(int(i) for i in ids.flatten())
        for i in seen:
            if i in self.id_counts:
                self.id_counts[i] += 1
        r = {k: "" for k in FIELDS}
        r.update(t_s="%.3f" % (time.time() - self.t0), label=self.label, frame=self.frame,
                 ids_seen=" ".join(map(str, seen)), n_mat_seen=sum(1 for i in seen if i in self.mat_ids),
                 pose_fresh=int(bool(fresh)), obj_found=int(obj_xy is not None))
        if fresh:
            Rm = pose.R
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, -float(Rm[2, 2])))))  # optical axis vs straight down
            r.update(n_used=pose.n_used, reproj_px="%.3f" % pose.reproj,
                     cam_x_mm="%.1f" % pose.cam_pos[0], cam_y_mm="%.1f" % pose.cam_pos[1],
                     cam_z_mm="%.1f" % pose.cam_pos[2], cam_tilt_deg="%.1f" % tilt)
        if obj_xy is not None:
            r.update(obj_x_mm="%.2f" % obj_xy[0], obj_y_mm="%.2f" % obj_xy[1])
            if self.truth:
                r.update(truth_x_mm=self.truth[0], truth_y_mm=self.truth[1],
                         err_mm="%.2f" % math.hypot(obj_xy[0] - self.truth[0], obj_xy[1] - self.truth[1]))
        self.w.writerow(r)
        self.rows.append(r)
        self.frame += 1
        if self.frame % 30 == 0:
            self.f.flush()

    def close(self):
        self.f.close()
        rows = self.rows
        n = len(rows)
        dur = float(rows[-1]["t_s"]) if rows else 0.0
        fresh = [r for r in rows if r["pose_fresh"] == 1]
        any_mk = sum(1 for r in rows if r["n_mat_seen"] > 0)
        lines = [
            "=== %s  label=%s  %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), self.label, self.note),
            "csv: %s" % self.path,
            "frames: %d in %.1f s (%.1f fps)" % (n, dur, n / dur if dur else 0.0),
            "frames with >=1 mat marker: %.1f%%" % _pct(any_mk, n),
            "frames with a fresh camera pose (>=2 markers, solvePnP ok): %.1f%%" % _pct(len(fresh), n),
            "per-marker detection rate: " + ", ".join(
                "ID%d %.1f%%" % (i, _pct(c, n)) for i, c in self.id_counts.items()),
            "mat markers seen per frame: %s" % _stats([r["n_mat_seen"] for r in rows]),
            "reprojection error px (fresh frames): %s" % _stats([float(r["reproj_px"]) for r in fresh]),
            "camera height mm (fresh frames): %s" % _stats([float(r["cam_z_mm"]) for r in fresh]),
            "camera tilt from vertical deg (fresh frames): %s" % _stats([float(r["cam_tilt_deg"]) for r in fresh]),
            "object found: %.1f%% of frames" % _pct(sum(1 for r in rows if r["obj_found"] == 1), n),
        ]
        if self.truth:
            errs = [float(r["err_mm"]) for r in fresh if r["err_mm"] != ""]
            xs = [float(r["obj_x_mm"]) for r in fresh if r["obj_x_mm"] != ""]
            ys = [float(r["obj_y_mm"]) for r in fresh if r["obj_y_mm"] != ""]
            lines.append("truth: X=%g Y=%g mm" % tuple(self.truth))
            if xs:
                lines.append("computed (median of fresh frames): X=%.1f Y=%.1f mm" % (
                    statistics.median(xs), statistics.median(ys)))
            lines.append("localization error mm (fresh frames): %s" % _stats(errs))
        text = "\n".join(lines) + "\n"
        print("\n" + text)
        with open(os.path.join(self.log_dir, "vision_summary.txt"), "a") as f:
            f.write(text + "\n")
