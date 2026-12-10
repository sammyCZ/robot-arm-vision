#!/usr/bin/env python3
"""One-time lens calibration for the webcam (focal length + distortion).

Hold the printed checkerboard (page 2 of the marker sheet, taped FLAT to
cardboard) in front of the camera. The script grabs a snapshot automatically
whenever it sees the whole board, held still, in a new position. Move it to
the corners and edges of the picture and tilt it different ways.
After enough snapshots it computes the calibration and saves
camera_intrinsics.json. The C270 has fixed focus, so this never needs redoing
when you move the camera.

    python3 calibrate_lens.py              # window on the Pi's desktop
    python3 calibrate_lens.py --web 8080   # also/only view in a browser

Keys: SPACE = force a snapshot, u = undo last, q = quit (calibrate if enough).
"""
import argparse
import json
import time

import cv2
import numpy as np

from vision_common import (INTRINSICS_PATH, Viewer, load_config, open_camera,
                           put_text, quiet_native_stderr)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--web", metavar="PORT", type=int, help="serve the view at http://<pi>:PORT/")
    ap.add_argument("--no-window", action="store_true", help="don't open a desktop window")
    ap.add_argument("--verbose", action="store_true", help="show camera driver warnings")
    args = ap.parse_args()

    cfg = load_config()
    cb = cfg["checkerboard"]
    pattern = (cb["inner_cols"], cb["inner_rows"])
    need = int(cb["captures"])
    objp = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * float(cb["square_mm"])

    if not args.verbose:
        quiet_native_stderr()
    cap = open_camera(cfg)
    viewer = Viewer("Lens calibration", window=not args.no_window, web_port=args.web,
                    buttons=[(" ", "Snapshot"), ("u", "Undo"), ("q", "Finish")])

    img_points, centers = [], []
    prev_corners, last_capture = None, 0.0
    size = None
    term = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    print("Show the checkerboard to the camera. Need %d snapshots." % need)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            size = frame.shape[1], frame.shape[0]
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            # find on a half-size image (fast), refine on full size
            small = cv2.resize(gray, None, fx=0.5, fy=0.5)
            found, corners = cv2.findChessboardCorners(
                small, pattern, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK)
            force = False
            for ev in viewer.poll():
                if ev[0] == "key" and ev[1] == "q":
                    raise KeyboardInterrupt
                if ev[0] == "key" and ev[1] == " ":
                    force = True
                if ev[0] == "key" and ev[1] == "u" and img_points:
                    img_points.pop()
                    centers.pop()
                    print("undo -> %d snapshots" % len(img_points))

            vis = frame.copy()
            status, color = "board not found", (0, 0, 255)
            if found:
                corners = cv2.cornerSubPix(gray, corners * 2, (11, 11), (-1, -1), term)
                still = prev_corners is not None and np.abs(corners - prev_corners).max() < 5.0
                c = corners.reshape(-1, 2).mean(axis=0)
                area = cv2.contourArea(cv2.convexHull(corners.reshape(-1, 2)))
                new_spot = all(np.linalg.norm(c - pc) > 80 or abs(area / pa - 1) > 0.25 for pc, pa in centers)
                cv2.drawChessboardCorners(vis, pattern, corners, True)
                if force or (still and new_spot and time.time() - last_capture > 1.0):
                    img_points.append(corners.copy())
                    centers.append((c, area))
                    last_capture = time.time()
                    print("snapshot %d/%d" % (len(img_points), need))
                    vis[:] = 255 - vis   # flash
                    status, color = "SNAPSHOT!", (0, 255, 0)
                elif not still:
                    status, color = "hold still...", (0, 200, 255)
                else:
                    status, color = "move to a NEW spot / tilt", (0, 200, 255)
                prev_corners = corners
            else:
                prev_corners = None

            for pc, _ in centers:                      # coverage dots
                cv2.circle(vis, (int(pc[0]), int(pc[1])), 8, (0, 255, 0), -1)
            put_text(vis, "%d / %d snapshots   %s" % (len(img_points), need, status), (15, 35), color, 0.9, 2)
            put_text(vis, "Cover the picture: corners, edges, centre, tilted.  SPACE=snap  u=undo  q=finish (needs 8+)",
                     (15, vis.shape[0] - 20), (255, 255, 255), 0.55)
            viewer.show(vis)
            if len(img_points) >= need:
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        viewer.close()

    if len(img_points) < 8:
        print("Only %d snapshots - need at least 8. Nothing saved. Run it again." % len(img_points))
        return
    print("Calibrating from %d snapshots..." % len(img_points))
    rms, K, dist, _, _ = cv2.calibrateCamera([objp] * len(img_points), img_points, size, None, None)
    print("RMS reprojection error: %.3f px  (good: < 0.5, OK: < 1.0)" % rms)
    if rms > 1.0:
        print("That's high: board probably not flat or blurry snapshots. Consider re-running.")
    with open(INTRINSICS_PATH, "w") as f:
        json.dump({"width": size[0], "height": size[1], "rms": rms,
                   "K": K.tolist(), "dist": dist.ravel().tolist(),
                   "date": time.strftime("%Y-%m-%d %H:%M")}, f, indent=2)
    print("Saved", INTRINSICS_PATH)
    print("fx=%.1f fy=%.1f cx=%.1f cy=%.1f" % (K[0, 0], K[1, 1], K[0, 2], K[1, 2]))


if __name__ == "__main__":
    main()
