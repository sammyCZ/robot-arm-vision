#!/usr/bin/env python3
"""Camera-only test: NO arm movement.

Every frame it
  1. finds the 4 mat markers and works out where the camera is,
  2. draws the calibration graph's grid on top of the video  -> the drawn lines
     should sit right on the printed lines; if not, a marker position in
     vision_config.json is mis-measured (its error number turns red),
  3. finds the coloured object and prints its X/Y in arm millimetres,
     plus whether the arm can reach it.

    python3 vision_test.py                 # window on the Pi's desktop
    python3 vision_test.py --web 8080      # also stream to http://<pi-ip>:8080 (e.g. from the Mac)
    python3 vision_test.py --color green   # pick a colour preset from vision_config.json

Report data (CSV per frame + summary in ~/report_data/vision_summary.txt):
    python3 vision_test.py --log overhead_60cm --duration 30           # marker detection at a placement
    python3 vision_test.py --log taped_cam --truth -50,200 --duration 10   # localization error at a known point

Keys / buttons:
  click on the object  = learn its colour (saved as preset "sampled")
  c = cycle colour preset    m = show colour mask    s = save snapshot    q = quit
"""
import argparse
import math
import os
import time

import cv2
import numpy as np

from vision_common import (HERE, ArmReach, TablePose, Viewer, find_color_objects,
                           load_config, load_intrinsics, make_aruco_detector,
                           open_camera, put_text, quiet_native_stderr,
                           sample_hsv_range, save_config)

GRID_X = range(-100, 101, 50)
GRID_Y = range(100, 251, 50)
CAL_DOTS = [(0, 200), (-100, 200), (100, 200), (0, 150), (0, 250)]
POSE_STALE_S = 2.0


def polyline_world(pose, pts):
    px = pose.world_to_pixel(pts)
    return np.round(px).astype(np.int32).reshape(-1, 1, 2)


def draw_overlay(vis, pose, reach_band):
    # grid lines (sampled so lens distortion bends them like the real ones)
    for x in GRID_X:
        pts = [(x, y, 0) for y in np.linspace(GRID_Y[0], GRID_Y[-1], 16)]
        cv2.polylines(vis, [polyline_world(pose, pts)], False, (255, 0, 255), 1, cv2.LINE_AA)
    for y in GRID_Y:
        pts = [(x, y, 0) for x in np.linspace(GRID_X[0], GRID_X[-1], 21)]
        cv2.polylines(vis, [polyline_world(pose, pts)], False, (255, 0, 255), 1, cv2.LINE_AA)
    for x, y in CAL_DOTS:
        u, v = pose.world_to_pixel([(x, y, 0)])[0]
        cv2.circle(vis, (int(u), int(v)), 7, (255, 0, 255), 2, cv2.LINE_AA)
    # arm origin + axes
    o, ax, ay = pose.world_to_pixel([(0, 0, 0), (60, 0, 0), (0, 60, 0)])
    o = tuple(int(t) for t in o)
    cv2.arrowedLine(vis, o, tuple(int(t) for t in ax), (0, 0, 255), 2, tipLength=0.2)
    cv2.arrowedLine(vis, o, tuple(int(t) for t in ay), (0, 255, 0), 2, tipLength=0.2)
    put_text(vis, "X", tuple(int(t) + 5 for t in ax), (0, 0, 255))
    put_text(vis, "Y", tuple(int(t) + 5 for t in ay), (0, 255, 0))
    # approximate reach band (on the mat, front half)
    if reach_band:
        for r in reach_band:
            pts = [(r * math.cos(a), r * math.sin(a), 0) for a in np.linspace(0, math.pi, 60)]
            cv2.polylines(vis, [polyline_world(pose, pts)], False, (255, 255, 0), 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--web", metavar="PORT", type=int, help="serve the view at http://<pi>:PORT/")
    ap.add_argument("--no-window", action="store_true", help="don't open a desktop window")
    ap.add_argument("--color", help="colour preset name from vision_config.json")
    ap.add_argument("--verbose", action="store_true", help="show camera driver warnings")
    ap.add_argument("--log", metavar="LABEL", help="log every frame to CSV under this placement label")
    ap.add_argument("--log-dir", default=os.path.expanduser("~/report_data"), help="where CSV/summary go")
    ap.add_argument("--truth", metavar="X,Y", help="true object position in arm mm (localization test)")
    ap.add_argument("--note", default="", help="free text saved in the summary (e.g. 'camera 55 cm, taped')")
    ap.add_argument("--duration", type=float, help="stop automatically after this many seconds")
    args = ap.parse_args()

    cfg = load_config()
    obj_cfg = cfg["object"]
    if args.color:
        if args.color not in obj_cfg["color_presets"]:
            raise SystemExit("Unknown colour %r. Presets: %s" % (args.color, ", ".join(obj_cfg["color_presets"])))
        obj_cfg["active_color"] = args.color

    if not args.verbose:
        quiet_native_stderr()
    cap = open_camera(cfg)
    ok, frame = cap.read()
    h, w = frame.shape[:2]
    K, dist, lens_ok = load_intrinsics(w, h)
    if not lens_ok:
        print("NOTE: no camera_intrinsics.json yet -> using a rough lens guess. "
              "Run calibrate_lens.py for real accuracy.")
    detector = make_aruco_detector(cfg)
    pose = TablePose(cfg, K, dist)
    reach = ArmReach(cfg)
    grasp_z = float(cfg["arm"]["grasp_z_mm"])
    reach_band = reach.radial_band(grasp_z)
    plane_z = float(obj_cfg["plane_z_mm"])
    viewer = Viewer("Vision test", window=not args.no_window, web_port=args.web,
                    buttons=[("c", "Next colour"), ("m", "Mask"), ("s", "Snapshot"), ("q", "Quit")])

    logger = None
    if args.log:
        from vision_log import FrameLogger
        truth = [float(t) for t in args.truth.split(",")] if args.truth else None
        logger = FrameLogger(args.log, args.log_dir, pose.mat, truth, args.note)
    t_start = time.time()

    show_mask = False
    fps, t_prev, last_print = 0.0, time.time(), 0.0
    print("Running. Click the object to learn its colour; q to quit.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            now = time.time()
            fps = 0.9 * fps + 0.1 / max(1e-3, now - t_prev)
            t_prev = now
            presets = obj_cfg["color_presets"]
            active = obj_cfg["active_color"]

            # ---- events
            for ev in viewer.poll():
                if ev[0] == "click":
                    ranges, hsv = sample_hsv_range(frame, ev[1], ev[2])
                    presets["sampled"] = ranges
                    obj_cfg["active_color"] = active = "sampled"
                    disk = load_config()
                    disk["object"]["color_presets"]["sampled"] = ranges
                    disk["object"]["active_color"] = "sampled"
                    save_config(disk)
                    print("Learned colour HSV=%s -> preset 'sampled' (saved to vision_config.json)" % (hsv,))
                elif ev[0] == "key":
                    k = ev[1]
                    if k == "q":
                        raise KeyboardInterrupt
                    if k == "m":
                        show_mask = not show_mask
                    if k == "c":
                        names = list(presets)
                        obj_cfg["active_color"] = active = names[(names.index(active) + 1) % len(names)]
                        print("colour preset:", active)
                    if k == "s":
                        p = os.path.join(HERE, "snapshot_%s.jpg" % time.strftime("%H%M%S"))
                        cv2.imwrite(p, frame)
                        print("saved", p)

            # ---- markers -> camera pose
            corners, ids, _ = detector.detectMarkers(frame)
            fresh = pose.update(corners, ids)
            pose_live = pose.valid and (now - pose.last_ok) < POSE_STALE_S

            # ---- coloured object
            objects, mask = find_color_objects(frame, presets[active], obj_cfg["min_area_px"])
            vis = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR) if show_mask else frame.copy()

            if ids is not None:
                cv2.aruco.drawDetectedMarkers(vis, corners, ids, (0, 255, 0))
                for c, i in zip(corners, ids.flatten()):
                    e = pose.per_marker_err.get(int(i))
                    if e is not None:
                        cc = c.reshape(4, 2).mean(axis=0)
                        put_text(vis, "err %.1fpx" % e, (int(cc[0]) - 35, int(cc[1]) + 45),
                                 (0, 255, 0) if e < 3 else (0, 0, 255), 0.5)
            if pose.valid:
                draw_overlay(vis, pose, reach_band)

            line = None
            main_xy = None
            for n, o in enumerate(objects[:3]):
                u, v = o["center"]
                col = (0, 255, 255) if n == 0 else (0, 140, 255)
                cv2.drawContours(vis, [o["contour"]], -1, col, 2)
                cv2.drawMarker(vis, (int(u), int(v)), col, cv2.MARKER_CROSS, 18, 2)
                if pose.valid:
                    X, Y, _ = pose.pixel_to_world(u, v, plane_z)
                    ok_reach, why = reach.check(X, Y, grasp_z)
                    label = "X=%+.0f Y=%.0f mm  %s" % (X, Y, "reach OK" if ok_reach else why.upper())
                    put_text(vis, label, (int(u) + 18, int(v) - 14), (0, 255, 0) if ok_reach else (0, 0, 255), 0.65, 2)
                    if n == 0:
                        main_xy = (X, Y)
                        line = "object: X=%+.1f Y=%.1f mm (%s, %.0f px, round=%.2f)" % (
                            X, Y, "reach OK" if ok_reach else why, o["area"], o["circularity"])

            # ---- status text
            if pose_live:
                s = "markers %d  reproj %.1fpx  camera %.0f mm above mat" % (pose.n_used, pose.reproj, pose.cam_pos[2])
                put_text(vis, s, (15, 30), (0, 255, 0), 0.65, 2)
            elif pose.valid:
                put_text(vis, "markers hidden - using last camera position", (15, 30), (0, 200, 255), 0.65, 2)
            else:
                put_text(vis, "need %d+ mat markers in view (IDs %s)" % (pose.min_markers, sorted(pose.mat)),
                         (15, 30), (0, 0, 255), 0.65, 2)
            put_text(vis, "colour: %s   objects: %d   lens: %s   %.0f fps" % (
                active, len(objects), "calibrated" if lens_ok else "ROUGH GUESS", fps), (15, 58), (255, 255, 255), 0.55)
            put_text(vis, "click object = learn colour   c=colour  m=mask  s=snapshot  q=quit",
                     (15, vis.shape[0] - 15), (200, 200, 200), 0.5)
            viewer.show(vis)
            if logger:
                logger.log(ids, fresh, pose, main_xy)
            if args.duration and now - t_start >= args.duration:
                break

            if now - last_print > 1.0:
                last_print = now
                if line:
                    print(line)
                elif not pose.valid:
                    print("waiting for mat markers... (seeing ids: %s)" % (None if ids is None else sorted(ids.flatten().tolist())))
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        viewer.close()
        if logger:
            logger.close()


if __name__ == "__main__":
    main()
