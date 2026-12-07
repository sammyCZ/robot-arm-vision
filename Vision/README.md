# Overhead camera vision

Coordinates everywhere are **arm coordinates in mm**, same as the calibration graph:
origin = centre of the arm base, +X right, +Y away from the arm, +Z up.

## 1. Print (`print/markers_letter.pdf` or `print/markers_a4.pdf`)
Print at **100% / Actual size**. The scale bar on page 1 must measure exactly 100 mm.
- Page 1: 4 mat markers (IDs 0-3). Cut on the dashed lines.
- Page 2: checkerboard for lens calibration. Tape it **flat** to cardboard or a book.

(Regenerate with `python3 make_marker_sheet.py` if you change marker size or IDs in the config.)

## 2. Build the board
1. Fix the arm and the calibration graph to the board. Run the Freenove 5-point calibration on the finished board.
2. Tape the 4 markers **outside the paper grid**, square to the grid, with the TOP arrow pointing **+Y (away from the arm)**.
   Rough spots (printed on each tile): ID0 (-150, 280), ID1 (150, 280), ID2 (150, 60), ID3 (-150, 60).
   Exact spots don't matter, but you must **measure** where each centre ended up.
3. Measure each marker centre (where the tick lines meet) in grid mm. Put the numbers in
   `vision_config.json` -> `aruco.mat_markers`.

## 3. Lens calibration (once, ~5 min)
```
python3 calibrate_lens.py            # or add --web 8080 to watch from the Mac's browser
```
Move the checkerboard around the whole picture (corners, edges, tilted). It snaps automatically
when the board is still and in a new spot. Writes `camera_intrinsics.json`. RMS < 1 px is fine.
(You can skip this when short on time. The test then uses a rough lens guess and is less accurate near the edges.)

## 4. Camera-only test (no arm movement)
```
python3 vision_test.py               # window on the Pi desktop
python3 vision_test.py --web 8080    # browser: http://<pi-ip>:8080
```
- The **magenta grid** must land on the printed grid lines. If it's off, a marker position is
  mis-measured. Markers with error > 3 px show their `err` in red.
- **Click the object** to learn its colour (saved as preset `sampled`). `m` shows the colour mask.
- Set `object.plane_z_mm` = height of the ball's **centre** above the mat (holder + radius).
- Check the printed X/Y against a ruler on the grid.

Keys: click = learn colour, `c` next colour preset, `m` mask, `s` snapshot, `q` quit.

The camera can be moved at any time: the position is recomputed from the markers every frame
(at least 2 markers must be visible).
