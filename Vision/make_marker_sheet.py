#!/usr/bin/env python3
"""Make the printable PDFs: page 1 = the 4 mat ArUco markers + a 100 mm scale
bar, page 2 = the checkerboard for the one-time lens calibration.

Everything is drawn as vector shapes at exact millimetre sizes.
PRINT AT 100% / "ACTUAL SIZE" (not "fit to page").

    python3 make_marker_sheet.py            # writes print/markers_letter.pdf and print/markers_a4.pdf
"""
import argparse
import os

import cv2
from reportlab.lib.pagesizes import A4, letter
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas

from vision_common import HERE, load_config

TILE = 70.0     # cut-out square around each marker, mm
GAP = 12.0      # space between tiles, mm


def draw_marker(c, dictionary, marker_id, x, y, size):
    """Draw marker with its bottom-left at (x, y) mm. Row 0 of the bit image is the TOP."""
    bits = cv2.aruco.generateImageMarker(dictionary, marker_id, 6, borderBits=1)  # 6x6 cells incl. border
    n = bits.shape[0]
    cell = size / n
    c.setFillColorRGB(0, 0, 0)
    for r in range(n):
        for col in range(n):
            if bits[r, col] < 128:
                c.rect((x + col * cell) * mm, (y + (n - 1 - r) * cell) * mm, cell * mm, cell * mm, stroke=0, fill=1)


def draw_tile(c, dictionary, marker_id, x, y, size, place_hint):
    """Tile with bottom-left at (x, y): dashed cut line, marker, centre ticks, labels."""
    m = (TILE - size) / 2
    cx, cy = x + TILE / 2, y + TILE / 2
    # dashed cut line
    c.setStrokeColorRGB(0.6, 0.6, 0.6)
    c.setLineWidth(0.4)
    c.setDash(2 * mm, 1.5 * mm)
    c.rect(x * mm, y * mm, TILE * mm, TILE * mm, stroke=1, fill=0)
    c.setDash()
    draw_marker(c, dictionary, marker_id, x + m, y + m, size)
    # centre ticks in the outer margin (kept away from the marker's white quiet zone)
    c.setStrokeColorRGB(0, 0, 0)
    c.setLineWidth(0.5)
    t0 = size / 2 + 8           # start 8 mm from the marker edge
    t1 = TILE / 2               # run to the cut line
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        c.line((cx + dx * t0) * mm, (cy + dy * t0) * mm, (cx + dx * t1) * mm, (cy + dy * t1) * mm)
    # labels: top margin = orientation, bottom margin = id + suggested spot
    c.setFillColorRGB(0, 0, 0)
    c.setFont("Helvetica-Bold", 7)
    c.drawCentredString((cx - 14) * mm, (y + TILE - 5.2) * mm, "TOP")
    c.drawCentredString((cx + 14) * mm, (y + TILE - 5.2) * mm, "+Y  (away from arm)")
    p = c.beginPath()           # little arrow at the top centre
    p.moveTo(cx * mm, (y + TILE - 2.5) * mm)
    p.lineTo((cx - 1.6) * mm, (y + TILE - 5.5) * mm)
    p.lineTo((cx + 1.6) * mm, (y + TILE - 5.5) * mm)
    p.close()
    c.drawPath(p, stroke=0, fill=1)
    c.setFont("Helvetica-Bold", 8)
    c.drawCentredString((cx - 14) * mm, (y + 2.8) * mm, "ID %d" % marker_id)
    c.setFont("Helvetica", 6.5)
    c.drawCentredString((cx + 13) * mm, (y + 2.8) * mm, "near %s" % place_hint)


def page_markers(c, cfg, pw, ph):
    a = cfg["aruco"]
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, a["dictionary"]))
    size = float(a["marker_size_mm"])
    mats = {int(k): v for k, v in a["mat_markers"].items()}
    ids = sorted(mats)[:4]

    c.setFont("Helvetica-Bold", 14)
    c.drawString(15 * mm, (ph - 18) * mm, "Mat markers  (%s, %g mm)" % (a["dictionary"], size))
    c.setFont("Helvetica", 8.5)
    lines = [
        "1. Print at 100% / Actual size. Check the scale bar at the bottom with a ruler: it must be exactly 100 mm.",
        "2. Cut on the dashed lines. Tape each marker flat on the board, OUTSIDE the paper grid, square to the grid,",
        "   with its TOP arrow pointing to +Y (away from the arm). Don't put tape or shiny film over the black pattern.",
        "3. Measure each marker's CENTRE (where the tick lines meet) in grid mm, and enter it in vision_config.json.",
    ]
    for i, t in enumerate(lines):
        c.drawString(15 * mm, (ph - 26 - i * 4.4) * mm, t)

    total = 2 * TILE + GAP
    x0 = (pw - total) / 2
    y_top = ph - 50 - TILE
    # layout mirrors the board: IDs 0,1 far side (top), 3,2 near the arm (bottom)
    spots = [(x0, y_top), (x0 + TILE + GAP, y_top), (x0 + TILE + GAP, y_top - TILE - GAP), (x0, y_top - TILE - GAP)]
    for mid, (x, y) in zip(ids, spots):
        X, Y = mats[mid]
        draw_tile(c, dictionary, mid, x, y, size, "(%+d, %d)" % (X, Y))

    # 100 mm scale bar
    yb = y_top - TILE - GAP - 22
    xb = (pw - 100) / 2
    c.setLineWidth(0.8)
    c.line(xb * mm, yb * mm, (xb + 100) * mm, yb * mm)
    for i in range(11):
        h = 4 if i % 5 == 0 else 2.5
        c.line((xb + i * 10) * mm, yb * mm, (xb + i * 10) * mm, (yb + h) * mm)
    c.setFont("Helvetica", 7)
    c.drawCentredString((xb + 50) * mm, (yb - 5) * mm, "This bar must measure exactly 100 mm. If not, reprint at 100% / Actual size.")
    for i in (0, 50, 100):
        c.drawCentredString((xb + i) * mm, (yb + 5.5) * mm, str(i))


def page_checkerboard(c, cfg, pw, ph):
    cb = cfg["checkerboard"]
    cols, rows = cb["inner_cols"] + 1, cb["inner_rows"] + 1      # squares
    sq = float(cb["square_mm"])
    w, h = cols * sq, rows * sq
    x0, y0 = (pw - w) / 2, (ph - h) / 2 - 4
    c.setFillColorRGB(0, 0, 0)
    for r in range(rows):
        for col in range(cols):
            if (r + col) % 2 == 0:
                c.rect((x0 + col * sq) * mm, (y0 + r * sq) * mm, sq * mm, sq * mm, stroke=0, fill=1)
    c.setFont("Helvetica-Bold", 10)
    c.drawCentredString(pw / 2 * mm, (y0 + h + 7) * mm,
                        "Lens calibration board: %dx%d inner corners, %g mm squares" % (cb["inner_cols"], cb["inner_rows"], sq))
    c.setFont("Helvetica", 8)
    c.drawCentredString(pw / 2 * mm, (y0 + h + 3) * mm,
                        "Glue/tape FLAT onto cardboard or a book. Only needed once, ever (python3 calibrate_lens.py).")


def build(path, pagesize, cfg):
    pw, ph = pagesize[0] / mm, pagesize[1] / mm
    c = canvas.Canvas(path, pagesize=pagesize)
    c.setTitle("Robot arm vision markers")
    page_markers(c, cfg, pw, ph)
    c.showPage()
    page_checkerboard(c, cfg, pw, ph)
    c.showPage()
    c.save()
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paper", choices=["letter", "a4", "both"], default="both")
    args = ap.parse_args()
    cfg = load_config()
    out = os.path.join(HERE, "print")
    os.makedirs(out, exist_ok=True)
    if args.paper in ("letter", "both"):
        build(os.path.join(out, "markers_letter.pdf"), letter, cfg)
    if args.paper in ("a4", "both"):
        build(os.path.join(out, "markers_a4.pdf"), A4, cfg)


if __name__ == "__main__":
    main()
