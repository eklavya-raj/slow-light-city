"""Pixel checks of the renderer against exact predictions.

Run from the repo root:  python checks/render_checks.py
Needs lightspeed.exe (build.cmd), the baked street and Pillow. Renders into shots/phys/.

1. Aberration: a wall clock (a flat disc, r 0.8 m, at x = -8.454, y = 12, z = 66,
   facing +x) seen from (5, 12, 60) looking along -x, at rest, 0.5c and 0.9c with
   aberration only. Its left and right edges on its middle row and its top edge
   must land on the columns/rows an exact ray cast predicts (same camera model
   as city.frag, textbook aberration formula).
2. Length contraction: a bus passing at 0.8c seen from straight above, with
   contraction off and on. Its roof must shrink to 1/gamma = 0.6.
"""
import math
import os
import subprocess

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, "..")
EXE = os.path.join(BUILD, "lightspeed.exe")
OUT = os.path.join(BUILD, "shots", "phys")
W, H = 1920, 1080
fails = 0


def shot(name, *args):
    path = os.path.join(OUT, name)
    subprocess.run([EXE, "--mesh", "--sun", "180", "6", "--shot", path, "--w", str(W), "--h", str(H), "--hud", "0",
                    *map(str, args)], check=True, capture_output=True)
    return Image.open(path).convert("RGB").load()


def report(name, ok, detail):
    global fails
    fails += 0 if ok else 1
    print(("PASS " if ok else "FAIL ") + name + "  " + detail)


def jump(a, b):
    return sum(abs(p - q) for p, q in zip(a, b))


# 1. aberration ---------------------------------------------------------------
TH = math.tan(math.radians(20))           # fov 40
CAM, YAW = (5.0, 12.0, 60.0), math.radians(-90)
CLK, R = (-8.4544, 12.0, 66.0), 0.8  # assets/street/scene.bin
F = (math.sin(YAW), 0.0, math.cos(YAW))   # forward, and the way the camera runs
RT = (-F[2], 0.0, F[0])                   # right = forward x up
UP = (0.0, 1.0, 0.0)


def hits(px, row, b):
    nx = (px + 0.5) / W * 2 - 1
    ny = ((H - 1 - row) + 0.5) / H * 2 - 1
    d = [F[i] + nx * TH * W / H * RT[i] + ny * TH * UP[i] for i in range(3)]
    n = math.sqrt(sum(v * v for v in d))
    d = [v / n for v in d]
    if b > 0:
        co = sum(d[i] * F[i] for i in range(3))
        cw = (co - b) / (1 - b * co)
        perp = [d[i] - co * F[i] for i in range(3)]
        pl = math.sqrt(sum(v * v for v in perp))
        s = math.sqrt(max(1 - cw * cw, 0))
        d = [F[i] * cw + perp[i] / pl * s for i in range(3)]
    if d[0] >= 0:
        return False
    t = (CLK[0] - CAM[0]) / d[0]
    y, z = CAM[1] + d[1] * t, CAM[2] + d[2] * t
    return (y - CLK[1]) ** 2 + (z - CLK[2]) ** 2 <= R * R


os.makedirs(OUT, exist_ok=True)
for b in (0.0, 0.5, 0.9):
    px = shot(f"chk-ab-{b}.png", "--pos", *CAM, "--yaw", -90, "--fov", 40, "--beta", b, "--fx", 1,
              "--traffic", 0, "--spp", 16, "--t", 4000)
    # the predicted disc: scan a coarse grid for it, then its exact rows and columns
    cand = [(x, y) for y in range(0, H, 4) for x in range(0, W, 4) if hits(x, y, b)]
    cx = sorted(x for x, _ in cand)[len(cand) // 2]
    rows = [y for y in range(H) if hits(cx, y, b)]
    top, yc = rows[0], (rows[0] + rows[-1]) // 2
    cols = [x for x in range(W) if hits(x, yc, b)]
    # measured: the sharpest colour jump within 2 px of each predicted edge
    l = max(range(cols[0] - 2, cols[0] + 3), key=lambda x: jump(px[x - 1, yc], px[x, yc]))
    r = max(range(cols[-1] - 2, cols[-1] + 3), key=lambda x: jump(px[x, yc], px[x + 1, yc]))
    col = (cols[0] + cols[-1]) // 2
    t = max(range(top - 2, top + 3), key=lambda y: jump(px[col, y - 1], px[col, y]))
    ok = abs(l - cols[0]) <= 1 and abs(r - cols[-1]) <= 1 and abs(t - top) <= 1
    report(f"aberration at {b}c", ok,
           f"clock columns {l}-{r} (predicted {cols[0]}-{cols[-1]}), top row {t} (predicted {top})")

# 2. length contraction ---------------------------------------------------------
lengths = {}
for fx in (0, 16):
    px = shot(f"chk-top-{fx}.png", "--pos", 1.25, 80, 23.8, "--yaw", 0, "--pitch", -89.9, "--fov", 15,
              "--t", 195, "--fx", fx, "--carbeta", 0.8, "--spp", 16)
    # the roof has a thin light rim at its front and back end: per column, find those bright
    # lines and take the longest pair with the dark roof (under 76) between them
    runs = []
    for x in range(950, 972, 2):
        c = [sum(px[x, y]) / 3 for y in range(H)]
        rim = [y for y in range(4, H - 4) if c[y] - max(c[y - 4], c[y + 4]) > 12]
        best = 0
        for a in rim:
            for b in rim:
                if 150 < b - a < 1000:
                    inner = c[a + 3:b - 2]
                    if sum(v < 76 for v in inner) > 0.8 * len(inner):
                        best = max(best, b - a)
        runs.append(best)
    lengths[fx] = sorted(runs)[len(runs) // 2]
ratio = lengths[16] / lengths[0]
report("length contraction at 0.8c", abs(ratio - 0.6) < 0.01,
       f"bus roof {lengths[0]} px -> {lengths[16]} px, ratio {ratio:.3f} (expected 0.600)")

print("all passed" if fails == 0 else f"{fails} failed")
raise SystemExit(1 if fails else 0)
