"""Loads a model, scales it to real size, turns its front to +z, puts its base on y=0 and centres it.
Prints the resulting footprint when run directly."""
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from glb import Glb
from models import MODELS

ROOT = os.path.join(os.path.dirname(__file__), 'sketchfab')
YAW = {'+z': 0.0, '-z': np.pi, '+x': -np.pi / 2, '-x': np.pi / 2}


def model_path(uid):
    return glob.glob(os.path.join(ROOT, uid + '*', 'model.glb'))[0]


def load(name):
    cfg = MODELS[name]
    g = Glb(model_path(cfg['uid']))
    parts = list(g.triangles())
    P = np.concatenate([p['P'].reshape(-1, 3) for p in parts])
    # drop stray bits floating above or below the model: keep the vertical run of geometry
    # (64 height bins, no empty bin) that holds the median vertex
    h, e = np.histogram(P[:, 1], bins=64)
    k = np.searchsorted(e, np.median(P[:, 1])) - 1
    a = b = int(np.clip(k, 0, 63))
    while a > 0 and h[a - 1] > 0:
        a -= 1
    while b < 63 and h[b + 1] > 0:
        b += 1
    y0, y1 = e[a] - 1e-6, e[b + 1] + 1e-6
    if h[a:b + 1].sum() < 0.97 * len(P):  # not strays, the model really has gaps: keep it all
        y0, y1 = -np.inf, np.inf
    for p in parts:
        cy = p['P'][:, :, 1].mean(1)
        keep = (cy >= y0) & (cy <= y1)
        for key in ('P', 'N', 'UV'):
            p[key] = p[key][keep]
    parts = [p for p in parts if len(p['P'])]
    P = np.concatenate([p['P'].reshape(-1, 3) for p in parts])
    # robust bounds: ignore stray bits (a few per mille of vertices)
    lo = np.percentile(P, 0.3, axis=0)
    hi = np.percentile(P, 99.7, axis=0)
    kind, target = cfg['fit']
    ext = hi - lo
    ref = ext[1] if kind == 'h' else max(ext[0], ext[2])
    s = target / ref
    a = YAW[cfg['front']]
    # rotate so the front looks down +z: front dir f maps to +z
    c, si = np.cos(a), np.sin(a)
    R = np.array([[c, 0, si], [0, 1, 0], [-si, 0, c]])
    ctr = np.array([(lo[0] + hi[0]) / 2, P[:, 1].min(), (lo[2] + hi[2]) / 2])  # base: true lowest point, strays are gone
    for p in parts:
        p['P'] = ((p['P'] - ctr) * s) @ R.T
        p['N'] = p['N'] @ R.T
    P2 = np.concatenate([p['P'].reshape(-1, 3) for p in parts])
    lo2, hi2 = np.percentile(P2, 0.3, axis=0), np.percentile(P2, 99.7, axis=0)
    return g, parts, lo2, hi2, s


if __name__ == '__main__':
    for n in (sys.argv[1:] or MODELS):
        g, parts, lo, hi, s = load(n)
        print(f'{n:9s} scale {s:9.4f}  width x {hi[0] - lo[0]:6.2f}  height {hi[1] - lo[1]:6.2f}  depth z {hi[2] - lo[2]:6.2f}  front at z={hi[2]:6.2f}  tris {sum(len(p["P"]) for p in parts):,}')
