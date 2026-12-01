"""Prints size, triangle count, materials and textures of every downloaded model."""
import io
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from glb import Glb

root = os.path.join(os.path.dirname(__file__), 'sketchfab')
want = sys.argv[1:] or None
for d in sorted(os.listdir(root)):
    if not os.path.isdir(os.path.join(root, d)) or (want and not any(d.startswith(w) for w in want)):
        continue
    info = json.load(open(os.path.join(root, d, 'info.json'), encoding='utf8'))
    g = Glb(os.path.join(root, d, 'model.glb'))
    lo, hi, ntri = np.full(3, 1e30), np.full(3, -1e30), 0
    per = {}
    for t in g.triangles():
        P = t['P'].reshape(-1, 3)
        lo, hi = np.minimum(lo, P.min(0)), np.maximum(hi, P.max(0))
        ntri += len(t['P'])
        per[t['mat']] = per.get(t['mat'], 0) + len(t['P'])
    print(f"\n=== {info['name']} [{d[:8]}] {ntri:,} tris  size {np.round(hi - lo, 2)}  min {np.round(lo, 2)}")
    for mi, m in enumerate(g.j.get('materials', [])):
        pbr = m.get('pbrMetallicRoughness', {})
        bc = g.texture_image(pbr.get('baseColorTexture', {}).get('index'))
        nt = g.texture_image(m.get('normalTexture', {}).get('index'))
        f = [round(x, 2) for x in pbr.get('baseColorFactor', [1, 1, 1, 1])]
        sz = ''
        if bc is not None:
            try:
                sz = Image.open(io.BytesIO(g.image_bytes(bc))).size
            except Exception as e:
                sz = 'ERR ' + str(e)[:30]
        print(f"  m{mi:<3d} {m.get('name', '')[:34]:34s} tris {per.get(mi, 0):8,d}  bc {bc} {sz} n {nt}  f {f} met {pbr.get('metallicFactor', 1)} rough {pbr.get('roughnessFactor', 1)} {m.get('alphaMode', '')} {'emis' if m.get('emissiveTexture') or any(m.get('emissiveFactor', [0, 0, 0])) else ''}")
