"""Bakes the test street: Sketchfab models at real size, their materials and textures, and where each goes.

Writes assets/street/scene.bin, alb.raw (RGBA8 sRGB layers) and nrm.raw (RGB8 layers) for main.cpp,
which builds the BVHs itself. The street runs along +z at x=0 (the sim's main road): facades stand on
x = +-8, the pavement is |x| 5..8, parked cars sit at |x| = 3.6.

scene.bin, little endian:
  'LSMESH01', int32 nModels nInst nMat nTri albLayers albSize nrmLayers nrmSize
  nModels x (int32 firstTri, triCount)
  nTri x 25 float32: p0 p1 p2, n0 n1 n2, uv0 uv1 uv2, material
  nMat x 12 float32: base rgba, albLayer, nrmLayer, alpha (0 opaque 1 cutout 2 glass), class (-1 auto),
                     spec, coat, cutoff, kind (0 building 1 car 2 prop 3 tree)
  nInst x 5 float32: model, yaw (rad), x, y, z
  int32 nClocks, nClocks x 4 float32: wall x, height, z, facing (+-1 = which way along x it faces)
  int32 nMovers, nMovers x int32 model index of the moving traffic (bus first, then cars)
Layout: layout.py.
"""
import io
import os
import re
import struct
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from models import MODELS
from normalize import load
import layout

OUT = os.path.join(os.path.dirname(__file__), 'street')
ALB = 1024
NRM = 512
KIND = {'building': 0, 'car': 1, 'prop': 2, 'tree': 3}
# material classes, same numbers as city.frag
M_CONC, M_ASPH, M_BRICK, M_GLASS, M_PAINT, M_BLACK, M_GRASS, M_LEAF, M_METAL, M_WOOD, M_WHITE = range(11)

# ---------------- materials ----------------
GLASS = re.compile(r'glass|window|windshield|windscreen|lens|vitre|vidrio|cristal', re.I)
LEAF = re.compile(r'leaf|leaves|foliage|feuill', re.I)
BARK = re.compile(r'bark|trunk|wood|branch', re.I)
TYRE = re.compile(r'tire|tyre|rubber|pneu', re.I)
METAL = re.compile(r'chrome|metal|steel|iron|alu|rim|jante', re.I)
BRICK = re.compile(r'brick', re.I)
# car-brand badges come off (MAN, Chevrolet bowtie and lettering, Trail Boss); the tailgate's own part is only named after a logo bump
BADGE = re.compile(r'badge|bowtie|emblem|trunk_?logo|logo_?rear|logotrailboss', re.I)
GROUNDISH = re.compile(r'sidewalk|pavement|terrain|ground|shadow|floor_?plane', re.I)


def base_of(m):
    """base colour factor and texture info, also for the old specular-glossiness materials"""
    pbr = m.get('pbrMetallicRoughness', {})
    sg = m.get('extensions', {}).get('KHR_materials_pbrSpecularGlossiness')
    if sg and 'baseColorTexture' not in pbr:
        return sg.get('diffuseFactor', [1, 1, 1, 1]), sg.get('diffuseTexture')
    return pbr.get('baseColorFactor', [1, 1, 1, 1]), pbr.get('baseColorTexture')


def classify(m, kind, name):
    pbr = dict(m.get('pbrMetallicRoughness', {}))
    f0, t0 = base_of(m)
    pbr['baseColorFactor'] = f0
    if t0:
        pbr['baseColorTexture'] = t0
    if 'KHR_materials_pbrSpecularGlossiness' in m.get('extensions', {}):
        pbr.setdefault('metallicFactor', 0.0)
    f = pbr.get('baseColorFactor', [1, 1, 1, 1])
    mode = m.get('alphaMode', 'OPAQUE')
    met = pbr.get('metallicFactor', 1.0)
    rough = pbr.get('roughnessFactor', 1.0)
    has_tex = 'baseColorTexture' in pbr
    lum = 0.2126 * f[0] + 0.7152 * f[1] + 0.0722 * f[2]
    alpha, cls, spec, coat = 0, -1, 0.0, 0
    if mode == 'MASK' or (kind == 'tree' and mode != 'OPAQUE'):
        alpha = 1
    if GLASS.search(name) or (mode == 'BLEND' and f[3] < 0.95):
        return 2, M_GLASS, 0.3, 0
    if LEAF.search(name) or (kind == 'tree' and alpha == 1):
        return 1, M_LEAF, 0.0, 0
    if kind == 'tree' and BARK.search(name):
        return alpha, M_WOOD, 0.0, 0
    if TYRE.search(name):
        return alpha, M_BLACK, 0.02, 0
    if BRICK.search(name):
        return alpha, M_BRICK, 0.0, 0
    if kind == 'car':
        if not has_tex and lum < 0.03:
            return alpha, M_BLACK, 0.03, 0
        if METAL.search(name) or (met > 0.8 and rough < 0.3 and lum > 0.3):
            return alpha, M_METAL, 0.15, 0
        if rough < 0.45 and lum > 0.02:
            return alpha, -1, 0.05, 1  # car paint: auto class from colour, clear coat
        return alpha, -1, 0.02, 0
    if METAL.search(name):
        return alpha, M_METAL, 0.08, 0
    return alpha, cls, spec, coat


class TexPool:
    def __init__(self):
        self.alb, self.nrm, self.key = [], [], {}

    def add(self, g, uid, img, normal):
        if img is None:
            return -1
        k = (uid, img, normal)
        if k in self.key:
            return self.key[k]
        try:
            im = Image.open(io.BytesIO(g.image_bytes(img)))
            im.draft('RGB', (2048, 2048))
            if normal:
                a = np.asarray(im.convert('RGB').resize((NRM, NRM), Image.LANCZOS), np.uint8)
                self.nrm.append(a)
                idx = len(self.nrm) - 1
            else:
                a = np.asarray(im.convert('RGBA').resize((ALB, ALB), Image.LANCZOS), np.uint8)
                self.alb.append(a)
                idx = len(self.alb) - 1
        except Exception as e:
            print('  texture fail', uid, img, e)
            idx = -1
        self.key[k] = idx
        return idx


def main():
    os.makedirs(OUT, exist_ok=True)
    tex = TexPool()
    models, mats, tris = [], [], []
    dims, index = {}, {}
    used = set()
    for names in layout.ROWS.values():
        used |= set(names)
    used |= {'sclater', 'block', 'lamp', 'oak', 'oaks', 'hydrant', 'bins', 'bench', 'busstop', 'bus', 'sedan', 'oldcar', 'p405', 'van', 'pickup', 'wagon'}
    for n in sorted(used):
        cfg = MODELS[n]
        g, parts, lo, hi, s = load(n)
        # models bring their own ground (pavement slabs, shadow plates); the street has one already
        mats_j = g.j.get('materials', [])
        keep = []
        for p in parts:
            mname = mats_j[p['mat']].get('name', '') if p['mat'] >= 0 else ''
            ytop = p['P'][:, :, 1].max()
            span = np.ptp(p['P'][:, :, [0, 2]].reshape(-1, 2), axis=0).max()
            invisible = p['mat'] >= 0 and (base_of(mats_j[p['mat']])[0][3] < 0.05 or re.search(r'collision|collider|proxy', mname, re.I))
            if BADGE.search(p.get('node', '')) or BADGE.search(mname):
                print('  dropped badge', p.get('node', '')[:50], len(p['P']), 'tris')
                continue
            if invisible or GROUNDISH.search(mname) or (cfg['kind'] != 'building' and ytop < 0.12 and span > 0.8):
                print('  dropped ground part', mname, len(p['P']), 'tris')
                continue
            keep.append(p)
        parts = keep
        PP = np.concatenate([p['P'].reshape(-1, 3) for p in parts])
        # true extents for packing and the facade line; pfront = where the main wall is (steps stick out past it)
        dims[n] = dict(xmin=float(PP[:, 0].min()), xmax=float(PP[:, 0].max()), zmin=float(PP[:, 2].min()), zmax=float(PP[:, 2].max()),
                       front=float(PP[:, 2].max()), pfront=float(np.percentile(PP[:, 2], 99.7)), height=float(PP[:, 1].max()))
        mbase = len(mats)
        for mi, m in enumerate(g.j.get('materials', [])):
            f, btex = base_of(m)
            names = m.get('name', '') + ' ' + ' '.join(
                g.j['images'][g.texture_image(t['index'])].get('name', '') for t in [btex, m.get('normalTexture')]
                if t and g.texture_image(t.get('index')) is not None)
            alpha, cls, spec, coat = classify(m, cfg['kind'], names)
            al = tex.add(g, cfg['uid'], g.texture_image((btex or {}).get('index')), False)
            nl = tex.add(g, cfg['uid'], g.texture_image(m.get('normalTexture', {}).get('index')), True)
            mats.append([*f, al, nl, alpha, cls, spec, coat, m.get('alphaCutoff', 0.5), KIND[cfg['kind']]])
        # a default material for primitives without one
        mats.append([0.7, 0.7, 0.7, 1, -1, -1, 0, -1, 0, 0, 0.5, KIND[cfg['kind']]])
        mdef = len(mats) - 1
        first = sum(len(t) for t in tris)
        cnt = 0
        for p in parts:
            k = len(p['P'])
            mid = mbase + p['mat'] if p['mat'] >= 0 else mdef
            rec = np.concatenate([p['P'].reshape(k, 9), p['N'].reshape(k, 9), p['UV'].reshape(k, 6), np.full((k, 1), mid)], 1).astype(np.float32)
            tris.append(rec)
            cnt += k
        index[n] = len(models)
        models.append((first, cnt))
        print(f'{n:9s} {cnt:8,d} tris  {len(g.j.get("materials", [])):3d} mats  albedo layers so far {len(tex.alb)}')
    inst, clocks = layout.build(dims)
    T = np.concatenate(tris)
    with open(os.path.join(OUT, 'scene.bin'), 'wb') as f:
        f.write(b'LSMESH01')
        f.write(struct.pack('<8i', len(models), len(inst), len(mats), len(T), len(tex.alb), ALB, len(tex.nrm), NRM))
        for a, b in models:
            f.write(struct.pack('<2i', a, b))
        f.write(T.tobytes())
        f.write(np.array(mats, np.float32).tobytes())
        for n, yaw, x, z in inst:
            f.write(struct.pack('<5f', index[n], yaw, x, 0.0, z))
        f.write(struct.pack('<i', len(clocks)))
        for c in clocks:
            f.write(struct.pack('<4f', *c))
        movers = ['bus', 'sedan', 'p405', 'oldcar', 'van', 'wagon', 'pickup']  # bus first (no Sprinter: its Mercedes star is not a separate part)
        f.write(struct.pack('<i', len(movers)))
        f.write(struct.pack('<%di' % len(movers), *[index[n] for n in movers]))
    with open(os.path.join(OUT, 'alb.raw'), 'wb') as f:
        for a in tex.alb:
            f.write(a.tobytes())
    with open(os.path.join(OUT, 'nrm.raw'), 'wb') as f:
        for a in tex.nrm:
            f.write(a.tobytes())
    print(f'{len(models)} models, {len(inst)} placed, {len(T):,} triangles, {len(mats)} materials, '
          f'{len(tex.alb)} colour + {len(tex.nrm)} normal textures')
    zr = [z for _, _, _, z in inst]
    print('street from z', round(min(zr)), 'to', round(max(zr)), '|', len(clocks), 'clocks:', [tuple(round(v, 1) for v in c) for c in clocks])


if __name__ == '__main__':
    main()
