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
  then for each mover: int32 nWheels, nWheels x (int32 model, float32 cx cy cz radius halfwidth)
Wheels are their own small models centred on the axle (steered ones turned straight), so the
shader can spin them on moving traffic; parked cars get them back as placed copies.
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

OUT = os.environ.get('BAKE_OUT') or os.path.join(os.path.dirname(__file__), 'street')
# BAKE_BUG=p405 keeps that model's invisible collision shell, the bug where the peugeot sat in a glass bubble
BUG = os.environ.get('BAKE_BUG', '')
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
# the parts that turn with each wheel ('node | material'), per vehicle
WHEELS = {
    'bus': r'^Circle\.0(39|38|36|07|30|29|27|26|25|23|22|21|09|04)_Material',
    'sedan': r'^Object_(259|253|247|241|261|255|249|243|21|19|17|15) \|',
    'p405': r'405_wheel',
    'oldcar': r'_wheel_0 |_disk_0 ',
    'van': r'^CG:W\d',
    'wagon': r'Tire1Mtl|Hubcap1Mtl',
    'pickup': r'NZT_tyres|NZT2_|discbrake',
}


def split_wheels(name, parts, mats_j):
    """body parts without the wheels, and each wheel as (part list centred on its axle, cx, cy, cz, r, hw)"""
    rx = re.compile(WHEELS[name])
    body, wp = [], []
    for p in parts:
        mname = mats_j[p['mat']].get('name', '') if p['mat'] >= 0 else ''
        (wp if rx.search(p.get('node', '') + ' | ' + mname) else body).append(p)
    allc = np.concatenate([p['P'].mean(1) for p in wp])
    zmid = (allc[:, 2].min() + allc[:, 2].max()) / 2
    groups = {}
    for p in wp:
        c = p['P'].mean(1)
        q = (c[:, 0] > 0).astype(int) * 2 + (c[:, 2] > zmid).astype(int)
        for k in range(4):
            sel = q == k
            if sel.any():
                groups.setdefault(k, []).append(dict(mat=p['mat'], P=p['P'][sel].copy(), N=p['N'][sel].copy(), UV=p['UV'][sel].copy(), node=p.get('node', '')))
    wheels = []
    for k in sorted(groups):
        g = groups[k]
        V = np.concatenate([p['P'].reshape(-1, 3) for p in g])
        ctr = V.mean(0)
        # the axle is the direction the wheel is thinnest in; a steered wheel's axle points off x
        ev, evec = np.linalg.eigh(np.cov((V - ctr).T))
        a = evec[:, 0]
        phi = np.arctan2(a[2], a[0])
        if phi > np.pi / 2:
            phi -= np.pi
        if phi < -np.pi / 2:
            phi += np.pi
        if abs(phi) > np.radians(1.5):
            c_, s_ = np.cos(phi), np.sin(phi)
            # turn about y by -phi so the axle lies along x
            R = np.array([[c_, 0, s_], [0, 1, 0], [-s_, 0, c_]])
            for p in g:
                p['P'] = (p['P'] - ctr) @ R.T + ctr
                p['N'] = p['N'] @ R.T
            V = np.concatenate([p['P'].reshape(-1, 3) for p in g])
            print(f'  {name} wheel {k}: steered {np.degrees(phi):.1f} deg, turned straight')
        lo, hi = V.min(0), V.max(0)
        cen = (lo + hi) / 2
        r = (hi[1] - lo[1]) / 2
        hw = (hi[0] - lo[0]) / 2
        if hi[2] - lo[2] > 2.3 * r or hw > 0.45:
            print(f'  WARNING {name} wheel {k} odd box', np.round(lo, 2), np.round(hi, 2))
        for p in g:
            p['P'] = p['P'] - cen
        wheels.append((g, float(cen[0]), float(cen[1]), float(cen[2]), float(max(r, (hi[2] - lo[2]) / 2)), float(hw)))
        print(f'  {name} wheel {k}: centre {np.round(cen, 2)}, r {r:.2f}, half width {hw:.2f}, {sum(len(p["P"]) for p in g)} tris')
    return body, wheels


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
    dims, index, wheelinfo, pts = {}, {}, {}, {}
    used = set()
    for names in layout.ROWS.values():
        used |= set(names)
    used |= {'sclater', 'block', 'lamp', 'oak', 'oak1', 'oaks', 'hydrant', 'bins', 'bench', 'busstop', 'bus', 'sedan', 'oldcar', 'p405', 'van', 'pickup', 'wagon'}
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
            if invisible and n == BUG and re.search(r'collision|collider|proxy', mname, re.I):
                keep.append(p)
                continue
            if invisible or GROUNDISH.search(mname) or (cfg['kind'] != 'building' and ytop < 0.12 and span > 0.8):
                print('  dropped ground part', mname, len(p['P']), 'tris')
                continue
            keep.append(p)
        parts = keep
        if cfg.get('only'):
            # a group of trees: keep one, with the leaves nearest its trunk, centred on that trunk
            trunks = {}
            for p in parts:
                c = p['P'].mean(1)
                if 'bark' in (mats_j[p['mat']].get('name', '') if p['mat'] >= 0 else '') and (c[:, 1] < 1.0).any():
                    trunks[p.get('node', '')] = c[c[:, 1] < 1.0][:, [0, 2]].mean(0)
            key = [k for k in trunks if cfg['only'] in k][0]
            names = list(trunks)
            T = np.array([trunks[k] for k in names])
            sel = []
            for p in parts:
                c = p['P'].mean(1)[:, [0, 2]].mean(0)
                if p.get('node', '') in trunks:
                    if p.get('node', '') == key:
                        sel.append(p)
                elif names[int(np.argmin(((T - c) ** 2).sum(1)))] == key:
                    sel.append(p)
            off = np.array([trunks[key][0], 0.0, trunks[key][1]])
            for p in sel:
                p['P'] = p['P'] - off
            parts = sel
            print(f'  {n}: kept {cfg["only"]} of {len(trunks)} trees, {sum(len(p["P"]) for p in parts)} tris')
        PP = np.concatenate([p['P'].reshape(-1, 3) for p in parts])
        # true extents for packing and the facade line; pfront = where the main wall is (steps stick out past it)
        dims[n] = dict(xmin=float(PP[:, 0].min()), xmax=float(PP[:, 0].max()), zmin=float(PP[:, 2].min()), zmax=float(PP[:, 2].max()),
                       front=float(PP[:, 2].max()), pfront=float(np.percentile(PP[:, 2], 99.7)), height=float(PP[:, 1].max()))
        wheels = []
        if n in WHEELS:
            parts, wheels = split_wheels(n, parts, mats_j)
        pts[n] = PP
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
        for k, (wg, cx, cy, cz, r, hw) in enumerate(wheels):
            first, cnt = sum(len(t) for t in tris), 0
            for p in wg:
                kk = len(p['P'])
                mid = mbase + p['mat'] if p['mat'] >= 0 else mdef
                tris.append(np.concatenate([p['P'].reshape(kk, 9), p['N'].reshape(kk, 9), p['UV'].reshape(kk, 6), np.full((kk, 1), mid)], 1).astype(np.float32))
                cnt += kk
            wheelinfo.setdefault(n, []).append((len(models), cx, cy, cz, r, hw))
            index[f'{n}#w{k}'] = len(models)
            models.append((first, cnt))
        print(f'{n:9s} {cnt:8,d} tris  {len(g.j.get("materials", [])):3d} mats  albedo layers so far {len(tex.alb)}')
    inst, clocks = layout.build(dims)
    # trees must not reach into parked cars (a low branch through a cab reads as a bug)
    cars = {'sedan', 'oldcar', 'p405', 'van', 'pickup', 'wagon', 'bus'}
    for tn_, ty, tx, tz in inst:
        if tn_ not in ('oak', 'oak1', 'oaks'):
            continue
        c_, s_ = np.cos(ty), np.sin(ty)
        V = pts[tn_][::7]
        W = np.stack([c_ * V[:, 0] + s_ * V[:, 2] + tx, V[:, 1], -s_ * V[:, 0] + c_ * V[:, 2] + tz], 1)
        for cn, cy_, cx_, cz_ in inst:
            if cn not in cars:
                continue
            d = dims[cn]
            if abs(cy_) > 1e-3 and abs(abs(cy_) - np.pi) > 1e-3:
                continue
            sx = 1 if abs(cy_) < 1e-3 else -1
            x0, x1 = sorted((cx_ + sx * d['xmin'], cx_ + sx * d['xmax']))
            z0, z1 = sorted((cz_ + sx * d['zmin'], cz_ + sx * d['zmax']))
            hit = (W[:, 0] > x0 - 0.15) & (W[:, 0] < x1 + 0.15) & (W[:, 2] > z0 - 0.15) & (W[:, 2] < z1 + 0.15) & (W[:, 1] < d['height'] + 0.25)
            if hit.any():
                print(f'  TREE OVER CAR: {tn_} at ({tx:.1f}, {tz:.1f}) reaches the {cn} at ({cx_:.1f}, {cz_:.1f}): {int(hit.sum())} points, lowest {W[hit, 1].min():.2f} m')
    # wheels back onto every placed car: world = R(yaw) p + T
    extra = []
    for n_, yaw, x, z in inst:
        for k, (wi, cx, cy, cz, r, hw) in enumerate(wheelinfo.get(n_, [])):
            c_, s_ = np.cos(yaw), np.sin(yaw)
            extra.append((f'{n_}#w{k}', yaw, x + c_ * cx + s_ * cz, cy, z - s_ * cx + c_ * cz))
    inst = [(a, b, c, 0.0, d) for a, b, c, d in inst] + extra
    T = np.concatenate(tris)
    with open(os.path.join(OUT, 'scene.bin'), 'wb') as f:
        f.write(b'LSMESH01')
        f.write(struct.pack('<8i', len(models), len(inst), len(mats), len(T), len(tex.alb), ALB, len(tex.nrm), NRM))
        for a, b in models:
            f.write(struct.pack('<2i', a, b))
        f.write(T.tobytes())
        f.write(np.array(mats, np.float32).tobytes())
        for n, yaw, x, y, z in inst:
            f.write(struct.pack('<5f', index[n], yaw, x, y, z))
        f.write(struct.pack('<i', len(clocks)))
        for c in clocks:
            f.write(struct.pack('<4f', *c))
        movers = ['bus', 'sedan', 'p405', 'oldcar', 'van', 'wagon', 'pickup']  # bus first (no Sprinter: its Mercedes star is not a separate part)
        f.write(struct.pack('<i', len(movers)))
        f.write(struct.pack('<%di' % len(movers), *[index[n] for n in movers]))
        for n in movers:
            w = wheelinfo.get(n, [])
            f.write(struct.pack('<i', len(w)))
            for wi, cx, cy, cz, r, hw in w:
                f.write(struct.pack('<i5f', wi, cx, cy, cz, r, hw))
    with open(os.path.join(OUT, 'alb.raw'), 'wb') as f:
        for a in tex.alb:
            f.write(a.tobytes())
    with open(os.path.join(OUT, 'nrm.raw'), 'wb') as f:
        for a in tex.nrm:
            f.write(a.tobytes())
    print(f'{len(models)} models, {len(inst)} placed, {len(T):,} triangles, {len(mats)} materials, '
          f'{len(tex.alb)} colour + {len(tex.nrm)} normal textures')
    zr = [z for _, _, _, _, z in inst]
    print('street from z', round(min(zr)), 'to', round(max(zr)), '|', len(clocks), 'clocks:', [tuple(round(v, 1) for v in c) for c in clocks])


if __name__ == '__main__':
    main()
