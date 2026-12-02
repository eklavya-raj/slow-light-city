"""Street v2 layout: where every model goes along the avenue (x = 0), plus the wall clocks.

The avenue runs along +z. Facades stand on x = +-8 (true front of each model, so the loft's steps
stay on its own lot), the pavement is |x| 5..8, the kerb furniture sits at |x| <= 5.8 or against
the walls at |x| >= 7.4, so the running camera (x = -6.6) has a clear line. Cross streets with
traffic stay open at z = 0 and z = 160 (road |dz| < 5, corner pavements to |dz| = 8). The meshed
street covers z = -120..560; past that the generated city carries on.

Spots that need something here:
  clock 11 m from (-3, 10, 15)  -> on the corner building's facade (+x side) at z = 15, 10 m up
  grass and trees ahead-right of START looking 22 deg -> pocket park, +x side, z 31..70
  a tree just off the right edge, camera at (0, -9.7) -> corner tree at (-22, 5.6)
  clear view from PAVE to the bus lane               -> no parked cars on the -x kerb for z -12..48
  the lawn seen from the street                      -> no parked cars on the +x kerb along the park (z 24..74)
"""
import math

R, L = -math.pi / 2, math.pi / 2  # yaw that turns a model's front (+z) towards -x / +x
FACADE = 8.0
BLOCKS = [(-700.0, -8.0), (8.0, 152.0), (168.0, 1500.0)]
Z0, Z1 = -700.0, 1500.0  # the meshed city's length along the avenue
BACK = ['apart', 'nyc', 'hotel', 'block', 'office', 'sclater', 'apart', 'block', 'nyc', 'office', 'hotel', 'apart', 'block']  # under 33 m deep: fit a 30 m lot
CROSS = [0.0, 160.0]
PARK = (8.3, 33.0, 31.0, 70.0)  # x0, x1, z0, z1 (lawn)
PARK_BACK = 34.0                # facade line of the building behind the park
RUN_X = -6.6
VERGE = (5.4, 6.9, 176.0, 300.0)  # grass strip under the +x street trees (city.frag inVerge)

ROWS = {
    # (side, z start, direction, z limit): names, cycled
    (1, -8.0, -1, Z0): ['nyc', 'block', 'apart', 'loft', 'sclater', 'office'],
    (-1, -8.0, -1, Z0): ['apart', 'sclater', 'tower', 'nyc', 'block'],
    (1, 72.0, 1, 152.0): ['apart', 'hotel', 'nyc', 'block'],
    (-1, 8.0, 1, 152.0): ['block', 'loft', 'nyc', 'apart', 'sclater', 'office', 'nyc'],
    (1, 168.0, 1, Z1): ['nyc', 'apart', 'tower', 'block', 'sclater', 'loft', 'office', 'nyc', 'block', 'hotel', 'apart', 'sclater', 'nyc', 'block', 'loft'],
    (-1, 168.0, 1, Z1): ['apart', 'nyc', 'block', 'hotel', 'sclater', 'loft', 'nyc', 'office', 'block', 'apart', 'tower', 'nyc', 'sclater', 'block'],
}

CLOCKS = [  # side, z, height; moved to the nearest wall that can hold it
    (1, 15.0, 10.0), (1, -60.0, 11.0), (1, 100.0, 11.0), (1, 205.0, 12.0), (1, 300.0, 11.0), (1, 420.0, 12.0),
    (-1, -30.0, 11.0), (-1, 60.0, 12.0), (-1, 125.0, 10.0), (-1, 240.0, 12.0), (-1, 360.0, 11.0), (-1, 480.0, 12.0),
]


def place(name, side, z_lo, d, x_line=FACADE):
    """building whose local x-range starts at world z_lo (going +z); returns (inst, z_hi)."""
    xmin, xmax, front, pfront, height = d['xmin'], d['xmax'], d['front'], d['pfront'], d['height']
    w = xmax - xmin
    if side > 0:  # yaw R: local x -> world +z, local z -> world -x
        cz = z_lo - xmin
        x = x_line + front
        yaw = R
    else:         # yaw L: local x -> world -z
        cz = z_lo + xmax
        x = -x_line - front
        yaw = L
    face = side * (x_line + (front - pfront))  # where the main wall really is
    return (name, yaw, x, cz), (z_lo, z_lo + w, face, height)


def footprint(inst, dims):
    """world (x0, x1, z0, z1) of a placed building"""
    n, yaw, x, cz = inst
    d = dims[n]
    if yaw == R:  # local x -> world +z, local z -> world -x
        return (x - d['zmax'], x - d['zmin'], cz + d['xmin'], cz + d['xmax'])
    return (x + d['zmin'], x + d['zmax'], cz - d['xmax'], cz - d['xmin'])


def row(side, z0, direction, zlim, names, dims, out, walls):
    z = z0
    i = 0
    tries = 0
    while tries < len(names):
        n = names[i % len(names)]
        w = dims[n]['xmax'] - dims[n]['xmin']
        lo = z if direction > 0 else z - w
        hi = lo + w
        if (direction > 0 and hi > zlim) or (direction < 0 and lo < zlim):
            i += 1
            tries += 1
            continue
        tries = 0
        inst, wall = place(n, side, lo, dims[n])
        out.append(inst)
        walls.append((side,) + wall)
        z = hi + 0.1 if direction > 0 else lo - 0.1
        i += 1


def build(dims):
    out, walls = [], []
    # the corner building next to the park holds the 11 m clock (the scanned sclater has black backing that pokes out)
    inst, wall = place('nyc', 1, 8.0, dims['nyc'])
    out.append(inst)
    walls.append((1,) + wall)
    for (side, z0, d, zl), names in ROWS.items():
        row(side, z0, d, zl, names, dims, out, walls)
    # building behind the park, facing the avenue across the lawn
    inst, wall = place('block', 1, 48.0 - (dims['block']['xmax'] - dims['block']['xmin']) / 2, dims['block'], PARK_BACK)
    out.append(inst)
    walls.append((1,) + wall)

    # back rows on the parallel streets (roads every 40 m in x, see city.frag groundMat), facing the avenue,
    # skipping anything that would overlap a deep building in front of them
    rects = [footprint(i, dims) for i in out]
    for side in (1, -1):
        for k in range(10):
            xl = 45.0 + 40.0 * k
            names = BACK[k % 5:] + BACK[:k % 5]
            for a, b in ((Z0, -8.0), (8.0, 152.0), (168.0, Z1)):
                z, i = a, 0
                while True:
                    n = names[i % len(names)]
                    w = dims[n]['xmax'] - dims[n]['xmin']
                    if z + w > b:
                        break
                    cand, _ = place(n, side, z, dims[n], xl)
                    r = footprint(cand, dims)
                    if any(r[0] < q[1] - 0.3 and q[0] < r[1] - 0.3 and r[2] < q[3] - 0.3 and q[2] < r[3] - 0.3 for q in rects):
                        z += 3.0
                        continue
                    out.append(cand)
                    rects.append(r)
                    z += w + 0.1
                    i += 1

    # ---- clocks: a disc 0.12 m proud of the wall ----
    clocks = []
    for side, z, y in CLOCKS:
        best = None
        for dz in (0, 6, -6, 12, -12, 18, -18):
            for s, a, b, face, h in walls:
                if s == side and a + 2.0 < z + dz < b - 2.0 and h > y + 2.5 and abs(face) < 14:
                    best = (face - side * 0.12, y, z + dz, -side)
                    break
            if best:
                break
        if best:
            clocks.append(best)
    clocks.append((PARK_BACK + (dims['block']['front'] - dims['block']['pfront']) - 0.12, 10.0, 48.0, -1.0))

    # ---- props ----
    def clear(z, pad):
        return all(abs(z - c) > pad for c in CROSS)

    P = []
    for k in range(92):
        z = -692.0 + 24.0 * k
        if clear(z, 10):
            P.append(('lamp', 0.0, 5.3, z))
        if clear(z + 12, 10) and not (8 < z + 12 < 32):  # nothing between PAVE (-7, 20) and the bus lane
            P.append(('lamp', 0.0, -5.3, z + 12))
    for k in list(range(22)) + list(range(-19, 0)) + list(range(22, 51)):  # the original 22 first, then the longer avenue
        z = -110.0 + 32.0 * k
        if clear(z, 12) and not (-12 < z < 30) and not (24 < z < 72) and not (118 < z < 150):
            P.append(('oak1', 0.7 * k, 6.3, z))  # one tree: the 'oak' group's two smaller trees would stand in the parking lane
    for x, z in ((14, 34), (24, 40), (16, 52), (27, 60), (13, 64)):
        P.append(('oak', x * 0.37, float(x), float(z)))
    P.append(('bench', R, 9.6, 45.0))
    P.append(('oaks', 1.1, -28.0, 5.6))  # slides into view at half light speed (seen from (0, -9.7): 61 deg, canopy edge ~54 deg, just outside the 52 deg frame edge at rest; ~38 deg at 0.5c)
    P += [('hydrant', R, 5.45, 31.0), ('hydrant', L, -5.45, 77.0), ('hydrant', R, 5.45, 145.0), ('hydrant', L, -5.45, 230.0), ('hydrant', R, 5.45, 330.0)]
    P += [('bins', 0.0, -7.6, 90.0), ('bins', math.pi, -7.6, 250.0), ('bins', 0.0, -7.6, 410.0)]
    P += [('bins', 0.0, 7.45, -50.0), ('bins', math.pi, 7.45, 205.0), ('bins', 0.0, 7.45, 370.0)]
    P += [('bench', R, 7.1, 100.0), ('bench', R, 7.1, 260.0), ('bench', R, 7.1, 450.0)]
    P += [('busstop', R, 6.6, 132.0), ('bus', 0.0, 3.75, 136.0)]

    # parked cars: +x kerb faces +z, -x kerb faces -z
    cars = ['sedan', 'oldcar', 'p405', 'van', 'pickup', 'wagon']  # no Sprinter: its Mercedes star can't be taken off
    seed = [7]

    def rnd():
        seed[0] = (seed[0] * 1103515245 + 12345) & 0x7fffffff
        return seed[0] / 0x7fffffff

    for side, x, yaw, skip in ((1, 3.65, 0.0, [(24, 74), (118, 150)]), (-1, -3.65, math.pi, [(-12, 48)])):
        z = -118.0
        i = 0 if side > 0 else 3
        while z < 556:
            n = cars[i % len(cars)]
            ln = dims[n]['zmax'] - dims[n]['zmin']
            lo, hi = z, z + ln
            blocked = [s for s in skip if hi > s[0] and lo < s[1]] + [c for c in CROSS if hi > c - 12 and lo < c + 12]
            if blocked:
                z = max([s[1] for s in skip if hi > s[0] and lo < s[1]] + [c + 12 for c in CROSS if hi > c - 12 and lo < c + 12]) + 0.5
                continue
            i += 1
            if rnd() < 0.25:
                z += 7 + rnd() * 6
                continue
            P.append((n, yaw, x, z + ln / 2))
            z += ln + 1.0 + rnd() * 1.6
    # the longer avenue: same rule, its own sequence, so the parked cars stay where they were
    seed[0] = 11
    for side, x, yaw in ((1, 3.65, 0.0), (-1, -3.65, math.pi)):
        for z, zend in ((Z0, -130.0), (568.0, Z1 - 8)):
            i = 1 if side > 0 else 4
            while z < zend:
                n = cars[i % len(cars)]
                ln = dims[n]['zmax'] - dims[n]['zmin']
                i += 1
                if rnd() < 0.25:
                    z += 7 + rnd() * 6
                    continue
                P.append((n, yaw, x, z + ln / 2))
                z += ln + 1.0 + rnd() * 1.6
    return out + P, clocks
