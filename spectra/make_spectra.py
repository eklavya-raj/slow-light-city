# builds the two tables city.frag uses for colour:
#  classes.bin  - measured reflectance of each material class, 64 knots from 0.30 to 16 um (log spaced)
#  rgb2spec.bin - jakob & hanika 2019 sigmoid coefficients for any rgb, fitted under our own sun + eye curves
# run: python make_spectra.py   (needs numpy)
import glob, os, struct
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
eco = os.path.join(here, 'ecostress')

KN, UMIN, UMAX = 64, 0.30, 16.0
knots = UMIN * (UMAX / UMIN) ** (np.arange(KN) / (KN - 1))

# class -> ecostress sample ids (see ecostress/ for the files)
CLASSES = [
    ('concrete', ['0598uuucnc', '0092uuu_cnc', '0397uuucnc', '0424uuucnc', '0432uuucnc']),
    ('asphalt', ['0095uuuasp', '0096uuuasp', '0674uuuasp', '0425uuuasp']),
    ('brick', ['0097uuubrk', '0412uuubrk', '0413uuubrk']),
    ('glass', ['0796uuugls']),
    ('paint', ['0385uuupnt', '0386uuupnt', '0407uuupnt', '0408uuupnt']),
    ('black', ['0402uuupnt', '0403uuupnt', '0405uuupnt', '0406uuupnt', '0833uuurbr']),
    ('grass', ['grass.jhu']),
    ('leaf', ['acer.rubrum']),
    ('metal', ['0384uuualm']),
    ('wood', ['0404uuuwod', '0410uuuwod']),
    ('white', ['0795uuurbr', '0834uuurbr']),
]


def load(path):
    xs, ys = [], []
    for line in open(path, encoding='latin-1'):
        p = line.split()
        if len(p) != 2:
            continue
        try:
            x, y = float(p[0]), float(p[1])
        except ValueError:
            continue
        xs.append(x)
        ys.append(y / 100.0)
    xs, ys = np.array(xs), np.array(ys)
    o = np.argsort(xs)
    return xs[o], ys[o]


def binned(x, y):
    # average every sample that falls in a knot's log-width bin, so fine lines dont alias
    li = np.log(x / UMIN) / np.log(UMAX / UMIN) * (KN - 1)
    out = np.full(KN, np.nan)
    for k in range(KN):
        m = np.abs(li - k) <= 0.5
        if m.sum() > 0:
            out[k] = y[m].mean()
        elif x[0] <= knots[k] <= x[-1]:
            out[k] = np.interp(knots[k], x, y)
    return out


def class_curve(ids):
    rows = []
    for f in sorted(glob.glob(os.path.join(eco, '*'))):
        if any(i in os.path.basename(f) for i in ids):
            rows.append(binned(*load(f)))
    a = np.array(rows)
    c = np.nanmean(a, axis=0)
    ok = ~np.isnan(c)
    c = np.interp(np.arange(KN), np.arange(KN)[ok], c[ok])  # hold the ends flat
    return np.clip(c, 0.0, 0.98), len(rows)


# ---- the simulator's own colour pipeline (same as city.frag / main.cpp) ----
def lobe(l, m, a, b):
    t = (l - m) / np.where(l < m, a, b)
    return np.exp(-0.5 * t * t)


def cmf(l):
    x = 1.056 * lobe(l, 599.8, 37.9, 31.0) + 0.362 * lobe(l, 442.0, 16.0, 26.7) - 0.065 * lobe(l, 501.1, 20.4, 26.2)
    y = 0.821 * lobe(l, 568.8, 46.9, 40.5) + 0.286 * lobe(l, 530.9, 16.3, 31.1)
    z = 1.217 * lobe(l, 437.0, 11.8, 36.0) + 0.681 * lobe(l, 459.0, 26.0, 13.8)
    return np.stack([x, y, z], -1)


def planck(um, T):
    return 1.191e8 / (um ** 5 * (np.exp(14388.0 / (um * T)) - 1.0))


lam = 380.0 + 10.0 * np.arange(40)
M = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])
A = M @ (cmf(lam) * planck(lam * 1e-3, 5778.0)[:, None]).T  # 3 x 40: spectrum -> rgb
white = A.sum(1)
A = A / white[:, None]


def rgb_of(spec40):
    return A @ spec40


tn = (lam - 380.0) / 400.0  # sigmoid works on this normalised wavelength


def sig(c):
    x = c[..., 0:1] * tn * tn + c[..., 1:2] * tn + c[..., 2:3]
    return 0.5 + 0.5 * x / np.sqrt(1.0 + x * x), x


def fit(target, c):
    for _ in range(40):
        s, x = sig(c)
        r = s @ A.T - target
        ds = 0.5 * (1.0 + x * x) ** -1.5
        J = np.stack([(ds * tn * tn) @ A.T, (ds * tn) @ A.T, ds @ A.T], -1)  # N,3(rgb),3(coef)
        JT = np.swapaxes(J, 1, 2)
        H = JT @ J + 1e-6 * np.eye(3)
        g = (JT @ r[..., None])[..., 0]
        c = c - np.linalg.solve(H, g[..., None])[..., 0]
        c = np.clip(c, -1e4, 1e4)
    s, _ = sig(c)
    return c, np.abs(s @ A.T - target).max(-1)


def smoothstep(u):
    return u * u * (3.0 - 2.0 * u)


R = 32
scale = smoothstep(smoothstep(np.arange(R) / (R - 1)))


def build_lut():
    lut = np.zeros((3, R, R, R, 3))  # [maxchan][z][y][x][coef]
    worst = 0.0
    xs, ys = np.meshgrid(np.arange(R) / (R - 1), np.arange(R) / (R - 1))  # [y][x]
    for i in range(3):
        start = R // 5
        for order in (range(start, R), range(start, -1, -1)):
            c = np.zeros((R * R, 3))
            for zi in order:
                z = scale[zi]
                t = np.zeros((R * R, 3))
                t[:, i] = z
                t[:, (i + 1) % 3] = xs.ravel() * z
                t[:, (i + 2) % 3] = ys.ravel() * z
                c, err = fit(t, c)
                lut[i, zi] = c.reshape(R, R, 3)
                if z > 0.02:
                    worst = max(worst, err.max())
    return lut, worst


if __name__ == '__main__':
    curves = []
    print('class      files  rgb at rest (sun-white)      0.40um 0.68um 0.80um 1.6um 2.2um 10um')
    for name, ids in CLASSES:
        c, n = class_curve(ids)
        curves.append(c)
        s40 = np.interp(lam * 1e-3, knots, c)
        rgb = rgb_of(s40)
        at = lambda u: np.interp(u, knots, c)
        print(f'{name:10s} {n:3d}   {rgb[0]:.3f} {rgb[1]:.3f} {rgb[2]:.3f}        '
              + ' '.join(f'{at(u):.3f}' for u in (0.40, 0.68, 0.80, 1.6, 2.2, 10.0)))
    curves = np.array(curves, np.float32)
    curves.tofile(os.path.join(here, 'classes.bin'))
    lut, worst = build_lut()
    lut = np.ascontiguousarray(lut.reshape(3 * R, R, R, 3), np.float32)
    lut.tofile(os.path.join(here, 'rgb2spec.bin'))
    print(f'classes.bin {curves.shape}, rgb2spec.bin {lut.shape}, worst rgb error {worst:.2e} (z > 0.02)')
