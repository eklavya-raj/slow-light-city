import math, random
random.seed(1)
ok = lambda name, cond, extra="": print(("PASS " if cond else "FAIL ") + name + ("  " + extra if extra else ""))

def gam(b): return 1/math.sqrt(1-b*b)

# 1. Aberration (shader: seen -> city) is the inverse of the textbook city -> seen map
#    cos th' = (cos th + b)/(1 + b cos th)  (Rindler; things crowd forward)
worst = 0
for _ in range(10000):
    b = random.uniform(0, .999); cs = random.uniform(-1, 1)
    cw = (cs - b)/(1 - b*cs)                      # shader
    back = (cw + b)/(1 + b*cw)                    # textbook forward map
    worst = max(worst, abs(back - cs))
ok("aberration is the inverse of cos th' = (cos th + b)/(1 + b cos th)", worst < 1e-9, f"max err {worst:.1e}")

# 2. Doppler: shader D = 1/(g(1 - b cos th_seen)) must equal textbook g(1 + b cos th_city)
worst = 0
for _ in range(10000):
    b = random.uniform(0, .999); cs = random.uniform(-1, 1)
    cw = (cs - b)/(1 - b*cs)
    worst = max(worst, abs(1/(gam(b)*(1-b*cs)) - gam(b)*(1+b*cw)) / (gam(b)*(1+b*cw)))
ok("Doppler 1/(g(1-b cos th')) == g(1+b cos th)", worst < 1e-9, f"max rel err {worst:.1e}")

# 3. Spectral radiance per wavelength scales D^5: Planck B_l(l*D, T)*D^5 == B_l(l, D*T) exactly
def planck(um, T):
    a = 14388/(um*T)
    return 0 if a > 700 else 1.191e8/(um**5*(math.exp(a)-1))
worst = 0
for _ in range(2000):
    D = random.uniform(.1, 15); um = random.uniform(.38, .77); T = random.uniform(250, 6000)
    lhs = planck(um*D, T)*D**5; rhs = planck(um, D*T)
    if rhs > 1e-30: worst = max(worst, abs(lhs-rhs)/rhs)
ok("B(l*D,T)*D^5 == B(l, D*T)  (a Doppler-shifted blackbody is a blackbody at D*T)", worst < 1e-9, f"max rel err {worst:.1e}")

# 4. Planck constants: c1 = 2hc^2 in W um^4 m^-2 sr^-1, c2 = hc/k in um K
h, c, k = 6.62607015e-34, 2.99792458e8, 1.380649e-23
ok("c1 = 2hc^2 = 1.191e8", abs(2*h*c*c*1e24/1.191e8 - 1) < 1e-3, f"{2*h*c*c*1e24:.4e}")
ok("c2 = hc/k = 14388 um K", abs(h*c/k*1e6/14388 - 1) < 1e-4, f"{h*c/k*1e6:.1f}")
# 5. SUNK: sunlight on a white diffuse surface has radiance B * (R_sun/1AU)^2
sunk = (6.957e8/1.495978707e11)**2
ok("SUNK = (R_sun/AU)^2 = Omega_sun/pi", abs(sunk/2.16e-5 - 1) < 0.01, f"{sunk:.3e}")

# 6. Sun on a moving car: receiver at velocity u, photon going along -sun:
#    nu' = g nu (1 - u.k) = g nu (1 + u.sun); irradiance per wavelength x D^3 (radiance D^5, solid angle D^-2)
b = .8; g = gam(b)
for name, cs in (("towards the sun", 1), ("away from the sun", -1)):
    print(f"     D_in {name}: {g*(1+b*cs):.3f}  (textbook sqrt((1+b)/(1-b))^{1 if cs>0 else -1} = {math.sqrt((1+b)/(1-b))**cs:.3f})")
# Moving source seen from the city: nu_obs = nu_src / (g (1 - u.n)), n = unit vector source -> observer = -d
ok("car coming straight at you at 0.8c: D_car = 3", abs(1/(g*(1+b*-1)) - 3) < 1e-9)

# 7. Terrell: light from straight across (n_x = 0.3 in the city frame) in the car frame
nx = .3; npx = (nx - b)/(1 - b*nx)
ok("Terrell: n'_x = (0.3-0.8)/(1-0.24) = -0.66 (leaves the rear face)", abs(npx + .658) < .002, f"{npx:.3f}")

print()
print("Some numbers:")
for b in (.5, .8, .9, .99):
    D0 = math.sqrt((1+b)/(1-b))
    print(f"  b={b}: gamma {gam(b):.3f}, D ahead {D0:.3f}, D^4 {D0**4:.0f}, D^5 {D0**5:.0f}, half-angle of the whole front hemisphere {math.degrees(math.acos(b)):.1f} deg")
print(f"  0.99c centre: 380-770 nm came from {0.38*14.107:.2f}-{0.77*14.107:.2f} um; 290 K x D = {290*14.107:.0f} K")
b = .99; g = gam(b)
for th in (35, 42.9, 51):
    D = 1/(g*(1 - b*math.cos(math.radians(th))))
    cw = (math.cos(math.radians(th)) - b)/(1 - b*math.cos(math.radians(th)))
    print(f"  0.99c, {th} deg off-axis: D {D:.3f}, light left as {380*D:.0f}-{770*D:.0f} nm, from {math.degrees(math.acos(cw)):.0f} deg in the city (0 = ahead)")
b = .5
for thp in (51.2,):
    cw = (math.cos(math.radians(thp)) - b)/(1 - b*math.cos(math.radians(thp)))
    print(f"  0.5c: the frame edge ({thp} deg, 16:9 at fov 70) shows city angle {math.degrees(math.acos(cw)):.0f} deg")
print(f"  fov 70 16:9 horizontal half-angle: {math.degrees(math.atan(math.tan(math.radians(35))*16/9)):.1f} deg")

print()
print("Moving-car lighting (same functions as city.frag):")
def norm(v):
    l = math.sqrt(sum(x*x for x in v)); return [x/l for x in v]
def dot(a, b): return sum(x*y for x, y in zip(a, b))
def toFrame(s, b):          # city.frag toFrame: source direction seen from a frame moving at b
    bl = math.sqrt(dot(b, b))
    if bl < 1e-12: return s
    nb = [x/bl for x in b]; c = dot(s, nb); c2 = (c + bl)/(1 + bl*c)
    perp = [s[i] - c*nb[i] for i in range(3)]; pl = math.sqrt(dot(perp, perp))
    if pl < 1e-6: return [x*math.copysign(1, c2) for x in nb]
    return [nb[i]*c2 + perp[i]/pl*math.sqrt(max(1 - c2*c2, 0)) for i in range(3)]
def reflect(d, n):
    k = 2*dot(d, n); return [d[i] - k*n[i] for i in range(3)]
def mirror(rd, n, b):       # what shade() + pixel() do for a moving mirror
    g = 1/math.sqrt(1 - dot(b, b))
    refl = toFrame(reflect(toFrame(rd, b), n), [-x for x in b])
    d_in = g*(1 + dot(b, refl))           # s.drefl: city -> car
    d_out = 1/(g*(1 + dot(b, rd)))        # car -> city, towards the eye
    return refl, d_in*d_out
worst = 0
for _ in range(2000):
    s = norm([random.gauss(0, 1) for _ in range(3)]); sp = random.uniform(0, .95); b = [x*sp for x in norm([random.gauss(0, 1) for _ in range(3)])]
    back = toFrame(toFrame(s, b), [-x for x in b]); worst = max(worst, max(abs(p - q) for p, q in zip(back, s)))
ok("toFrame(toFrame(s, b), -b) == s", worst < 1e-9, f"max err {worst:.1e}")
worst = 0
for _ in range(2000):
    d = norm([random.gauss(0, 1) for _ in range(3)]); sp = random.uniform(0, .95); b = [x*sp for x in norm([random.gauss(0, 1) for _ in range(3)])]
    g = 1/math.sqrt(1 - dot(b, b)); dc = toFrame(d, b)
    worst = max(worst, abs(g*(1 + dot(b, d)) - 1/(g*(1 - dot(b, dc)))))
ok("car/city ratio g(1 + b.d_city) == 1/(g(1 - b.d_car))", worst < 1e-9, f"max err {worst:.1e}")
worst_dir = worst_f = 0
for _ in range(2000):
    n = norm([random.gauss(0, 1), random.gauss(0, 1), 0]); t = [-n[1], n[0], 0.0]  # tangent to the mirror
    sp = random.uniform(0, .95); b = [x*sp for x in t]
    rd = norm([random.gauss(0, 1) for _ in range(3)])
    if dot(rd, n) > 0: rd = [-x for x in rd]
    refl, f = mirror(rd, n, b)
    worst_dir = max(worst_dir, max(abs(p - q) for p, q in zip(refl, reflect(rd, n)))); worst_f = max(worst_f, abs(f - 1))
ok("mirror sliding along itself: ordinary reflection, no colour change", worst_dir < 1e-9 and worst_f < 1e-9, f"dir err {worst_dir:.1e}, freq err {worst_f:.1e}")
for beta in (.5, .8):
    refl, f = mirror([0, 0, 1], [0, 0, -1], [0, 0, -beta])   # mirror coming straight at you
    ok(f"mirror approaching head-on at {beta}c: frequency x (1+b)/(1-b) = {(1+beta)/(1-beta):.3f} (Einstein 1905)", abs(f - (1+beta)/(1-beta)) < 1e-9, f"got {f:.4f}")
