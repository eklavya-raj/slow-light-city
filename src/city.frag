#version 330

in vec2 vUv;
out vec4 fragColor;

uniform vec2 uRes;
uniform vec3 uCamPos;
uniform vec3 uCamF;
uniform vec3 uCamR;
uniform vec3 uCamU;
uniform float uTanHalf;
uniform vec3 uBeta;
uniform float uC;
uniform float uTime;
uniform int uFx;
uniform float uExposure;
uniform vec3 uWhite;
uniform vec3 uSun;
uniform float uSplit;
uniform int uRaw;
uniform int uSpp;
uniform float uCarBeta;
uniform int uTraffic;

const float CELL = 40.0;
const float LOT0 = 8.0;
const float LOT1 = 32.0;
const float SUNK = 2.16e-5;  // sun radius over 1 au, squared. trust
const int BANDS = 40;
const vec3 TOWER = vec3(0.0, 0.0, 600.0);
const float CLOUD_Y = 1400.0;

const int SKY = 0;
const int GROUND = 1;
const int WALL = 2;
const int ROOF = 3;
const int LEAF = 4;
const int BARK = 5;
const int METAL = 6;
const int PAINT = 7;
const int CARGLASS = 8;
const int SHAFT = 9;
const int POD = 10;
const int MAST = 11;
const int MOVER = 12;

// lanes  along z or x, offset, which way it drives
// cross streets run half a gap behind so nobody crashes at junctions lol
const float GAP = 80.0;
const int LANES = 6;
const vec3 LANE[6] = vec3[6](vec3(1.0, -1.25, 1.0), vec3(1.0, 1.25, -1.0),
                             vec3(0.0, 1.25, 1.0), vec3(0.0, -1.25, -1.0),
                             vec3(0.0, 161.25, 1.0), vec3(0.0, 158.75, -1.0));

int fx;

uint pcg(uint v) {
    uint s = v * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

// 3d value noise for the leaves
float h3(ivec3 i) {
    return float(pcg(uint(i.x) * 73856093u ^ uint(i.y) * 19349663u ^ uint(i.z) * 83492791u) & 65535u) / 65535.0;
}

float noise3(vec3 p) {
    ivec3 i = ivec3(floor(p));
    vec3 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(mix(h3(i), h3(i + ivec3(1, 0, 0)), f.x), mix(h3(i + ivec3(0, 1, 0)), h3(i + ivec3(1, 1, 0)), f.x), f.y),
               mix(mix(h3(i + ivec3(0, 0, 1)), h3(i + ivec3(1, 0, 1)), f.x), mix(h3(i + ivec3(0, 1, 1)), h3(i + ivec3(1, 1, 1)), f.x), f.y), f.z);
}

uint gSeed;
int gSample;
int gSamples;
float rnd() {
    gSeed = pcg(gSeed);
    return float(gSeed & 0xffffffu) / 16777216.0;
}

// cosine weighted direction round n, for soft light and ao
// the angle is spread across the pixel's samples so 16 of them cover the circle evenly
vec3 cosDir(vec3 n) {
    float r1 = (float(gSample) + rnd()) / float(max(gSamples, 1)), r2 = rnd();
    float ph = 6.2831853 * r1, r = sqrt(r2);
    vec3 t = normalize(cross(n, abs(n.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0)));
    vec3 b = cross(n, t);
    return normalize(t * cos(ph) * r + b * sin(ph) * r + n * sqrt(1.0 - r2));
}

float hash2(ivec2 c, uint salt) {
    return float(pcg(uint(c.x) * 1973u ^ uint(c.y) * 9277u ^ salt * 26699u) & 0xffffffu) / 16777216.0;
}

// tall ones get a podium and a tower set back 3 m, so the skyline isnt just boxes
float podium(ivec2 c, float bh) {
    return bh > 36.0 ? 14.5 + 6.0 * hash2(c, 5u) : 0.0;
}

bool building(ivec2 c, out float h) {
    h = 0.0;
    if (hash2(c, 1u) < 0.14) return false;
    float r = hash2(c, 2u);
    h = 14.0 + 90.0 * r * r;
    return true;
}

float vnoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = p - i;
    vec2 u = f * f * (3.0 - 2.0 * f);
    ivec2 c = ivec2(i);
    float a = hash2(c, 91u);
    float b = hash2(c + ivec2(1, 0), 91u);
    float d = hash2(c + ivec2(0, 1), 91u);
    float e = hash2(c + ivec2(1, 1), 91u);
    return mix(mix(a, b, u.x), mix(d, e, u.x), u.y);
}

float fbm(vec2 p, int oct) {
    float s = 0.0;
    float a = 0.5;
    float norm = 0.0;
    for (int i = 0; i < oct; i++) {
        s += a * vnoise(p);
        norm += a;
        p = p * 2.03 + vec2(17.1, 9.3);
        a *= 0.5;
    }
    return s / norm;
}

struct Hit {
    float t;
    vec3 n;
    int mat;
    ivec2 cell;
    int id;
    vec3 lp;
    vec3 mv;
    vec3 nr;
};

void take(inout Hit h, float t, vec3 n, int mat, ivec2 c, int id) {
    h.t = t;
    h.n = n;
    h.mat = mat;
    h.cell = c;
    h.id = id;
    h.lp = vec3(0.0);
    h.mv = vec3(0.0);
    h.nr = n;
}

bool box(vec3 ro, vec3 rd, vec3 lo, vec3 hi, out float tn, out vec3 n) {
    vec3 inv = 1.0 / rd;
    vec3 a = (lo - ro) * inv;
    vec3 b = (hi - ro) * inv;
    vec3 t0 = min(a, b);
    vec3 t1 = max(a, b);
    tn = max(max(t0.x, t0.y), t0.z);
    float tf = min(min(t1.x, t1.y), t1.z);
    n = vec3(0.0);
    if (tf < tn || tn <= 0.0) return false;
    if (tn == t0.x) n = vec3(-sign(rd.x), 0.0, 0.0);
    else if (tn == t0.y) n = vec3(0.0, -sign(rd.y), 0.0);
    else n = vec3(0.0, 0.0, -sign(rd.z));
    return true;
}

bool ball(vec3 ro, vec3 rd, vec3 c, float r, out float t) {
    vec3 oc = ro - c;
    float b = dot(oc, rd);
    float d = b * b - dot(oc, oc) + r * r;
    t = 0.0;
    if (d < 0.0) return false;
    t = -b - sqrt(d);
    return t > 0.0;
}

bool cyl(vec3 ro, vec3 rd, vec2 c, float r, float y0, float y1, out float t, out vec3 n) {
    vec2 oc = ro.xz - c;
    vec2 d = rd.xz;
    float a = dot(d, d);
    t = 0.0;
    n = vec3(0.0);
    if (a < 1e-9) return false;
    float b = dot(oc, d);
    float disc = b * b - a * (dot(oc, oc) - r * r);
    if (disc < 0.0) return false;
    t = (-b - sqrt(disc)) / a;
    if (t <= 0.0) return false;
    float y = ro.y + rd.y * t;
    if (y < y0 || y > y1) return false;
    vec2 p = oc + d * t;
    n = normalize(vec3(p.x, 0.0, p.y));
    return true;
}

bool ballN(vec3 ro, vec3 rd, vec3 c, float r, out float t) {
    vec3 oc = ro - c;
    float a = dot(rd, rd);
    float b = dot(oc, rd);
    float d = b * b - a * (dot(oc, oc) - r * r);
    t = 0.0;
    if (d < 0.0) return false;
    t = (-b - sqrt(d)) / a;
    return t > 0.0;
}

// tyre = short cylinder on the x axis, round side plus the flat face
// d doesnt have to be unit length (moving cars squash it)
bool wheel(vec3 o, vec3 d, vec3 c, float r, float hw, out float t, out vec3 n) {
    vec3 oc = o - c;
    vec2 q = oc.yz, e = d.yz;
    bool hit = false;
    t = 1e9;
    n = vec3(0.0);
    float a = dot(e, e);
    if (a > 1e-12) {
        float b = dot(q, e);
        float k = b * b - a * (dot(q, q) - r * r);
        if (k >= 0.0) {
            float tt = (-b - sqrt(k)) / a;
            if (tt > 0.0 && abs(oc.x + d.x * tt) <= hw) {
                t = tt;
                n = normalize(vec3(0.0, q + e * tt));
                hit = true;
            }
        }
    }
    if (abs(d.x) > 1e-9) {
        float sg = oc.x > 0.0 ? 1.0 : -1.0;
        float tt = (sg * hw - oc.x) / d.x;
        vec2 pp = q + e * tt;
        if (tt > 0.0 && tt < t && dot(pp, pp) <= r * r) {
            t = tt;
            n = vec3(sg, 0.0, 0.0);
            hit = true;
        }
    }
    return hit;
}

// leaf clump: march through the ball, leaves where the noise says so
// ragged edge with sky showing through instead of a perfect ball
bool leaves(vec3 ro, vec3 rd, vec3 c, float r, float tmax, out float t, out vec3 n) {
    vec3 oc = ro - c;
    float b = dot(oc, rd);
    float k = b * b - dot(oc, oc) + r * r;
    t = 0.0;
    n = vec3(0.0, 1.0, 0.0);
    if (k < 0.0) return false;
    float sk = sqrt(k);
    float t0 = max(-b - sk, 0.0), t1 = min(-b + sk, tmax);
    if (t0 >= t1) return false;
    float st = max((t1 - t0) / 14.0, 0.12);
    float tt = t0 + st * rnd();
    for (int i = 0; i < 16; i++) {
        if (tt > t1) break;
        vec3 p = ro + rd * tt;
        vec3 l = (p - c) / r;
        float f = 1.0 - dot(l, l) + 0.85 * (noise3(p * 1.25) - 0.5) + 0.45 * (noise3(p * 3.3) - 0.5);
        if (f > 0.2) {
            t = tt;
            n = normalize(l + 0.6 * (vec3(noise3(p * 2.1 + 5.0), noise3(p * 2.1 + 9.0), noise3(p * 2.1 + 13.0)) - 0.5));
            return true;
        }
        tt += st;
    }
    return false;
}

bool trafficRoad(bool alongZ, float road) {
    if (uTraffic == 0) return false;
    return alongZ ? road == 0.0 : (road == 0.0 || road == 160.0);
}

float smin(float a, float b, float k) {
    float h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
    return mix(b, a, h) - k * h * (1.0 - h);
}

float smax(float a, float b, float k) { return -smin(-a, -b, k); }

float sdRBox(vec3 p, vec3 b, float r) {
    vec3 q = abs(p) - b + r;
    return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0) - r;
}

// side profile of the cabin, z then y
const vec2 CAB[4] = vec2[4](vec2(-1.55, 0.97), vec2(1.02, 0.97), vec2(0.22, 1.47), vec2(-1.12, 1.47));

float cabHalf(float y) { return 0.80 - 0.13 * clamp((y - 0.97) / 0.5, 0.0, 1.0); }

float carCab(vec3 p) {
    float d = -1e9;
    for (int i = 0; i < 4; i++) {
        vec2 a = CAB[i], b = CAB[(i + 1) % 4];
        vec2 e = normalize(b - a);
        d = i == 0 ? dot(p.zy - a, vec2(e.y, -e.x)) : smax(d, dot(p.zy - a, vec2(e.y, -e.x)), 0.06);
    }
    return smax(d, abs(p.x) - cabHalf(p.y), 0.06);
}

float carBody(vec3 p) {
    float d = sdRBox(p - vec3(0.0, 0.66, 0.0), vec3(0.9, 0.33, 2.25), 0.16);
    // bonnet and boot slope down at the ends
    d = smax(d, dot(p - vec3(0.0, 0.93, 1.75), normalize(vec3(0.0, 1.0, 0.32))), 0.12);
    d = smax(d, dot(p - vec3(0.0, 0.95, -1.95), normalize(vec3(0.0, 1.0, -0.25))), 0.1);
    // wheel arches, only cut the outer skin
    vec2 wz = vec2(0.34, p.z > 0.0 ? 1.42 : -1.42);
    float arch = max(length(p.yz - wz) - 0.42, 0.52 - abs(p.x));
    d = smax(d, -arch, 0.03);
    return smin(d, carCab(p), 0.07);
}

float carTyre(vec3 p) {
    vec2 wz = vec2(0.34, p.z > 0.0 ? 1.42 : -1.42);
    vec2 w = vec2(length(p.yz - wz) - 0.25, abs(abs(p.x) - 0.76) - 0.03);
    return length(max(w, 0.0)) + min(max(w.x, w.y), 0.0) - 0.09;
}

float carSdf(vec3 p) { return min(carBody(p), carTyre(p)); }

// car or bus, x across y up z forward
bool vehicle(vec3 o, vec3 d, bool bus, inout float best, out vec3 bn, out int part) {
    bool hit = false;
    float t;
    vec3 n;
    bn = vec3(0.0, 1.0, 0.0);
    part = 0;
    if (bus) {
        if (box(o, d, vec3(-1.05, 0.35, -6.0), vec3(1.05, 3.2, 6.0), t, n) && t < best) {
            best = t; bn = n; part = 3; hit = true;
        }
        for (int w = 0; w < 4; w++) {
            vec3 wc = vec3((w & 1) == 0 ? 0.8 : -0.8, 0.5, (w & 2) == 0 ? 4.0 : -3.6);
            if (wheel(o, d, wc, 0.5, 0.16, t, n) && t < best) {
                best = t; bn = n; part = 2; hit = true;
            }
        }
        return hit;
    }
    // car is a distance field, march it inside its bounding box
    vec3 inv = 1.0 / d;
    vec3 ta = (vec3(-0.96, 0.0, -2.32) - o) * inv, tb = (vec3(0.96, 1.52, 2.32) - o) * inv;
    vec3 tn = min(ta, tb), tf = max(ta, tb);
    float t0 = max(max(tn.x, tn.y), max(tn.z, 0.0)), t1 = min(min(tf.x, tf.y), tf.z);
    if (t0 >= t1 || t0 >= best) return hit;
    float L = length(d);
    vec3 dn = d / L;
    float sd = t0 * L, se = min(t1, best) * L;
    for (int k = 0; k < 64; k++) {
        vec3 q = o + dn * sd;
        float dd = carSdf(q);
        if (dd < 0.002) {
            vec2 e = vec2(0.002, -0.002);
            bn = normalize(e.xyy * carSdf(q + e.xyy) + e.yyx * carSdf(q + e.yyx) + e.yxy * carSdf(q + e.yxy) + e.xxx * carSdf(q + e.xxx));
            best = sd / L;
            part = carTyre(q) < carBody(q) ? 2 : 0;
            hit = true;
            break;
        }
        sd += dd;
        if (sd > se) break;
    }
    return hit;
}

// moving cars  pretend the car is parked and tilt the ray instead
// ray dir plus car speed over c, then squash it by gamma
void testMovers(vec3 ro, vec3 rd, float t0, inout Hit h) {
    if (uTraffic == 0) return;
    bool delay = (fx & 8) != 0;
    float bu = clamp(uCarBeta, 0.0, 0.995);
    float gu = (fx & 16) != 0 ? 1.0 / sqrt(1.0 - bu * bu) : 1.0;
    float v = bu * uC;
    for (int L = 0; L < LANES; L++) {
        vec3 ln = LANE[L];
        bool alongZ = ln.x > 0.5;
        float sg = ln.z;
        float phase = alongZ ? 0.0 : GAP * 0.5;
        vec3 o = alongZ ? vec3(ro.x - ln.y, ro.y, ro.z) : vec3(ro.z - ln.y, ro.y, ro.x);
        vec3 dv = alongZ ? rd : rd.zyx;
        o.z -= sg * v * t0 + phase;
        if (delay) dv.z += sg * bu;
        float s0 = 0.0;
        float s1 = h.t;
        if (abs(dv.x) < 1e-7) {
            if (abs(o.x) > 1.35) continue;
        } else {
            float a = (-1.35 - o.x) / dv.x;
            float b = (1.35 - o.x) / dv.x;
            s0 = max(s0, min(a, b));
            s1 = min(s1, max(a, b));
        }
        if (abs(dv.y) < 1e-7) {
            if (o.y < 0.0 || o.y > 3.3) continue;
        } else {
            float a = -o.y / dv.y;
            float b = (3.3 - o.y) / dv.y;
            s0 = max(s0, min(a, b));
            s1 = min(s1, max(a, b));
        }
        if (s0 >= s1) continue;
        float a0 = o.z + dv.z * s0;
        float a1 = o.z + dv.z * s1;
        int k0 = int(ceil((min(a0, a1) - 13.0) / GAP));
        int k1 = int(floor((max(a0, a1) + 13.0) / GAP));
        int stepk = dv.z >= 0.0 ? 1 : -1;
        int kStart = stepk > 0 ? k0 : k1;
        int count = min(k1 - k0 + 1, 8);
        for (int j = 0; j < count; j++) {
            int k = kStart + stepk * j;
            ivec2 id = ivec2(L, k);
            if (hash2(id, 300u) < 0.3) continue;
            bool bus = hash2(id, 301u) < 0.22;
            float centre = float(k) * GAP + (hash2(id, 302u) - 0.5) * 12.0;
            vec3 lo = vec3(o.x, o.y, (o.z - centre) * gu);
            vec3 ld = vec3(dv.x, dv.y, dv.z * gu);
            if (sg < 0.0) {
                lo.xz = -lo.xz;
                ld.xz = -ld.xz;
            }
            float best = h.t;
            vec3 bn;
            int part;
            if (vehicle(lo, ld, bus, best, bn, part)) {
                vec3 nn = bn;
                if (sg < 0.0) nn.xz = -nn.xz;
                vec3 nrest = alongZ ? nn : nn.zyx;
                nn.z *= gu;
                nn = normalize(nn);
                take(h, best, alongZ ? nn : nn.zyx, MOVER, id, part + (bus ? 8 : 0));
                h.nr = nrest;
                h.lp = lo + ld * best;
                h.mv = (alongZ ? vec3(0.0, 0.0, sg) : vec3(sg, 0.0, 0.0)) * bu;
                break;
            }
        }
    }
}

void testCars(ivec2 c, vec2 o, vec3 ro, vec3 rd, inout Hit h) {
    float t;
    vec3 n;
    for (int i = 0; i < 8; i++) {
        if (hash2(c, uint(40 + i)) < 0.55) continue;
        bool alongZ = i < 4;
        float road = alongZ ? ((i & 2) == 0 ? o.x : o.x + CELL) : ((i & 2) == 0 ? o.y : o.y + CELL);
        if (trafficRoad(alongZ, road)) continue;
        float edge = (i & 2) == 0 ? 3.2 : CELL - 3.2;
        float s = (i & 1) == 0 ? 12.0 : 27.0;
        vec3 ctr = alongZ ? vec3(o.x + edge, 0.0, o.y + s) : vec3(o.x + s, 0.0, o.y + edge);
        vec3 lo = ro - ctr, ld = rd;
        if (!alongZ) {
            lo = lo.zyx;
            ld = ld.zyx;
        }
        bool flip = hash2(c, uint(60 + i)) < 0.5;
        if (flip) {
            lo.xz = -lo.xz;
            ld.xz = -ld.xz;
        }
        float best = h.t;
        vec3 bn;
        int part;
        if (vehicle(lo, ld, false, best, bn, part)) {
            if (flip) bn.xz = -bn.xz;
            vec3 nw = alongZ ? bn : bn.zyx;
            take(h, best, nw, MOVER, ivec2(c.x * 8 + i, c.y), part);
            h.lp = lo + ld * best;
        }
    }
}

void testCell(ivec2 c, vec3 ro, vec3 rd, float enter, float leave, inout Hit h) {
    vec2 o = vec2(c) * CELL;
    float bh;
    float t;
    vec3 n;
    float low = min(ro.y + rd.y * enter, ro.y + rd.y * leave);
    if (building(c, bh)) {
        float hb = podium(c, bh);
        if (hb > 0.0) {
            if (box(ro, rd, vec3(o.x + LOT0, 0.0, o.y + LOT0), vec3(o.x + LOT1, hb, o.y + LOT1), t, n) && t < h.t) take(h, t, n, n.y > 0.5 ? ROOF : WALL, c, 0);
            if (box(ro, rd, vec3(o.x + LOT0 + 3.0, hb, o.y + LOT0 + 3.0), vec3(o.x + LOT1 - 3.0, bh, o.y + LOT1 - 3.0), t, n) && t < h.t) take(h, t, n, n.y > 0.5 ? ROOF : WALL, c, 1);
        } else if (box(ro, rd, vec3(o.x + LOT0, 0.0, o.y + LOT0), vec3(o.x + LOT1, bh, o.y + LOT1), t, n) && t < h.t) take(h, t, n, n.y > 0.5 ? ROOF : WALL, c, 0);
        if (low < 7.6) {
            for (int i = 0; i < 4; i++) {
                vec2 lp = o + vec2(i & 1, i >> 1) * 27.4 + 6.3;
                if (cyl(ro, rd, lp, 0.11, 0.0, 7.0, t, n) && t < h.t) take(h, t, n, METAL, c, 0);
                if (ball(ro, rd, vec3(lp.x, 7.15, lp.y), 0.3, t) && t < h.t) take(h, t, normalize(ro + rd * t - vec3(lp.x, 7.15, lp.y)), METAL, c, 1);
            }
        }
    } else if (low < 12.0) {
        for (int i = 0; i < 4; i++) {
            vec2 jit = vec2(hash2(c, uint(10 + i)), hash2(c, uint(20 + i))) - 0.5;
            vec2 lp = o + vec2(i & 1, i >> 1) * 14.0 + 13.0 + jit * 4.0;
            float s = 0.8 + 0.5 * hash2(c, uint(30 + i));
            vec3 crown = vec3(lp.x, 6.2 * s, lp.y);
            vec3 k1 = crown + vec3(1.5, -0.7, 1.0) * s;
            vec3 k2 = crown + vec3(-1.3, -0.9, -1.2) * s;
            if (leaves(ro, rd, crown, 3.0 * s * 1.12, h.t, t, n) && t < h.t) take(h, t, n, LEAF, c, 0);
            if (leaves(ro, rd, k1, 2.3 * s * 1.12, h.t, t, n) && t < h.t) take(h, t, n, LEAF, c, 0);
            if (leaves(ro, rd, k2, 2.2 * s * 1.12, h.t, t, n) && t < h.t) take(h, t, n, LEAF, c, 0);
            vec3 k3 = crown + vec3(-0.6, 1.3, 1.4) * s;
            vec3 k4 = crown + vec3(1.2, 0.9, -1.5) * s;
            if (leaves(ro, rd, k3, 1.9 * s * 1.12, h.t, t, n) && t < h.t) take(h, t, n, LEAF, c, 0);
            if (leaves(ro, rd, k4, 1.8 * s * 1.12, h.t, t, n) && t < h.t) take(h, t, n, LEAF, c, 0);
            if (cyl(ro, rd, lp, 0.32 * s, 0.0, 5.5 * s, t, n) && t < h.t) take(h, t, n, BARK, c, 0);
        }
    }
    if (low < 1.8) testCars(c, o, ro, rd, h);
}

void testTower(vec3 ro, vec3 rd, inout Hit h) {
    vec2 oc = ro.xz - TOWER.xz;
    vec2 d = normalize(rd.xz + vec2(1e-7));
    float miss = abs(oc.x * d.y - oc.y * d.x);
    if (miss > 14.0) return;
    float t;
    vec3 n;
    ivec2 c = ivec2(0);
    if (cyl(ro, rd, TOWER.xz, 7.0, 0.0, 5.0, t, n) && t < h.t) take(h, t, n, SHAFT, c, 1);
    if (box(ro, rd, TOWER + vec3(-7.0, 4.99, -7.0), TOWER + vec3(7.0, 5.0, 7.0), t, n) && t < h.t && length(ro.xz + rd.xz * t - TOWER.xz) < 7.0) take(h, t, n, SHAFT, c, 1);
    if (cyl(ro, rd, TOWER.xz, 3.4, 0.0, 236.0, t, n) && t < h.t) take(h, t, n, SHAFT, c, 0);
    if (cyl(ro, rd, TOWER.xz, 0.7, 236.0, 300.0, t, n) && t < h.t) take(h, t, n, MAST, c, 0);
    vec3 pod = TOWER + vec3(0.0, 168.0, 0.0);
    if (ball(ro, rd, pod, 13.0, t) && t < h.t) take(h, t, normalize(ro + rd * t - pod), POD, c, 0);
    vec3 cap = TOWER + vec3(0.0, 212.0, 0.0);
    if (ball(ro, rd, cap, 5.5, t) && t < h.t) take(h, t, normalize(ro + rd * t - cap), POD, c, 1);
}

Hit trace(vec3 ro, vec3 rd, float tmax, float t0) {
    Hit h;
    take(h, tmax, vec3(0.0, 1.0, 0.0), SKY, ivec2(0), 0);
    if (rd.y < -1e-6) {
        float tg = -ro.y / rd.y;
        if (tg < h.t) take(h, tg, vec3(0.0, 1.0, 0.0), GROUND, ivec2(0), 0);
    }
    testTower(ro, rd, h);
    vec2 p = ro.xz / CELL;
    ivec2 c = ivec2(floor(p));
    vec2 d = rd.xz;
    vec2 ad = max(abs(d), vec2(1e-7));
    ivec2 st = ivec2(d.x >= 0.0 ? 1 : -1, d.y >= 0.0 ? 1 : -1);
    vec2 delta = CELL / ad;
    vec2 fr = p - vec2(c);
    vec2 next = vec2(st.x > 0 ? 1.0 - fr.x : fr.x, st.y > 0 ? 1.0 - fr.y : fr.y) * delta;
    float enter = 0.0;
    for (int i = 0; i < 256; i++) {
        if (enter > h.t) break;
        if (rd.y > 0.0 && ro.y + rd.y * enter > 110.0) break;
        float leave = min(next.x, next.y);
        testCell(c, ro, rd, enter, min(leave, h.t), h);
        if (next.x < next.y) {
            enter = next.x;
            next.x += delta.x;
            c.x += st.x;
        } else {
            enter = next.y;
            next.y += delta.y;
            c.y += st.y;
        }
    }
    testMovers(ro, rd, t0, h);
    return h;
}

struct Surf {
    bool sky;
    vec3 dir;
    vec3 rgb;
    float uvr;
    float irr;
    float sunTerm;
    float skyTerm;
    float bounce;
    float spec;
    vec3 refl;
    float temp;
    float fog;
    float ao;
    float canyon;
    float cloud;
    float cloudLit;
    float rcloud;
    float rcloudLit;
    vec3 mv;
    float din;
    bool rel;
    float drefl;
    bool rhit;
    bool coat;
    vec3 rrgb;
    float rirr;
    float rsun;
    float rsky;
    float rfog;
};

// light hitting a moving car, 7 dirs round the normal
// keep these tiny or the gpu cries, bigger arrays cost 5 ms
const int KS = 7;
float gDk[KS];
float gA[KS];
float gB[KS];
float gSumA;
float gSumB;
float gNSky;
float gNGround;

void skyGeom(vec3 dir, out float a, out float b) {
    float up = clamp(dir.y, 0.0, 1.0);
    float cs = max(dot(dir, uSun), 0.0);
    a = mix(0.30, 0.15, sqrt(up));
    b = 0.12 * (1.0 - up) * (1.0 - up) + 1.5 * pow(cs, 48.0);
}

// where a light looks from a moving frame
// cos th' = (cos th + b)/(1 + b cos th)
vec3 toFrame(vec3 s, vec3 b) {
    float bl = length(b);
    if (bl < 1e-6) return s;
    vec3 nb = b / bl;
    float c = dot(s, nb);
    float c2 = (c + bl) / (1.0 + bl * c);
    vec3 perp = s - c * nb;
    float pl = length(perp);
    if (pl < 1e-6) return nb * sign(c2);
    return nb * c2 + perp / pl * sqrt(max(1.0 - c2 * c2, 0.0));
}

void clouds(vec3 ro, vec3 rd, out float alpha, out float lit) {
    alpha = 0.0;
    lit = 1.0;
    if (rd.y <= 0.004) return;
    float t = (CLOUD_Y - ro.y) / rd.y;
    vec2 p = (ro.xz + rd.xz * t) / 1300.0 + vec2(uTime * 0.0015, uTime * 0.0006);
    float d = fbm(p, 5);
    float cov = smoothstep(0.50, 0.74, d);
    if (cov <= 0.0) return;
    float toward = fbm(p + uSun.xz * 0.06, 4);
    lit = clamp(1.05 - 2.2 * (toward - d) - 0.35 * cov, 0.4, 1.3);
    alpha = cov * smoothstep(0.004, 0.10, rd.y);
}

float cloudShadow(vec3 p) {
    float a;
    float l;
    clouds(p, uSun, a, l);
    return 1.0 - 0.55 * a;
}

void clockFace(vec2 q, float dist, inout Surf s) {
    // clock shows when its light left the wall
    float te = uTime - ((fx & 8) != 0 ? dist / uC : 0.0);
    float r = length(q);
    vec3 ink = vec3(0.03);
    s.rgb = vec3(0.92, 0.91, 0.86);
    s.uvr = 0.3;
    s.irr = 0.8;
    s.spec = 0.0;
    if (r > 3.1) {
        s.rgb = vec3(0.12, 0.11, 0.10);
        return;
    }
    float a = atan(q.x, q.y);
    float tick = abs(fract(a / 6.2831853 * 12.0 + 0.5) - 0.5);
    if (r > 2.55 && r < 2.95 && tick < 0.06) {
        s.rgb = ink;
        return;
    }
    float am = 6.2831853 * fract(te / 3600.0);
    vec2 dm = vec2(sin(am), cos(am));
    if (length(q - dm * clamp(dot(q, dm), 0.0, 2.2)) < 0.16) {
        s.rgb = ink;
        return;
    }
    float as = 6.2831853 * fract(te / 60.0);
    vec2 ds = vec2(sin(as), cos(as));
    if (length(q - ds * clamp(dot(q, ds), -0.5, 2.7)) < 0.08) {
        s.rgb = vec3(0.80, 0.06, 0.04);
        s.irr = 0.7;
        return;
    }
    if (r < 0.22) s.rgb = ink;
}

vec3 wallTone(int k) {
    vec3 pal[6] = vec3[6](vec3(0.66, 0.63, 0.57), vec3(0.74, 0.70, 0.62), vec3(0.82, 0.80, 0.74), vec3(0.44, 0.47, 0.50), vec3(0.72, 0.60, 0.44), vec3(0.34, 0.35, 0.37));
    return pal[k];
}

void glassMat(ivec2 win, inout Surf s) {
    float v = hash2(win, 77u);
    s.uvr = 0.04;
    if (v < 0.22) {
        s.rgb = vec3(0.62, 0.57, 0.48) * (0.8 + v);
        s.irr = 0.5;
        s.spec = 0.03;
    } else {
        s.rgb = vec3(0.05, 0.07, 0.09) * (0.8 + 0.5 * v);
        s.irr = 0.06;
        s.spec = 0.14;
    }
}

void shopMat(float u, float y, ivec2 c, int face, inout Surf s) {
    vec3 signs[5] = vec3[5](vec3(0.46, 0.13, 0.10), vec3(0.12, 0.30, 0.31), vec3(0.62, 0.48, 0.16), vec3(0.78, 0.76, 0.70), vec3(0.14, 0.19, 0.36));
    if (y < 0.45) {
        s.rgb = vec3(0.20, 0.19, 0.18);
        s.irr = 0.35;
        return;
    }
    if (y > 3.35) {
        // stone fascia, each shop gets its own sign board (or none)
        s.rgb = vec3(0.30, 0.29, 0.27) * (0.85 + 0.25 * fbm(vec2(u, y) * 2.0, 3));
        s.irr = 0.5;
        float bay = floor(u / 7.2);
        float bu = fract(u / 7.2) * 7.2;
        ivec2 bid = c * 64 + ivec2(int(bay), face);
        if (hash2(bid, 51u) < 0.7 && bu > 0.4 && bu < 6.8 && y > 3.5 && y < 4.25) {
            s.rgb = signs[int(hash2(bid, 52u) * 5.0)];
            s.irr = 0.6;
            // fake lettering: little 3x5 blocks per character, reads as text from the street
            float tw = 0.36 * (3.0 + floor(hash2(bid, 53u) * 6.0));
            float x0 = 3.6 - tw * 0.5;
            if (bu > x0 && bu < x0 + tw && y > 3.7 && y < 4.05) {
                float cx = (bu - x0) / 0.36;
                vec2 g = vec2(fract(cx) * 4.0, (y - 3.7) / 0.35 * 5.0);
                ivec2 gi = ivec2(floor(g));
                if (gi.x < 3 && h3(ivec3(gi, int(floor(cx)) + bid.x * 17 + bid.y * 131)) < 0.62) s.rgb = vec3(0.86, 0.84, 0.78);
            }
        }
        return;
    }
    float mull = abs(fract(u / 2.4 + 0.5) - 0.5) * 2.4;
    if (mull < 0.07 || y > 3.2 || y < 0.6) {
        s.rgb = vec3(0.12, 0.12, 0.13);
        s.irr = 0.3;
        return;
    }
    s.rgb = vec3(0.06, 0.07, 0.08);
    s.irr = 0.06;
    s.spec = 0.18;
}

void wallMat(vec3 p, vec3 n, ivec2 c, float dist, inout Surf s) {
    float bh;
    building(c, bh);
    int style = int(hash2(c, 4u) * 4.0);
    vec3 base = style == 1 ? vec3(0.43, 0.25, 0.19) : wallTone(int(hash2(c, 3u) * 6.0));
    vec3 side = cross(vec3(0.0, 1.0, 0.0), n);
    vec2 o = vec2(c) * CELL;
    vec3 center = vec3(o.x + 20.0, 0.0, o.y + 20.0) + n * 12.0;
    float u = dot(p - center, side);
    float y = p.y;
    int face = n.x > 0.5 ? 0 : (n.x < -0.5 ? 1 : (n.z > 0.5 ? 2 : 3));
    float grain = fbm(vec2(u * 0.45 + float(face) * 31.0, y * 0.45) + vec2(c) * 3.7, 4);
    // rain streaks down the walls
    float streak = fbm(vec2(u * 1.7 + float(face) * 13.0, y * 0.06) + vec2(c) * 5.1, 3);
    s.rgb = base * (0.84 + 0.26 * grain) * (0.86 + 0.2 * streak);
    float hb = podium(c, bh);
    bool tower = abs(dot(p - vec3(o.x + 20.0, 0.0, o.y + 20.0), n)) < 10.5;
    float top = tower ? bh : (hb > 0.0 ? hb : bh);
    float half = tower ? 8.3 : 11.3;
    s.uvr = 0.06;
    s.irr = 0.50;
    s.ao = mix(0.55, 1.0, smoothstep(0.0, 2.5, y));
    s.canyon = smoothstep(0.0, 60.0, y);
    vec2 q = vec2(u, y - 10.0);
    if (bh > 18.0 && length(q) < 3.4) {
        clockFace(q, dist, s);
        return;
    }
    if (y < 4.5) {
        shopMat(u, y, c, face, s);
        return;
    }
    if (y > top - 1.2) {
        s.rgb = base * (y > top - 0.25 ? 1.05 : 0.78);
        return;
    }
    if (abs(u) > half) return;
    float fl = (y - 4.5) / 3.6;
    float fy = fract(fl);
    if (fy < 0.03) {
        s.rgb *= 0.82;
        return;
    }
    if (style == 2) {
        float m = abs(fract(u / 1.6 + 0.5) - 0.5) * 1.6;
        if (fy > 0.74) {
            s.rgb = base * 0.85;
            return;
        }
        if (m < 0.05) {
            s.rgb = vec3(0.60, 0.62, 0.64);
            s.irr = 0.5;
            s.spec = 0.05;
            return;
        }
        s.rgb = vec3(0.05, 0.09, 0.11);
        s.irr = 0.05;
        s.uvr = 0.04;
        s.spec = 0.34;
        return;
    }
    if (style == 3) {
        float m = abs(fract(u / 2.0 + 0.5) - 0.5) * 2.0;
        if (m < 0.24 || fy > 0.86) {
            s.rgb = base * 1.05;
            return;
        }
        glassMat(ivec2(int(floor(u / 2.0)) + c.x * 31 + face * 7, int(floor(fl)) + c.y * 57), s);
        s.rgb *= 0.8;
        return;
    }
    float w = 24.0 / (style == 1 ? 6.0 : 7.0);
    float fw = fract((u + 12.0) / w);
    float x0 = style == 1 ? 0.30 : 0.20;
    float y0 = style == 1 ? 0.12 : 0.25;
    float y1 = 0.80;
    if (style == 1 && fy > y1 && fy < y1 + 0.07 && fw > x0 - 0.04 && fw < 1.0 - x0 + 0.04) {
        s.rgb = vec3(0.76, 0.73, 0.66);
        return;
    }
    if (fw > x0 && fw < 1.0 - x0 && fy > y0 && fy < y1) {
        float rimU = min(fw - x0, 1.0 - x0 - fw) * w;
        float rimV = min(fy - y0, y1 - fy) * 3.6;
        if (min(rimU, rimV) < 0.09) {
            s.rgb = style == 1 ? vec3(0.80, 0.78, 0.72) : vec3(0.18, 0.18, 0.19);
            s.irr = 0.45;
            return;
        }
        glassMat(ivec2(int(floor((u + 12.0) / w)) + c.x * 31 + face * 7, int(floor(fl)) + c.y * 57), s);
        // the window sits back in the wall, lintel throws a bit of shade
        s.rgb *= mix(0.55, 1.0, smoothstep(0.0, 0.45, (y1 - fy) * 3.6));
    }
}

float groundAO(vec3 p) {
    ivec2 c = ivec2(floor(p.xz / CELL));
    float dmin = 1e9;
    for (int j = -1; j <= 1; j++) {
        for (int i = -1; i <= 1; i++) {
            ivec2 q = c + ivec2(i, j);
            float bh;
            if (!building(q, bh)) continue;
            vec2 lo = vec2(q) * CELL + LOT0;
            vec2 hi = vec2(q) * CELL + LOT1;
            vec2 d = max(max(lo - p.xz, p.xz - hi), 0.0);
            dmin = min(dmin, length(d));
        }
    }
    return mix(0.45, 1.0, smoothstep(0.0, 3.0, dmin));
}

void groundMat(vec3 p, inout Surf s) {
    vec2 l = mod(p.xz, CELL);
    ivec2 c = ivec2(floor(p.xz / CELL));
    float bh;
    bool b = building(c, bh);
    float n1 = fbm(p.xz * 0.6, 3);
    s.ao = groundAO(p);
    if (l.x > 5.0 && l.x < 35.0 && l.y > 5.0 && l.y < 35.0) {
        float edge = min(min(l.x - 5.0, 35.0 - l.x), min(l.y - 5.0, 35.0 - l.y));
        if (edge < 0.25) {
            s.rgb = vec3(0.60, 0.58, 0.54);
            s.irr = 0.5;
            return;
        }
        if (b) {
            float joint = max(step(0.94, fract(l.x / 1.5)), step(0.94, fract(l.y / 1.5)));
            s.rgb = vec3(0.46, 0.44, 0.41) * (0.85 + 0.25 * n1) * (1.0 - 0.18 * joint);
            s.uvr = 0.08;
            s.irr = 0.45;
        } else if (edge < 1.8) {
            s.rgb = vec3(0.52, 0.47, 0.39) * (0.85 + 0.3 * n1);
            s.irr = 0.45;
        } else {
            s.rgb = mix(vec3(0.045, 0.15, 0.03), vec3(0.11, 0.24, 0.05), fbm(p.xz * 0.9, 3));
            s.uvr = 0.03;
            s.irr = 0.50;
        }
        return;
    }
    float grit = h3(ivec3(ivec2(floor(p.xz * 45.0)), 7)) * 0.5 + h3(ivec3(ivec2(floor(p.xz * 13.0)), 3)) * 0.5;
    s.rgb = vec3(0.15, 0.145, 0.14) * (0.78 + 0.36 * n1) * (0.9 + 0.2 * fbm(p.xz * 0.07, 3)) * (0.88 + 0.24 * grit);
    s.uvr = 0.05;
    s.irr = 0.10;
    float dx = min(l.x, CELL - l.x);
    float dz = min(l.y, CELL - l.y);
    bool alongZ = dx < 5.0;
    bool alongX = dz < 5.0;
    // tyres polish the lanes darker
    float lane = alongZ && !alongX ? dx : (alongX && !alongZ ? dz : 9.0);
    float track = 1.0 - 0.16 * (1.0 - smoothstep(0.0, 0.5, abs(abs(lane - 1.25) - 0.75)));
    s.rgb *= track;
    float wear = 0.45 * smoothstep(0.55, 0.85, fbm(p.xz * 0.9 + 17.0, 3));
    bool centre = (alongZ && !alongX && dx < 0.12 && fract(p.z / 8.0) < 0.5) || (alongX && !alongZ && dz < 0.12 && fract(p.x / 8.0) < 0.5);
    bool zebra = (alongZ && !alongX && dz > 5.6 && dz < 8.6 && dx < 4.4 && fract(p.x / 1.1) < 0.5) ||
                 (alongX && !alongZ && dx > 5.6 && dx < 8.6 && dz < 4.4 && fract(p.z / 1.1) < 0.5);
    if (centre) {
        s.rgb = mix(vec3(0.70, 0.60, 0.30) * (0.8 + 0.25 * n1), s.rgb, wear);
        s.irr = mix(0.6, 0.1, wear);
    }
    if (zebra) {
        s.rgb = mix(vec3(0.74, 0.73, 0.69) * (0.8 + 0.25 * n1), s.rgb, wear);
        s.irr = mix(0.6, 0.1, wear);
    }
}

void paintMat(vec3 p, vec3 n, ivec2 c, int id, inout Surf s) {
    vec3 cols[6] = vec3[6](vec3(0.72, 0.72, 0.70), vec3(0.03, 0.03, 0.035), vec3(0.45, 0.46, 0.48), vec3(0.55, 0.04, 0.03), vec3(0.06, 0.13, 0.42), vec3(0.85, 0.60, 0.04));
    s.rgb = cols[int(hash2(c, uint(60 + id)) * 6.0)];
    s.uvr = 0.05;
    s.irr = 0.5;
    s.spec = 0.12;
    if (p.y < 0.5) {
        s.rgb = vec3(0.06);
        s.spec = 0.02;
        return;
    }
    bool alongZ = id < 4;
    float endAxis = alongZ ? n.z : n.x;
    if (abs(endAxis) > 0.5 && p.y > 0.72 && p.y < 0.95) {
        vec2 o = vec2(c) * CELL;
        float across = alongZ ? p.x - o.x : p.z - o.y;
        float edge = (id & 2) == 0 ? 3.2 : CELL - 3.2;
        if (abs(abs(across - edge) - 0.6) < 0.22) {
            bool front = ((id & 2) == 0) == (endAxis > 0.0);
            s.rgb = front ? vec3(0.9, 0.9, 0.85) : vec3(0.62, 0.015, 0.01);
            s.spec = 0.0;
        }
    }
}

void moverGlass(inout Surf s) {
    s.rgb = vec3(0.03, 0.04, 0.05);
    s.irr = 0.05;
    s.uvr = 0.04;
    s.spec = 0.3;
}

// q is the hit point on the car itself
void moverMat(vec3 q, ivec2 id, int part, inout Surf s) {
    vec3 cols[6] = vec3[6](vec3(0.70, 0.70, 0.69), vec3(0.025, 0.025, 0.028), vec3(0.42, 0.43, 0.45), vec3(0.36, 0.03, 0.03), vec3(0.04, 0.07, 0.20), vec3(0.16, 0.17, 0.18));
    s.uvr = 0.05;
    s.irr = 0.5;
    s.spec = 0.12;
    bool bus = part >= 8;
    part &= 7;
    if (part == 2) {
        s.rgb = vec3(0.03);
        s.irr = 0.3;
        s.spec = 0.0;
        // alloy rims with spokes, otherwise its just black pucks
        vec2 wc = bus ? vec2(0.5, q.z > 0.0 ? 4.0 : -3.6) : vec2(0.34, q.z > 0.0 ? 1.42 : -1.42);
        vec2 rq = q.yz - wc;
        float rr = length(rq);
        if (!bus && abs(q.x) > 0.83 && rr < 0.22) {
            float a = atan(rq.y, rq.x);
            bool hole = rr > 0.07 && rr < 0.19 && abs(fract(a * 5.0 / 6.2831853) - 0.5) < 0.3;
            s.rgb = hole ? vec3(0.02) : vec3(0.48, 0.49, 0.5);
            s.spec = hole ? 0.0 : 0.1;
        } else if (bus && abs(abs(q.x) - 0.96) < 0.01 && rr < 0.28) {
            s.rgb = vec3(0.30, 0.31, 0.32);
            s.spec = 0.05;
        }
        return;
    }
    if (bus) {
        s.rgb = hash2(id, 303u) < 0.5 ? vec3(0.62, 0.05, 0.04) : vec3(0.05, 0.32, 0.30);
        if (q.y > 3.17) {
            s.rgb = vec3(0.80, 0.80, 0.78);
            return;
        }
        if (q.y < 0.6) {
            s.rgb = vec3(0.06);
            s.spec = 0.02;
            return;
        }
        bool front = q.z > 5.97;
        bool rear = q.z < -5.97;
        if (front || rear) {
            if (q.y > 0.75 && q.y < 1.0 && abs(abs(q.x) - 0.75) < 0.15) {
                s.rgb = front ? vec3(0.92, 0.92, 0.86) : vec3(0.62, 0.015, 0.01);
                s.spec = 0.0;
                return;
            }
            if (front && q.y > 2.62 && q.y < 3.0 && abs(q.x) < 0.85) {
                s.rgb = vec3(0.95, 0.55, 0.05);
                s.irr = 0.6;
                s.spec = 0.0;
                return;
            }
            if (q.y > (front ? 1.2 : 1.6) && q.y < 2.55 && abs(q.x) < 0.9) moverGlass(s);
            return;
        }
        if (q.y > 1.2 && q.y < 1.34) {
            s.rgb = vec3(0.88, 0.87, 0.82);
            return;
        }
        float m = abs(fract(q.z / 1.6 + 0.5) - 0.5) * 1.6;
        if (q.y > 1.55 && q.y < 2.75 && m > 0.08 && abs(q.z) < 5.6) moverGlass(s);
        return;
    }
    s.rgb = cols[int(hash2(id, 304u) * 6.0)];
    s.spec = 0.05;
    s.coat = true;
    float ax = abs(q.x);
    // glass above the belt line, minus the pillars
    if (q.y > 0.99 && q.y < 1.43) {
        float hw = cabHalf(q.y);
        bool sideF = ax > hw - 0.06;
        float fz = q.z - mix(1.02, 0.22, (q.y - 0.97) / 0.5);
        float rz = q.z - mix(-1.55, -1.12, (q.y - 0.97) / 0.5);
        bool pillar = sideF ? (fz > -0.12 || rz < 0.1 || abs(q.z + 0.38) < 0.06) : ax > hw - 0.14;
        if (!pillar && q.y > 1.02) {
            moverGlass(s);
            s.coat = false;
        }
        return;
    }
    // black plastic bumpers and sills
    if (q.y < 0.43 || (q.y < 0.52 && abs(q.z) > 2.0)) {
        s.rgb = vec3(0.035);
        s.spec = 0.0;
        s.coat = false;
        if (q.z > 2.1 && ax < 0.3 && q.y > 0.3) s.rgb = vec3(0.7, 0.7, 0.68);  // number plate
        return;
    }
    if (abs(q.z) > 2.0 && q.y > 0.66 && q.y < 0.84 && ax > 0.48 && ax < 0.84) {
        s.rgb = q.z > 0.0 ? vec3(0.85, 0.86, 0.84) : vec3(0.5, 0.02, 0.015);
        s.spec = 0.25;
        s.coat = false;
        return;
    }
    if (q.z > 2.1 && ax < 0.42 && q.y > 0.55 && q.y < 0.75) {
        s.rgb = vec3(0.03);  // grille
        s.coat = false;
        return;
    }
    // door shut lines
    if (ax > 0.82 && q.y > 0.48 && (abs(q.z - 0.32) < 0.012 || abs(q.z + 1.02) < 0.012 || abs(q.z + 0.38) < 0.012)) s.rgb *= 0.35;
}

void towerMat(vec3 p, vec3 n, int mat, int id, inout Surf s) {
    if (mat == SHAFT) {
        float band = step(0.93, fract(p.y / 18.0));
        s.rgb = vec3(0.80, 0.79, 0.76) * (0.88 + 0.2 * fbm(vec2(atan(n.x, n.z) * 6.0, p.y * 0.3), 3)) * (1.0 - 0.15 * band);
        s.irr = 0.5;
        if (id == 1) s.rgb = vec3(0.45, 0.43, 0.40);
        return;
    }
    if (mat == MAST) {
        s.rgb = fract(p.y / 8.0) < 0.5 ? vec3(0.75, 0.08, 0.05) : vec3(0.88, 0.88, 0.86);
        s.irr = 0.6;
        return;
    }
    float y = p.y - (id == 0 ? 168.0 : 212.0);
    if (abs(y) < (id == 0 ? 3.2 : 1.2)) {
        s.rgb = vec3(0.05, 0.08, 0.10);
        s.irr = 0.05;
        s.spec = 0.3;
    } else {
        s.rgb = vec3(0.86, 0.85, 0.82);
        s.irr = 0.6;
    }
}

void materialOf(Hit h, vec3 p, inout Surf s) {
    vec3 n = h.n;
    if (h.mat == GROUND) groundMat(p, s);
    else if (h.mat == WALL) wallMat(p, n, h.cell, h.t, s);
    else if (h.mat == ROOF) {
        s.rgb = vec3(0.30, 0.29, 0.27) * (0.75 + 0.45 * fbm(p.xz * 0.5, 3));
        s.irr = 0.30;
    } else if (h.mat == LEAF) {
        float tree = hash2(h.cell, uint(floor(p.x * 0.07) + floor(p.z * 0.07) * 7.0));
        s.rgb = mix(vec3(0.035, 0.11, 0.022), vec3(0.11, 0.20, 0.035), fbm(p.xz * 1.4 + p.y, 3)) * (0.8 + 0.4 * tree);
        s.uvr = 0.03;
        s.irr = 0.55;  // leaves bounce tons of infrared, this is why trees go pink
    } else if (h.mat == BARK) {
        s.rgb = vec3(0.16, 0.11, 0.07) * (0.7 + 0.6 * fbm(vec2(atan(n.x, n.z) * 3.0, p.y * 2.0), 3));
        s.irr = 0.35;
    } else if (h.mat == METAL) {
        s.rgb = h.id == 99 ? vec3(0.03) : vec3(0.17, 0.18, 0.19);
        s.irr = 0.3;
        s.spec = h.id == 99 ? 0.0 : 0.05;
    } else if (h.mat == PAINT) paintMat(p, n, h.cell, h.id, s);
    else if (h.mat == CARGLASS) {
        s.rgb = vec3(0.03, 0.04, 0.05);
        s.irr = 0.05;
        s.spec = 0.3;
    } else if (h.mat == MOVER) {
        moverMat(h.lp, h.cell, h.id, s);
        s.mv = h.mv;
    } else towerMat(p, n, h.mat, h.id, s);
}

Surf shade(vec3 ro, vec3 rd) {
    Surf s;
    s.sky = true;
    s.dir = rd;
    s.rgb = vec3(0.5);
    s.uvr = 0.05;
    s.irr = 0.4;
    s.sunTerm = 0.0;
    s.skyTerm = 0.0;
    s.bounce = 0.0;
    s.spec = 0.0;
    s.refl = vec3(0.0, 1.0, 0.0);
    s.temp = 290.0;
    s.fog = 0.0;
    s.ao = 1.0;
    s.canyon = 1.0;
    s.cloud = 0.0;
    s.cloudLit = 1.0;
    s.rcloud = 0.0;
    s.rcloudLit = 1.0;
    s.mv = vec3(0.0);
    s.din = 1.0;
    s.rel = false;
    s.drefl = 1.0;
    s.rhit = false;
    s.coat = false;
    s.rrgb = vec3(0.0);
    s.rirr = 0.0;
    s.rsun = 0.0;
    s.rsky = 0.0;
    s.rfog = 0.0;
    Hit h = trace(ro, rd, 6000.0, uTime);
    if (h.mat == SKY) {
        clouds(ro, rd, s.cloud, s.cloudLit);
        return s;
    }
    s.sky = false;
    vec3 p = ro + rd * h.t;
    vec3 n = h.n;
    materialOf(h, p, s);
    if (h.mat == LEAF) {
        // lumpy leaves, not perfect balls
        vec3 bump = vec3(fbm(p.xz * 1.9 + p.y, 3), fbm(p.yz * 1.9 + 3.1, 3), fbm(p.xy * 1.9 + 7.3, 3)) - 0.5;
        n = normalize(n + bump * 1.3);
        s.ao *= mix(0.45, 1.0, clamp(h.n.y * 0.5 + 0.6, 0.0, 1.0));
    }
    float tp = uTime - ((fx & 8) != 0 ? h.t / uC : 0.0);
    // soft shadows: the sun is a bit wide, jitter the shadow ray per sample
    vec3 j = cosDir(uSun);
    vec3 sd = normalize(uSun + (j - uSun * dot(j, uSun)) * 0.006);
    float lit = trace(p + n * 0.05, sd, 900.0, tp).mat == SKY ? cloudShadow(p) : 0.0;
    // one ao ray per sample, 16 samples average it out
    float occ = 1.0;
    if (length(h.mv) < 1e-5) {
        Hit ah = trace(p + n * 0.05, cosDir(n), 9.0, tp);
        occ = ah.mat == SKY ? 1.0 : (ah.mat == GROUND ? 0.75 : 0.35 + 0.45 * ah.t / 9.0);
    }
    // cars get lit in their own frame
    // shadow test stays in city frame, blocked is blocked
    vec3 nl = n;
    vec3 sunDir = uSun;
    float bm = length(h.mv);
    s.rel = h.mat == MOVER && (fx & 2) != 0 && bm > 1e-5;
    if (s.rel) {
        float gm = 1.0 / sqrt(1.0 - bm * bm);
        nl = h.nr;
        sunDir = toFrame(uSun, h.mv);
        s.din = gm * (1.0 + dot(h.mv, uSun));
        vec3 t1 = normalize(cross(nl, abs(nl.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0)));
        vec3 t2 = cross(nl, t1);
        gSumA = 0.0;
        gSumB = 0.0;
        gNSky = 0.0;
        gNGround = 0.0;
        for (int k = 0; k < KS; k++) {
            float a = 1.0471976 * float(k);
            vec3 dr = k == 0 ? nl : normalize(nl * 0.6427876 + (t1 * cos(a) + t2 * sin(a)) * 0.7660444);
            vec3 dc = toFrame(dr, -h.mv);
            gDk[k] = gm * (1.0 + dot(h.mv, dc));
            skyGeom(dc, gA[k], gB[k]);
            if (dc.y <= 0.0) gA[k] = -1.0;
            if (dr.y > 0.0) {
                float ra, rb;
                skyGeom(dr, ra, rb);
                gSumA += ra;
                gSumB += rb;
                gNSky += 1.0;
            } else {
                gNGround += 1.0;
            }
        }
    }
    float up = 0.55 + 0.45 * nl.y;
    s.sunTerm = max(dot(nl, sunDir), 0.0) * lit;
    s.skyTerm = up * s.ao * mix(0.6, 1.0, s.canyon) * occ;
    s.bounce = 0.22 * (1.0 - 0.5 * up) * s.ao * mix(0.5, 1.0, occ);
    s.refl = reflect(rd, n);
    if (s.rel) {
        float gm = 1.0 / sqrt(1.0 - bm * bm);
        vec3 rr = reflect(toFrame(rd, h.mv), nl);
        s.refl = toFrame(rr, -h.mv);
        s.drefl = gm * (1.0 + dot(h.mv, s.refl));
    }
    s.temp = 290.0 + 16.0 * s.sunTerm;
    s.fog = 1.0 - exp(-h.t / 1100.0);
    if (s.spec >= 0.14 || s.coat) {
        // glass and car paint: more mirror at grazing angles, and it actually reflects the city
        float cv = clamp(-dot(rd, n), 0.0, 1.0);
        s.spec = s.spec + ((s.coat ? 0.6 : 0.85) - s.spec) * pow(1.0 - cv, 5.0);
        if (!s.rel) {
            Hit rh = trace(p + n * 0.05, s.refl, 3000.0, tp);
            if (rh.mat != SKY) {
                Surf r = s;
                r.spec = 0.0;
                vec3 rp = p + n * 0.05 + s.refl * rh.t;
                materialOf(rh, rp, r);
                s.rhit = true;
                s.rrgb = r.rgb;
                s.rirr = r.irr;
                s.rsun = max(dot(rh.n, uSun), 0.0) * (trace(rp + rh.n * 0.05, uSun, 600.0, tp).mat == SKY ? 1.0 : 0.0);
                s.rsky = (0.55 + 0.45 * rh.n.y) * r.ao;
                s.rfog = 1.0 - exp(-(h.t + rh.t) / 1100.0);
            }
        }
    }
    if (s.spec > 0.2 && !s.rhit) clouds(p, s.refl, s.rcloud, s.rcloudLit);
    return s;
}

// planck in micrometres, c1 and c2 from the textbook
float planck(float um, float T) {
    float a = 14388.0 / (um * T);
    if (a > 85.0) return 0.0;
    float u2 = um * um;
    return 1.191e8 / (u2 * u2 * um * (exp(a) - 1.0));
}

// ozone eats basically everything below 0.3 um
float ozone(float um) {
    return smoothstep(0.285, 0.32, um);
}

float skyRadDisc(float um, float sunB, vec3 dir, bool disc) {
    float sun = SUNK * sunB * ozone(um);
    float up = clamp(dir.y, 0.0, 1.0);
    float ray = pow(0.45 / um, 4.0);
    float cs = dot(dir, uSun);
    float rad = sun * (ray * mix(0.30, 0.15, sqrt(up)) + 0.12 * (1.0 - up) * (1.0 - up) + 1.5 * pow(max(cs, 0.0), 48.0));
    if (disc && cs > 0.99996) rad += sunB * ozone(um);  // 0.99996 is how big the sun looks
    rad += 0.8 * planck(um, 255.0);  // cold sky glows at like 255 k
    return rad;
}

float skyRad(float um, float sunB, vec3 dir) {
    return skyRadDisc(um, sunB, dir, true);
}

float cloudRad(float sunL, float skyUp, float lit) {
    return sunL * 0.92 * lit + 0.35 * skyUp;
}

float refl(float l, vec3 c, float uvr, float irr) {
    float v = mix(c.b, c.g, smoothstep(470.0, 510.0, l));
    v = mix(v, c.r, smoothstep(565.0, 605.0, l));
    v = mix(uvr, v, smoothstep(360.0, 410.0, l));
    v = mix(v, irr, smoothstep(690.0, 760.0, l));
    v = mix(v, 0.08, smoothstep(2500.0, 4500.0, l));
    return v;
}

float emitted(float um, Surf s) {
    float sunB = planck(um, 5778.0);
    float sunL = SUNK * sunB * ozone(um);
    float skyUp = skyRad(um, sunB, vec3(0.0, 1.0, 0.0));
    if (s.sky) {
        float sk = skyRad(um, sunB, s.dir);
        return s.cloud > 0.0 ? mix(sk, cloudRad(sunL, skyUp, s.cloudLit), s.cloud) : sk;
    }
    float r = refl(um * 1000.0, s.rgb, s.uvr, s.irr);
    // sun looks bluer or redder to a moving car
    float sunDirect = sunL;
    float skyIn = skyUp;
    float groundIn = sunL;
    if (s.rel) {
        float us = um * s.din;
        sunDirect = SUNK * planck(us, 5778.0) * ozone(us) * s.din * s.din * s.din;
        // sky and ground from the car's view, as a ratio so parked cars look same
        // no sun disc here or the wheels get white dots
        float q = 0.45 / um;
        q *= q;
        float ds = sunL * (q * q * gSumA + gSumB) + gNSky * 0.8 * planck(um, 255.0);
        float dg = gNGround * sunL;
        float ns = 0.0, ng = 0.0;
        for (int k = 0; k < KS; k++) {
            float D = gDk[k];
            float u2 = um * D;
            float D2 = D * D;
            float sun2 = SUNK * planck(u2, 5778.0) * ozone(u2) * D2 * D2 * D;
            if (gA[k] >= 0.0) {
                float q2 = 0.45 / u2;
                q2 *= q2;
                ns += sun2 * (q2 * q2 * gA[k] + gB[k]);
                // cold sky glow is basically nothing below 2.5 um
                if (u2 > 2.5) ns += 0.8 * planck(u2, 255.0) * D2 * D2 * D;
            } else {
                ng += sun2;
            }
        }
        if (ds > 0.0) skyIn = skyUp * ns / ds;
        if (dg > 0.0) groundIn = sunL * ng / dg;
    }
    float L = r * (sunDirect * s.sunTerm + groundIn * s.bounce + 0.6 * s.skyTerm * skyIn);
    if (s.spec > 0.0) {
        vec3 rr = s.refl.y > 0.0 ? s.refl : normalize(vec3(s.refl.x, 0.02, s.refl.z));
        float ur = um * s.drefl;
        float sBr = s.rel ? planck(ur, 5778.0) : sunB;
        float sr = skyRad(ur, sBr, rr);
        if (s.rcloud > 0.0) {
            float sunLr = s.rel ? SUNK * sBr * ozone(ur) : sunL;
            float skyUpR = s.rel ? skyRad(ur, sBr, vec3(0.0, 1.0, 0.0)) : skyUp;
            sr = mix(sr, cloudRad(sunLr, skyUpR, s.rcloudLit), s.rcloud);
        }
        if (s.rel) sr *= pow(s.drefl, 5.0);
        if (s.rhit) {
            float rr2 = refl(um * 1000.0, s.rrgb, 0.05, s.rirr);
            sr = rr2 * (sunL * (s.rsun + 0.15) + 0.6 * s.rsky * skyUp) + 0.92 * planck(um, 295.0);
            sr = mix(sr, skyRad(um, sunB, normalize(vec3(s.refl.x, 0.03, s.refl.z))), s.rfog);
        }
        L += s.spec * sr;
    }
    L += 0.92 * planck(um, s.temp);
    vec3 hz = normalize(vec3(s.dir.x, 0.03, s.dir.z));
    return mix(L, skyRad(um, sunB, hz), s.fog);
}

float lobe(float l, float m, float a, float b) {
    float t = (l - m) / (l < m ? a : b);
    return exp(-0.5 * t * t);
}

// cie eye curves, wyman sloan shirley 2013 fit
vec3 cmf(float l) {
    float x = 1.056 * lobe(l, 599.8, 37.9, 31.0) + 0.362 * lobe(l, 442.0, 16.0, 26.7) - 0.065 * lobe(l, 501.1, 20.4, 26.2);
    float y = 0.821 * lobe(l, 568.8, 46.9, 40.5) + 0.286 * lobe(l, 530.9, 16.3, 31.1);
    float z = 1.217 * lobe(l, 437.0, 11.8, 36.0) + 0.681 * lobe(l, 459.0, 26.0, 13.8);
    return vec3(x, y, z);
}

// aces tonemap, everyone uses this one ngl
vec3 aces(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

vec3 pixel(vec2 frag) {
    fx = frag.x < uSplit * uRes.x ? 0 : uFx;
    vec2 ndc = frag / uRes * 2.0 - 1.0;
    float aspect = uRes.x / uRes.y;
    vec3 seen = normalize(uCamF + ndc.x * uTanHalf * aspect * uCamR + ndc.y * uTanHalf * uCamU);

    float b = length(uBeta);
    float g = 1.0 / sqrt(max(1.0 - b * b, 1e-8));
    vec3 nv = b > 1e-5 ? uBeta / b : vec3(0.0, 0.0, 1.0);
    float co = dot(seen, nv);
    vec3 world = seen;
    if ((fx & 1) != 0 && b > 1e-5) {
        // where the light really came from in the city
        float cw = (co - b) / (1.0 - b * co);
        vec3 perp = seen - co * nv;
        float pl = length(perp);
        vec3 ph = pl > 1e-6 ? perp / pl : vec3(0.0);
        world = nv * cw + ph * sqrt(max(1.0 - cw * cw, 0.0));
    }
    // doppler, over 1 means bluer
    float D = b > 1e-5 ? 1.0 / (g * (1.0 - b * co)) : 1.0;

    Surf s = shade(uCamPos, world);

    bool shift = (fx & 2) != 0;
    bool bright = (fx & 4) != 0;
    // extra doppler bc the car is moving too
    float Dt = D;
    Surf rs = s;
    rs.rel = false;
    rs.din = 1.0;
    rs.drefl = 1.0;
    float bm = length(s.mv);
    if (bm > 1e-5) {
        float gm = 1.0 / sqrt(1.0 - bm * bm);
        Dt *= 1.0 / (gm * (1.0 + dot(s.mv, world)));
    }
    float k = shift ? Dt : 1.0;
    vec3 xyz = vec3(0.0);
    vec3 rest = vec3(0.0);
    // 40 wavelengths, 380 to 770 nm
    for (int i = 0; i < BANDS; i++) {
        float l = 380.0 + 10.0 * float(i);
        vec3 w = cmf(l);
        xyz += w * emitted(l * 0.001 * k, s);
        if (shift && !bright) rest += w * emitted(l * 0.001, rs);
    }
    if (bright) xyz *= shift ? pow(Dt, 5.0) : pow(Dt, 4.0);
    if (shift && !bright) xyz *= rest.y / max(xyz.y, 1e-20);

    mat3 toRgb = mat3(3.2406, -0.9689, 0.0557, -1.5372, 1.8758, -0.2040, -0.4986, 0.0415, 1.0570);
    return max(toRgb * xyz / uWhite, 0.0);
}

vec2 sampleOffset(int i, int n) {
    if (n == 1) return vec2(0.0);
    if (n == 4) {
        vec2 rg[4] = vec2[4](vec2(0.125, 0.375), vec2(-0.375, 0.125), vec2(0.375, -0.125), vec2(-0.125, -0.375));
        return rg[i];
    }
    int side = int(sqrt(float(n)) + 0.5);
    return (vec2(i % side, i / side) + 0.5) / float(side) - 0.5;
}

void main() {
    int n = max(uSpp, 1);
    vec3 lin = vec3(0.0);
    vec3 col = vec3(0.0);
    for (int i = 0; i < n; i++) {
        gSeed = pcg(uint(gl_FragCoord.x) * 1973u ^ uint(gl_FragCoord.y) * 9277u ^ uint(i + 1) * 26699u);
        gSample = i;
        gSamples = n;
        vec3 c = pixel(gl_FragCoord.xy + sampleOffset(i, n));
        lin += c;
        col += aces(c * uExposure);
    }
    lin /= float(n);
    col /= float(n);
    if (uRaw == 1) {
        fragColor = vec4(dot(lin, vec3(0.2126, 0.7152, 0.0722)), 0.0, 0.0, 1.0);
        return;
    }
    vec3 rgb = pow(col, vec3(1.0 / 2.2));
    if (uSplit > 0.0 && abs(gl_FragCoord.x - uSplit * uRes.x) < 1.5) rgb = vec3(1.0);
    fragColor = vec4(rgb, 1.0);
}
