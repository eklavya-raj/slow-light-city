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

const float CELL = 40.0;
const float LOT0 = 8.0;
const float LOT1 = 32.0;
const float SUNK = 2.16e-5;
const int BANDS = 40;

const int SKY = 0;
const int GROUND = 1;
const int WALL = 2;
const int ROOF = 3;
const int LEAF = 4;
const int BARK = 5;

int fx;

uint pcg(uint v) {
    uint s = v * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

float hash2(ivec2 c, uint salt) {
    return float(pcg(uint(c.x) * 1973u ^ uint(c.y) * 9277u ^ salt * 26699u) & 0xffffffu) / 16777216.0;
}

bool building(ivec2 c, out float h) {
    h = 0.0;
    if (hash2(c, 1u) < 0.14) return false;
    float r = hash2(c, 2u);
    h = 14.0 + 90.0 * r * r;
    return true;
}

struct Hit {
    float t;
    vec3 n;
    int mat;
    ivec2 cell;
};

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

bool trunk(vec3 ro, vec3 rd, vec2 c, float r, float h, out float t, out vec3 n) {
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
    if (y < 0.0 || y > h) return false;
    vec2 p = oc + d * t;
    n = normalize(vec3(p.x, 0.0, p.y));
    return true;
}

void testCell(ivec2 c, vec3 ro, vec3 rd, inout Hit h) {
    vec2 o = vec2(c) * CELL;
    float bh;
    float t;
    vec3 n;
    if (building(c, bh)) {
        if (box(ro, rd, vec3(o.x + LOT0, 0.0, o.y + LOT0), vec3(o.x + LOT1, bh, o.y + LOT1), t, n) && t < h.t) {
            h.t = t;
            h.n = n;
            h.mat = n.y > 0.5 ? ROOF : WALL;
            h.cell = c;
        }
        return;
    }
    for (int i = 0; i < 4; i++) {
        vec2 jit = vec2(hash2(c, uint(10 + i)), hash2(c, uint(20 + i))) - 0.5;
        vec2 lp = o + vec2(i & 1, i >> 1) * 14.0 + 13.0 + jit * 4.0;
        float s = 0.8 + 0.5 * hash2(c, uint(30 + i));
        vec3 crown = vec3(lp.x, 6.0 * s, lp.y);
        if (ball(ro, rd, crown, 3.4 * s, t) && t < h.t) {
            h.t = t;
            h.n = normalize(ro + rd * t - crown);
            h.mat = LEAF;
            h.cell = c;
        }
        if (trunk(ro, rd, lp, 0.35 * s, 6.0 * s, t, n) && t < h.t) {
            h.t = t;
            h.n = n;
            h.mat = BARK;
            h.cell = c;
        }
    }
}

Hit trace(vec3 ro, vec3 rd, float tmax) {
    Hit h;
    h.t = tmax;
    h.n = vec3(0.0, 1.0, 0.0);
    h.mat = SKY;
    h.cell = ivec2(0);
    if (rd.y < -1e-6) {
        float tg = -ro.y / rd.y;
        if (tg < h.t) {
            h.t = tg;
            h.mat = GROUND;
        }
    }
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
        testCell(c, ro, rd, h);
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
    float spec;
    vec3 refl;
    float temp;
    float fog;
};

void clockFace(vec2 q, float dist, inout Surf s) {
    float te = uTime - ((fx & 8) != 0 ? dist / uC : 0.0);
    float r = length(q);
    vec3 ink = vec3(0.03);
    s.rgb = vec3(0.92, 0.91, 0.86);
    s.uvr = 0.3;
    s.irr = 0.8;
    if (r > 3.1) {
        s.rgb = ink;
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

void wallMat(vec3 p, vec3 n, ivec2 c, float dist, inout Surf s) {
    float bh;
    building(c, bh);
    int k = int(hash2(c, 3u) * 4.0);
    vec3 pal[4] = vec3[4](vec3(0.62, 0.60, 0.55), vec3(0.50, 0.28, 0.20), vec3(0.78, 0.75, 0.68), vec3(0.36, 0.42, 0.50));
    s.rgb = pal[k];
    s.uvr = 0.06;
    s.irr = 0.50;
    vec3 side = cross(vec3(0.0, 1.0, 0.0), n);
    vec2 o = vec2(c) * CELL;
    vec3 center = vec3(o.x + 20.0, 10.0, o.y + 20.0) + n * 12.0;
    vec2 q = vec2(dot(p - center, side), p.y - 10.0);
    if (bh > 18.0 && length(q) < 3.4) {
        clockFace(q, dist, s);
        return;
    }
    float along = dot(p, side);
    float fy = fract(p.y / 3.6);
    float fw = fract(along / 3.2);
    if (p.y > 4.0 && p.y < bh - 1.5 && fy > 0.28 && fy < 0.82 && fw > 0.18 && fw < 0.82) {
        s.rgb = vec3(0.07, 0.09, 0.12);
        s.uvr = 0.04;
        s.irr = 0.06;
        s.spec = 0.12;
    }
}

void groundMat(vec3 p, inout Surf s) {
    vec2 l = mod(p.xz, CELL);
    ivec2 c = ivec2(floor(p.xz / CELL));
    float bh;
    bool b = building(c, bh);
    if (l.x > 5.0 && l.x < 35.0 && l.y > 5.0 && l.y < 35.0) {
        if (b) {
            float joint = max(step(0.95, fract(l.x / 2.0)), step(0.95, fract(l.y / 2.0)));
            s.rgb = vec3(0.40, 0.38, 0.35) * (1.0 - 0.25 * joint);
            s.uvr = 0.08;
            s.irr = 0.45;
        } else {
            float g = hash2(ivec2(floor(p.xz * 2.0)), 7u);
            s.rgb = vec3(0.07, 0.20, 0.04) * (0.8 + 0.4 * g);
            s.uvr = 0.03;
            s.irr = 0.50;
        }
        return;
    }
    s.rgb = vec3(0.075, 0.075, 0.08);
    s.uvr = 0.05;
    s.irr = 0.10;
    float dx = min(l.x, CELL - l.x);
    float dz = min(l.y, CELL - l.y);
    bool alongZ = dx < 5.0;
    bool alongX = dz < 5.0;
    bool line = (alongZ && !alongX && dx < 0.12 && fract(p.z / 8.0) < 0.5) || (alongX && !alongZ && dz < 0.12 && fract(p.x / 8.0) < 0.5);
    if (line) {
        s.rgb = vec3(0.75, 0.70, 0.45);
        s.irr = 0.6;
    }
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
    s.spec = 0.0;
    s.refl = vec3(0.0, 1.0, 0.0);
    s.temp = 290.0;
    s.fog = 0.0;
    Hit h = trace(ro, rd, 6000.0);
    if (h.mat == SKY) return s;
    s.sky = false;
    vec3 p = ro + rd * h.t;
    vec3 n = h.n;
    if (h.mat == GROUND) groundMat(p, s);
    else if (h.mat == WALL) wallMat(p, n, h.cell, h.t, s);
    else if (h.mat == ROOF) {
        s.rgb = vec3(0.22, 0.21, 0.20);
        s.irr = 0.30;
    } else if (h.mat == LEAF) {
        s.rgb = vec3(0.05, 0.18, 0.035);
        s.uvr = 0.03;
        s.irr = 0.55;
    } else {
        s.rgb = vec3(0.16, 0.11, 0.07);
        s.irr = 0.35;
    }
    float lit = trace(p + n * 0.05, uSun, 900.0).mat == SKY ? 1.0 : 0.0;
    s.sunTerm = max(dot(n, uSun), 0.0) * lit;
    s.skyTerm = 0.55 + 0.45 * n.y;
    s.refl = reflect(rd, n);
    s.temp = 290.0 + 16.0 * s.sunTerm;
    s.fog = 1.0 - exp(-h.t / 1600.0);
    return s;
}

float planck(float um, float T) {
    float a = 14388.0 / (um * T);
    if (a > 85.0) return 0.0;
    return 1.191e8 / (pow(um, 5.0) * (exp(a) - 1.0));
}

float ozone(float um) {
    return smoothstep(0.285, 0.32, um);
}

float skyRad(float um, float sunB, vec3 dir) {
    float sun = SUNK * sunB * ozone(um);
    float up = clamp(dir.y, 0.0, 1.0);
    float ray = pow(0.45 / um, 4.0);
    float cs = dot(dir, uSun);
    float rad = sun * (ray * mix(0.30, 0.16, up) + 0.10 * (1.0 - up) + 1.5 * pow(max(cs, 0.0), 48.0));
    if (cs > 0.99996) rad += sunB * ozone(um);
    rad += 0.8 * planck(um, 255.0);
    return rad;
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
    if (s.sky) return skyRad(um, sunB, s.dir);
    float r = refl(um * 1000.0, s.rgb, s.uvr, s.irr);
    float sunL = SUNK * sunB * ozone(um);
    float L = r * (sunL * (s.sunTerm + 0.22 * (1.0 - 0.5 * s.skyTerm)) + 0.6 * s.skyTerm * skyRad(um, sunB, vec3(0.0, 1.0, 0.0)));
    if (s.spec > 0.0) L += s.spec * skyRad(um, sunB, s.refl.y > 0.0 ? s.refl : normalize(vec3(s.refl.x, 0.02, s.refl.z)));
    L += 0.92 * planck(um, s.temp);
    vec3 hz = normalize(vec3(s.dir.x, 0.03, s.dir.z));
    return mix(L, skyRad(um, sunB, hz), s.fog);
}

float lobe(float l, float m, float a, float b) {
    float t = (l - m) / (l < m ? a : b);
    return exp(-0.5 * t * t);
}

vec3 cmf(float l) {
    float x = 1.056 * lobe(l, 599.8, 37.9, 31.0) + 0.362 * lobe(l, 442.0, 16.0, 26.7) - 0.065 * lobe(l, 501.1, 20.4, 26.2);
    float y = 0.821 * lobe(l, 568.8, 46.9, 40.5) + 0.286 * lobe(l, 530.9, 16.3, 31.1);
    float z = 1.217 * lobe(l, 437.0, 11.8, 36.0) + 0.681 * lobe(l, 459.0, 26.0, 13.8);
    return vec3(x, y, z);
}

vec3 aces(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void main() {
    fx = vUv.x < uSplit ? 0 : uFx;
    vec2 ndc = vUv * 2.0 - 1.0;
    float aspect = uRes.x / uRes.y;
    vec3 seen = normalize(uCamF + ndc.x * uTanHalf * aspect * uCamR + ndc.y * uTanHalf * uCamU);

    float b = length(uBeta);
    float g = 1.0 / sqrt(max(1.0 - b * b, 1e-8));
    vec3 nv = b > 1e-5 ? uBeta / b : vec3(0.0, 0.0, 1.0);
    float co = dot(seen, nv);
    vec3 world = seen;
    if ((fx & 1) != 0 && b > 1e-5) {
        float cw = (co - b) / (1.0 - b * co);
        vec3 perp = seen - co * nv;
        float pl = length(perp);
        vec3 ph = pl > 1e-6 ? perp / pl : vec3(0.0);
        world = nv * cw + ph * sqrt(max(1.0 - cw * cw, 0.0));
    }
    float D = b > 1e-5 ? 1.0 / (g * (1.0 - b * co)) : 1.0;

    Surf s = shade(uCamPos, world);

    bool shift = (fx & 2) != 0;
    bool bright = (fx & 4) != 0;
    float k = shift ? D : 1.0;
    vec3 xyz = vec3(0.0);
    vec3 rest = vec3(0.0);
    for (int i = 0; i < BANDS; i++) {
        float l = 380.0 + 10.0 * float(i);
        vec3 w = cmf(l);
        xyz += w * emitted(l * 0.001 * k, s);
        if (shift && !bright) rest += w * emitted(l * 0.001, s);
    }
    if (bright) xyz *= shift ? pow(D, 5.0) : pow(D, 4.0);
    if (shift && !bright) xyz *= rest.y / max(xyz.y, 1e-20);

    mat3 toRgb = mat3(3.2406, -0.9689, 0.0557, -1.5372, 1.8758, -0.2040, -0.4986, 0.0415, 1.0570);
    vec3 lin = max(toRgb * xyz / uWhite, 0.0);
    if (uRaw == 1) {
        fragColor = vec4(dot(lin, vec3(0.2126, 0.7152, 0.0722)), 0.0, 0.0, 1.0);
        return;
    }
    vec3 rgb = lin * uExposure;
    rgb = pow(aces(rgb), vec3(1.0 / 2.2));
    if (uSplit > 0.0 && abs(vUv.x - uSplit) * uRes.x < 1.5) rgb = vec3(1.0);
    fragColor = vec4(rgb, 1.0);
}
