#version 330

in vec2 vUv;
layout(location = 0) out vec4 fragColor;
// for the denoise pass: direct light, bounce light, surface colour, normal and depth
layout(location = 1) out vec4 oDirect;
layout(location = 2) out vec4 oInd;
layout(location = 3) out vec4 oAlb;
uniform int uDenoise;

uniform vec2 uRes;
uniform vec3 uCamPos;
uniform vec3 uCamF;
uniform vec3 uCamR;
uniform vec3 uCamU;
uniform float uTanHalf;
uniform vec3 uBeta;
uniform float uC;
uniform float uTime;
// camera and city time at the previous frame: the samples spread over a 180 degree shutter (motion blur)
uniform vec3 uCamPos0;
uniform vec3 uCamF0;
uniform vec3 uCamR0;
uniform vec3 uCamU0;
uniform float uTime0;
vec3 gCamPos;
vec3 gCamF;
vec3 gCamR;
vec3 gCamU;
float gTime;
uniform int uFx;
uniform float uExposure;
uniform vec3 uWhite;
uniform vec3 uSun;
uniform float uSplit;
uniform int uRaw;
uniform int uSpp;
uniform float uCarBeta;
uniform int uTraffic;
uniform sampler2D uClassTex;  // measured reflectance per material class, 0.3-16 um
uniform sampler3D uSpecTex;   // rgb -> sigmoid spectrum coefficients
uniform sampler2DArray uAlbTex;  // poly haven photo scans (cc0), see textures/
uniform sampler2DArray uNrmTex;
// test street: sketchfab models as triangles (assets/bake_street.py, src/mesh.h)
uniform int uMesh;
uniform samplerBuffer uBlas;    // per-model bvh nodes, 2 texels each
uniform samplerBuffer uTlas;    // bvh over the placed copies
uniform samplerBuffer uTriPos;  // v0 + matid, e1 + cutout flag, e2
uniform samplerBuffer uTriAtt;  // normals and uvs
uniform samplerBuffer uInst;    // world -> model rows, bvh root
uniform samplerBuffer uMat;     // colour, texture layers, class, spec
uniform sampler2DArray uMeshAlb;
uniform sampler2DArray uMeshNrm;
uniform vec4 uClk[16];  // wall clocks on the street: wall x, height, z, facing (-1 faces -x)
uniform int uNClk;
uniform int uMovRoot[8];  // bvh roots of the moving models: bus first, then cars
uniform int uNMov;
uniform ivec2 uMovW[8];   // each moving model's wheels: first, count
uniform int uWhRoot[32];  // wheel bvh roots (each wheel is its own model, centred on its axle)
uniform vec4 uWhC[32];    // axle centre in the car's frame, radius
uniform float uWhW[32];   // half width
uniform int uLegacy;  // bugs on purpose, for comparing: 1 light cars in the city frame (dark windows), 2 sun inside the sky samples (white dots)
uniform float uAirmass;  // 0 = old look, no air between us and the sun
uniform int uProf;  // profiling: 1 no mesh in bounce rays, 2 shadows, 4 reflections, 8 primary
int gRayKind = 8;
uniform int uSampleIdx;
#ifdef PASSES
layout(rgba32f) uniform image2DArray uRec;
const int L_HM = 0;   // camera ray's mesh hit (3 layers: t+n, ids, local pos)
const int L_P = 3;    // camera ray's hit (4: + rest normal, car velocity code)
const int L_B = 7;    // bounce hit (3, .w of the last = its sun visibility)
const int L_R = 10;   // mirror hit (3, same)
const int L_F = 13;   // sun visibility, bounce traced, mirror traced
const int L_BD = 14;  // bounce direction
const int L_RD = 15;  // mirror direction
vec4 rec(int l) { return imageLoad(uRec, ivec3(ivec2(gl_FragCoord.xy), l)); }
void put(int l, vec4 v) { imageStore(uRec, ivec3(ivec2(gl_FragCoord.xy), l), v); }
#endif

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
const int MESH = 13;
const int CLOCK = 14;
const int MESHMOVER = 15;  // a moving bus or car made of triangles (cell.x = lane frame code, cell.y = triangle)
const float CLK_R = 0.8;  // station clock on the street (1.6 m across), metres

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
float gInd;  // bounce part of the last emitted() call
int gSamples;
float gTurn;
float rnd() {
    gSeed = pcg(gSeed);
    return float(gSeed & 0xffffffu) / 16777216.0;
}

// cosine weighted direction round n, for soft light and ao
// sample idx of cnt takes one cell of a grid (angle x radius), so together they cover the disc evenly
vec3 cosDirN(vec3 n, int idx, int cnt) {
    int k = int(sqrt(float(max(cnt, 1))));
    float r1, r2;
    if (k > 1 && cnt % k == 0) {
        int ka = cnt / k;
        // random turn per pixel so the grid doesnt line up between pixels
        r1 = fract((float(idx % ka) + rnd()) / float(ka) + gTurn);
        r2 = (float(idx / ka) + rnd()) / float(k);
    } else {
        r1 = (float(idx) + rnd()) / float(max(cnt, 1));
        r2 = rnd();
    }
    float ph = 6.2831853 * r1, r = sqrt(r2);
    vec3 t = normalize(cross(n, abs(n.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0)));
    vec3 b = cross(n, t);
    return normalize(t * cos(ph) * r + b * sin(ph) * r + n * sqrt(1.0 - r2));
}

vec3 cosDir(vec3 n) { return cosDirN(n, gSample, gSamples); }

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

vec4 hitIds(Hit h) { return vec4(float(h.mat), float(h.id), float(h.cell.x), float(h.cell.y)); }

Hit unpackHit(vec4 a, vec4 b, vec4 c) {
    Hit h;
    h.t = a.x;
    h.n = a.yzw;
    h.mat = int(b.x);
    h.id = int(b.y);
    h.cell = ivec2(int(b.z), int(b.w));
    h.lp = c.xyz;
    h.mv = vec3(0.0);
    h.nr = a.yzw;
    return h;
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

// the test street: no procedural buildings or cross streets here, the meshes take over
bool inStreet(vec2 xz) { return uMesh == 1; }  // with the real models on, the whole city is the meshed one
// pocket park on the +x side (assets/layout.py PARK)
// grass verge with the street trees, +x pavement, sunlit at golden hour (assets/layout.py VERGE)
bool inVerge(vec2 xz) { return uMesh == 1 && xz.x > 5.4 && xz.x < 6.9 && xz.y > 176.0 && xz.y < 300.0; }
bool inPark(vec2 xz) { return uMesh == 1 && xz.x > 8.3 && xz.x < 33.0 && xz.y > 31.0 && xz.y < 70.0; }

// station clocks stuck on the street's walls, a flat disc each
void testClocks(vec3 ro, vec3 rd, inout Hit h) {
    for (int i = 0; i < 16; i++) {
        if (i >= uNClk) break;
        vec4 c = uClk[i];
        if (rd.x * c.w >= 0.0) continue;  // only from the front
        float t = (c.x - ro.x) / rd.x;
        if (t <= 0.0 || t >= h.t) continue;
        vec3 p = ro + rd * t;
        vec2 q = vec2(-c.w * (p.z - c.z), p.y - c.y);
        if (dot(q, q) > CLK_R * CLK_R) continue;
        take(h, t, vec3(c.w, 0.0, 0.0), CLOCK, ivec2(i, 0), 0);
        h.lp = vec3(q, 0.0);
    }
}

bool gAny = false;  // shadow rays: any hit will do
// haze distance: the old city keeps its 1.1 km, the test street gets a clear evening (~15 km visibility)
#define FOGD (uMesh == 1 ? 4000.0 : 1100.0)

float slab(vec3 lo, vec3 hi, vec3 o, vec3 inv, float tmax) {
    vec3 a = (lo - o) * inv, b = (hi - o) * inv;
    vec3 n = min(a, b), f = max(a, b);
    float t0 = max(max(n.x, n.y), max(n.z, 0.0));
    float t1 = min(min(f.x, f.y), min(f.z, tmax));
    return t0 <= t1 ? t0 : 1e30;
}

vec2 triUv(int tri, float u, float v) {
    vec4 a0 = texelFetch(uTriAtt, tri * 4), a1 = texelFetch(uTriAtt, tri * 4 + 1);
    vec4 a2 = texelFetch(uTriAtt, tri * 4 + 2), a3 = texelFetch(uTriAtt, tri * 4 + 3);
    return vec2(a0.w, a1.w) * (1.0 - u - v) + vec2(a2.w, a3.x) * u + a3.yz * v;
}

// leaves and fences: see-through where the texture's alpha says so
bool cutHole(int tri, int m, float u, float v) {
    vec4 c0 = texelFetch(uMat, m * 3), c1 = texelFetch(uMat, m * 3 + 1), c2 = texelFetch(uMat, m * 3 + 2);
    float al = c0.a;
    if (c1.x >= 0.0) al *= textureLod(uMeshAlb, vec3(triUv(tri, u, v), c1.x), 1.0).a;
    return al < c2.z;
}

void leafTest(int first, int cnt, vec3 o, vec3 d, vec3 rd, int inst, vec4 r0, vec4 r1, vec4 r2, inout Hit h, inout bool found) {
    for (int i = 0; i < cnt; i++) {
        int tri = first + i;
        vec4 p0 = texelFetch(uTriPos, tri * 3), e1 = texelFetch(uTriPos, tri * 3 + 1), e2 = texelFetch(uTriPos, tri * 3 + 2);
        vec3 pv = cross(d, e2.xyz);
        float det = dot(e1.xyz, pv);
        if (abs(det) < 1e-14) continue;
        float id = 1.0 / det;
        vec3 tv = o - p0.xyz;
        float u = dot(tv, pv) * id;
        if (u < 0.0 || u > 1.0) continue;
        vec3 qv = cross(tv, e1.xyz);
        float v = dot(d, qv) * id;
        if (v < 0.0 || u + v > 1.0) continue;
        float t = dot(e2.xyz, qv) * id;
        if (t <= 1e-4 || t >= h.t) continue;
        int m = floatBitsToInt(p0.w);
        if (e1.w > 0.5 && cutHole(tri, m, u, v)) continue;
        vec3 gn = normalize(cross(e1.xyz, e2.xyz));
        gn = normalize(r0.xyz * gn.x + r1.xyz * gn.y + r2.xyz * gn.z);
        if (dot(gn, rd) > 0.0) gn = -gn;
        h.t = t;
        h.mat = MESH;
        h.id = m;
        h.cell = ivec2(inst, tri);
        h.lp = vec3(u, v, 0.0);
        h.mv = vec3(0.0);
        h.n = gn;
        h.nr = gn;
        found = true;
        if (gAny) return;
    }
}

// one model: nodes hold both children's boxes, leaves get tested straight from the parent
// walk one model's bvh with a ray already in the model's frame (o, d); rd is what normals face against
void blasWalk(int node, vec3 o, vec3 d, vec3 rd, int inst, vec4 r0, vec4 r1, vec4 r2, inout Hit h, inout bool found) {
    vec3 inv = 1.0 / mix(d, vec3(1e-9), lessThan(abs(d), vec3(1e-9)));
    int stk[32];
    float std[32];
    int sp = 0;
    for (int guard = 0; guard < 4096; guard++) {
        vec4 l0 = texelFetch(uBlas, node * 4), h0 = texelFetch(uBlas, node * 4 + 1);
        vec4 l1 = texelFetch(uBlas, node * 4 + 2), h1 = texelFetch(uBlas, node * 4 + 3);
        float d0 = slab(l0.xyz, h0.xyz, o, inv, h.t), d1 = slab(l1.xyz, h1.xyz, o, inv, h.t);
        int i0 = floatBitsToInt(l0.w), c0 = floatBitsToInt(h0.w), i1 = floatBitsToInt(l1.w), c1 = floatBitsToInt(h1.w);
        if (d1 < d0) {
            float tf = d0; d0 = d1; d1 = tf;
            int ti = i0; i0 = i1; i1 = ti;
            ti = c0; c0 = c1; c1 = ti;
        }
        if (d0 < h.t && c0 > 0) {
            leafTest(i0, c0, o, d, rd, inst, r0, r1, r2, h, found);
            if (gAny && found) return;
            d0 = 1e30;
        }
        if (d1 < h.t && c1 > 0) {
            leafTest(i1, c1, o, d, rd, inst, r0, r1, r2, h, found);
            if (gAny && found) return;
            d1 = 1e30;
        }
        bool g0 = d0 < h.t && c0 == 0, g1 = d1 < h.t && c1 == 0;
        if (g0) {
            if (g1 && sp < 32) {
                stk[sp] = i1;
                std[sp] = d1;
                sp++;
            }
            node = i0;
            continue;
        }
        if (g1) {
            node = i1;
            continue;
        }
        bool got = false;
        while (sp > 0) {
            sp--;
            if (std[sp] < h.t) {
                node = stk[sp];
                got = true;
                break;
            }
        }
        if (!got) return;
    }
}

void blasTrace(int inst, vec3 ro, vec3 rd, inout Hit h, inout bool found) {
    vec4 r0 = texelFetch(uInst, inst * 4), r1 = texelFetch(uInst, inst * 4 + 1);
    vec4 r2 = texelFetch(uInst, inst * 4 + 2), r3 = texelFetch(uInst, inst * 4 + 3);
    vec3 o = vec3(dot(r0.xyz, ro) + r0.w, dot(r1.xyz, ro) + r1.w, dot(r2.xyz, ro) + r2.w);
    vec3 d = vec3(dot(r0.xyz, rd), dot(r1.xyz, rd), dot(r2.xyz, rd));
    blasWalk(floatBitsToInt(r3.x), o, d, rd, inst, r0, r1, r2, h, found);
}

void meshTrace(vec3 ro, vec3 rd, inout Hit h) {
    vec3 inv = 1.0 / mix(rd, vec3(1e-9), lessThan(abs(rd), vec3(1e-9)));
    int stk[24];
    float std[24];
    int sp = 0;
    int node = 0;
    bool found = false;
    vec4 ra = texelFetch(uTlas, 0), rb = texelFetch(uTlas, 1);
    if (slab(ra.xyz, rb.xyz, ro, inv, h.t) > 1e29) return;
    for (int guard = 0; guard < 512; guard++) {
        vec4 a = texelFetch(uTlas, node * 2), b = texelFetch(uTlas, node * 2 + 1);
        int cnt = floatBitsToInt(b.w), first = floatBitsToInt(a.w);
        bool pop = true;
        if (cnt > 0) {
            for (int i = 0; i < cnt; i++) {
                blasTrace(first + i, ro, rd, h, found);
                if (gAny && found) return;
            }
        } else {
            vec4 a0 = texelFetch(uTlas, first * 2), b0 = texelFetch(uTlas, first * 2 + 1);
            vec4 a1 = texelFetch(uTlas, first * 2 + 2), b1 = texelFetch(uTlas, first * 2 + 3);
            float d0 = slab(a0.xyz, b0.xyz, ro, inv, h.t), d1 = slab(a1.xyz, b1.xyz, ro, inv, h.t);
            int n0 = first, n1 = first + 1;
            if (d1 < d0) {
                float tf = d0; d0 = d1; d1 = tf;
                n0 = first + 1; n1 = first;
            }
            if (d0 < 1e29) {
                if (d1 < 1e29 && sp < 24) {
                    stk[sp] = n1;
                    std[sp] = d1;
                    sp++;
                }
                node = n0;
                pop = false;
            }
        }
        if (pop) {
            bool got = false;
            while (sp > 0) {
                sp--;
                if (std[sp] < h.t) {
                    node = stk[sp];
                    got = true;
                    break;
                }
            }
            if (!got) return;
        }
    }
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

// city bus: rounded box with cut wheel arches, 12 m long, 3.2 m tall
float busBody(vec3 p) {
    float d = sdRBox(p - vec3(0.0, 1.78, 0.0), vec3(1.05, 1.43, 6.0), 0.22);
    // wheel arches
    float a1 = length(vec2(p.y - 0.5, p.z - 4.0)) - 0.62;
    float a2 = length(vec2(p.y - 0.5, p.z + 3.6)) - 0.62;
    return smax(d, -min(a1, a2), 0.05);
}

float busTyre(vec3 p) {
    float wz = p.z > 0.2 ? 4.0 : -3.6;
    vec2 w = abs(vec2(length(vec2(p.y - 0.5, p.z - wz)), abs(p.x) - 0.8)) - vec2(0.5, 0.16);
    return min(max(w.x, w.y), 0.0) + length(max(w, 0.0)) - 0.03;
}

float busSdf(vec3 p) { return min(busBody(p), busTyre(p)); }

// car or bus, x across y up z forward
bool vehicle(vec3 o, vec3 d, bool bus, inout float best, out vec3 bn, out int part) {
    bool hit = false;
    float t;
    vec3 n;
    bn = vec3(0.0, 1.0, 0.0);
    part = 0;
    if (bus) {
        // same distance-field march as the cars, just a longer box
        vec3 binv = 1.0 / d;
        vec3 ba = (vec3(-1.08, 0.0, -6.02) - o) * binv, bb = (vec3(1.08, 3.24, 6.02) - o) * binv;
        vec3 bnr = min(ba, bb), bfr = max(ba, bb);
        float b0 = max(max(bnr.x, bnr.y), max(bnr.z, 0.0)), b1 = min(min(bfr.x, bfr.y), bfr.z);
        if (b0 >= b1 || b0 >= best) return hit;
        float BL = length(d);
        vec3 bdn = d / BL;
        float bs = b0 * BL, be = min(b1, best) * BL;
        for (int k = 0; k < 96; k++) {
            vec3 q = o + bdn * bs;
            float dd = busSdf(q);
            if (dd < 0.002) {
                vec2 e = vec2(0.002, -0.002);
                bn = normalize(e.xyy * busSdf(q + e.xyy) + e.yyx * busSdf(q + e.yyx) + e.yxy * busSdf(q + e.yxy) + e.xxx * busSdf(q + e.xxx));
                best = bs / BL;
                part = busTyre(q) < busBody(q) ? 2 : 3;
                hit = true;
                break;
            }
            bs += dd;
            if (bs > be) break;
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

// moving traffic made of the real models. same as testMovers: pretend the car is parked and tilt the ray
// (light delay adds the car's speed over c to the ray, contraction squashes it by gamma), then an
// ordinary hit test, here against the model's triangles instead of the formula car
vec3 laneToWorld(vec3 v, int code) {
    if ((code & 2) != 0) v.xz = -v.xz;
    return (code & 1) != 0 ? v : v.zyx;
}

void meshMovers(vec3 ro, vec3 rd, float t0, inout Hit h) {
    if (uTraffic == 0 || uNMov == 0) return;
    bool delay = (fx & 8) != 0;
    float bu = clamp(uCarBeta, 0.0, 0.995);
    float gu = (fx & 16) != 0 ? 1.0 / sqrt(1.0 - bu * bu) : 1.0;
    float v = bu * uC;
    vec4 e0 = vec4(1.0, 0.0, 0.0, 0.0), e1 = vec4(0.0, 1.0, 0.0, 0.0), e2 = vec4(0.0, 0.0, 1.0, 0.0);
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
            if (abs(o.x) > 1.4) continue;
        } else {
            float a = (-1.4 - o.x) / dv.x;
            float b = (1.4 - o.x) / dv.x;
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
        int code = (alongZ ? 1 : 0) + (sg < 0.0 ? 2 : 0);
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
            int model = bus ? 0 : 1 + min(int(hash2(id, 304u) * float(uNMov - 1)), uNMov - 2);
            // the model's box first (bus 12 m, cars under 7 m), only then its triangles
            vec3 hb = bus ? vec3(1.4, 3.3, 6.1) : vec3(1.35, 3.0, 3.5);
            vec3 linv = 1.0 / mix(ld, vec3(1e-9), lessThan(abs(ld), vec3(1e-9)));
            if (slab(vec3(-hb.x, 0.0, -hb.z), hb, lo, linv, h.t) > 1e29) continue;
            Hit t = h;
            bool found = false;
            blasWalk(uMovRoot[model], lo, ld, ld, -1, e0, e1, e2, t, found);
            // wheels roll: angle = distance / radius, at the time the light left the wheel
            // (the car's own clock runs slow by gamma); each car starts at its own angle
            float wAng = 0.0;
            ivec2 wr = uMovW[model];
            float gt = 1.0 / sqrt(1.0 - bu * bu);
            for (int q = 0; q < wr.y && !(gAny && found); q++) {
                int wi = wr.x + q;
                vec4 C = uWhC[wi];
                float hw = uWhW[wi];
                if (slab(vec3(C.x - hw, C.y - C.w, C.z - C.w), vec3(C.x + hw, C.y + C.w, C.z + C.w), lo, linv, t.t) > 1e29) continue;
                float sc = max(dot(C.xyz - lo, ld) / dot(ld, ld), 0.0);
                float te = t0 - (delay ? sc / uC : 0.0);
                float th = v * te / (gt * C.w) + 6.2832 * hash2(id, 305u);
                float cth = cos(th), sth = sin(th);
                // ray into the wheel's frame: Rx(-th) (p - C)
                vec3 q0 = lo - C.xyz;
                vec3 wo = vec3(q0.x, cth * q0.y + sth * q0.z, -sth * q0.y + cth * q0.z);
                vec3 wd = vec3(ld.x, cth * ld.y + sth * ld.z, -sth * ld.y + cth * ld.z);
                bool fw = false;
                // normals back out by Rx(th): rows (1,0,0), (0,c,s), (0,-s,c)
                blasWalk(uWhRoot[wi], wo, wd, ld, -1, e0, vec4(0.0, cth, sth, 0.0), vec4(0.0, -sth, cth, 0.0), t, fw);
                if (fw) {
                    found = true;
                    wAng = th;
                }
            }
            if (!found) continue;
            int tri = t.cell.y;
            // geometric normal: back from the car's frame, squashed by the contraction
            vec3 nn = t.n;
            if (sg < 0.0) nn.xz = -nn.xz;
            nn.z *= gu;
            nn = normalize(alongZ ? nn : nn.zyx);
            // smooth rest-frame normal for lighting the car in its own frame
            vec3 vn = texelFetch(uTriAtt, tri * 4).xyz * (1.0 - t.lp.x - t.lp.y) + texelFetch(uTriAtt, tri * 4 + 1).xyz * t.lp.x + texelFetch(uTriAtt, tri * 4 + 2).xyz * t.lp.y;
            vn = vec3(vn.x, cos(wAng) * vn.y - sin(wAng) * vn.z, sin(wAng) * vn.y + cos(wAng) * vn.z);
            vn = dot(vn, vn) > 1e-12 ? normalize(laneToWorld(vn, code)) : laneToWorld(t.n, code);
            if (dot(vn, laneToWorld(t.n, code)) < 0.0) vn = -vn;
            h = t;
            h.mat = MESHMOVER;
            h.n = nn;
            h.nr = vn;
            h.cell = ivec2(code, tri);
            h.lp = vec3(t.lp.xy, wAng);  // lp.z: the wheel's turn, so the material can turn its normals too
            h.mv = (alongZ ? vec3(0.0, 0.0, sg) : vec3(sg, 0.0, 0.0)) * bu;
            if (gAny) return;
            break;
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
    if (inStreet(o + 0.5 * CELL)) return;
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
    if ((uProf & 16) != 0 && gRayKind != 8) return h;  // profiling: secondary rays see only sky
    if (rd.y < -1e-6) {
        float tg = -ro.y / rd.y;
        if (tg < h.t) take(h, tg, vec3(0.0, 1.0, 0.0), GROUND, ivec2(0), 0);
    }
    if (uMesh == 0) testTower(ro, rd, h);
#ifndef NOMESH
    if (uMesh == 1 && (uProf & gRayKind) == 0) meshTrace(ro, rd, h);
#endif
    if (uMesh == 1) testClocks(ro, rd, h);
    vec2 p = ro.xz / CELL;
    ivec2 c = ivec2(floor(p));
    vec2 d = rd.xz;
    vec2 ad = max(abs(d), vec2(1e-7));
    ivec2 st = ivec2(d.x >= 0.0 ? 1 : -1, d.y >= 0.0 ? 1 : -1);
    vec2 delta = CELL / ad;
    vec2 fr = p - vec2(c);
    vec2 next = vec2(st.x > 0 ? 1.0 - fr.x : fr.x, st.y > 0 ? 1.0 - fr.y : fr.y) * delta;
    float enter = 0.0;
    for (int i = 0; i < (uMesh == 1 ? 0 : 256); i++) {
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
    if (uMesh == 0) testMovers(ro, rd, t0, h);
#ifndef NOMESH
    if (uMesh == 1 && (uProf & gRayKind) == 0) meshMovers(ro, rd, t0, h);
#endif
    return h;
}

struct Surf {
    bool sky;
    vec3 dir;
    vec3 rgb;
    int mc;
    vec3 sc;
    float kuv;
    float kir;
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
    int rmc;
    vec3 rsc;
    float rkuv;
    float rkir;
    float rsun;
    float rsky;
    float rfog;
    vec3 pn;  // shading normal after normal maps
    vec3 nrm;
    float dist;
    // one diffuse bounce: what the cosine-sampled ray from this point saw
    bool gi;
    bool bsky;
    float bw;
    vec3 bdir;
    vec3 brgb;
    int bmc;
    vec3 bsc;
    float bk;
    float bsun;
    float bamb;
    float btemp;
    float bfog;
};

// light hitting a moving car, 7 dirs round the normal
// keep these tiny or the gpu cries, bigger arrays cost 5 ms
// agx keeps mid grey where it is, aces brightened it ~1.5x (so x1.45),
// but with real bounce light the shade is darker and the meter opens up ~1.8x, so sunlit walls
// would wash out. 0.85 puts sunlit surfaces back where they were
const float AGX_GAIN = 0.85;

// material classes, rows of classes.bin (ecostress lab spectra, see spectra/make_spectra.py)
const int M_CONC = 0;
const int M_ASPH = 1;
const int M_BRICK = 2;
const int M_GLASS = 3;
const int M_PAINT = 4;
const int M_BLACK = 5;
const int M_GRASS = 6;
const int M_LEAF = 7;
const int M_METAL = 8;
const int M_WOOD = 9;
const int M_WHITE = 10;
const int NCLS = 11;

// photo texture layers (textures/make_textures.py prints these)
const int T_ASPH = 0;
const int T_PAVE = 1;
const int T_BRICK = 2;
const int T_PLASTER = 3;
const int T_CONC = 4;
const int T_GRASS = 5;
const int T_BARK = 6;
const float TEX_Y[7] = float[7](0.0835, 0.1721, 0.1102, 0.2735, 0.5174, 0.2442, 0.1068);
const float TEX_M[7] = float[7](2.08, 2.00, 1.00, 3.00, 3.00, 2.00, 1.00);

// set before each materialOf(): the ray that hit, and how many metres one pixel covers there
vec3 gRd = vec3(0.0, 0.0, 1.0);
vec3 gNg = vec3(0.0, 1.0, 0.0);
float gFoot = 0.01;
float gPixAng = 0.001;

// sample a photo layer on a flat surface, filtered for the pixel's footprint (anisotropic at grazing angles)
// returns linear colour; tangent-space normal goes in nrm (world space, already bent)
vec3 texSurf(int layer, vec3 p, vec3 n, out vec3 nrm) {
    vec3 T, B;
    vec2 uv;
    if (abs(n.y) > 0.5) {
        T = vec3(1.0, 0.0, 0.0);
        B = vec3(0.0, 0.0, -1.0);
    } else {
        T = normalize(cross(vec3(0.0, 1.0, 0.0), n));
        B = vec3(0.0, 1.0, 0.0);
    }
    uv = vec2(dot(p, T), dot(p, B)) / TEX_M[layer];
    float w = gFoot / TEX_M[layer];
    vec2 v = vec2(dot(gRd, T), dot(gRd, B));
    float ci = max(abs(dot(gRd, n)), 0.06);
    vec2 major = length(v) > 1e-4 ? normalize(v) : vec2(1.0, 0.0);
    vec2 dx = major * w / ci;
    vec2 dy = vec2(-major.y, major.x) * w;
    vec3 a = textureGrad(uAlbTex, vec3(uv, float(layer)), dx, dy).rgb;
    vec3 t = textureGrad(uNrmTex, vec3(uv, float(layer)), dx, dy).rgb * 2.0 - 1.0;
    nrm = normalize(T * t.x * 0.8 + B * t.y * 0.8 + n * max(t.z, 0.2));
    return a;
}

float lum(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }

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
    if ((uLegacy & 2) != 0 && cs > 0.99996) b += 1.0 / SUNK;  // the first try: a sky sample could land on the sun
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
    vec2 p = (ro.xz + rd.xz * t) / 1300.0 + vec2(gTime * 0.0015, gTime * 0.0006);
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

// station clock, drawn in a 3.1 m radius frame and scaled down by CLOCK_K on the wall
const float CLOCK_K = 0.8;
void clockFace(vec2 q, float dist, inout Surf s) {
    s.pn = gNg;
    // clock shows when its light left the wall
    float te = gTime - ((fx & 8) != 0 ? dist / uC : 0.0);
    q /= CLOCK_K;
    float r = length(q);
    vec3 ink = vec3(0.045, 0.045, 0.05);
    // face with a slight falloff to the rim, under glass
    s.rgb = vec3(0.90, 0.89, 0.85) * (0.97 - 0.06 * smoothstep(1.5, 2.95, r));
    s.mc = M_WHITE;
    s.spec = 0.04;
    s.coat = true;
    if (r > 2.98) {
        // brushed metal bezel, a bit rounded
        float rim = smoothstep(2.98, 3.1, r) * (1.0 - smoothstep(3.25, 3.4, r));
        s.rgb = vec3(0.30, 0.31, 0.32) * (0.75 + 0.35 * rim);
        s.mc = M_METAL;
        s.spec = 0.08;
        s.coat = false;
        return;
    }
    float a = atan(q.x, q.y);
    float h12 = abs(fract(a / 6.2831853 * 12.0 + 0.5) - 0.5) / 12.0 * 6.2831853 * r;  // metres from nearest hour mark
    float m60 = abs(fract(a / 6.2831853 * 60.0 + 0.5) - 0.5) / 60.0 * 6.2831853 * r;
    if ((r > 2.2 && r < 2.85 && h12 < 0.09) || (r > 2.62 && r < 2.85 && m60 < 0.025)) {
        s.rgb = ink;
        return;
    }
    // minute hand, tapered
    float am = 6.2831853 * fract(te / 3600.0);
    vec2 dm = vec2(sin(am), cos(am));
    float tm = clamp(dot(q, dm), -0.45, 2.55);
    if (length(q - dm * tm) < mix(0.15, 0.075, clamp(tm / 2.55, 0.0, 1.0))) {
        s.rgb = ink;
        return;
    }
    // seconds hand with the round end
    float as = 6.2831853 * fract(te / 60.0);
    vec2 ds = vec2(sin(as), cos(as));
    float ts = clamp(dot(q, ds), -0.7, 1.85);
    if (length(q - ds * ts) < 0.045 || length(q - ds * 1.85) < 0.22) {
        s.rgb = vec3(0.78, 0.07, 0.05);
        s.mc = M_PAINT;
        return;
    }
    if (r < 0.14) s.rgb = ink;
}

// white-ish paint is titanium white, dark is carbon black, the rest is ordinary pigment
int paintClass(vec3 c) {
    float y = dot(c, vec3(0.2126, 0.7152, 0.0722));
    return y > 0.38 ? M_WHITE : (y < 0.05 ? M_BLACK : M_PAINT);
}

vec3 wallTone(int k) {
    vec3 pal[6] = vec3[6](vec3(0.66, 0.63, 0.57), vec3(0.74, 0.70, 0.62), vec3(0.82, 0.80, 0.74), vec3(0.44, 0.47, 0.50), vec3(0.72, 0.60, 0.44), vec3(0.34, 0.35, 0.37));
    return pal[k];
}

void glassMat(ivec2 win, inout Surf s) {
    s.pn = gNg;
    float v = hash2(win, 77u);
    if (v < 0.22) {
        s.rgb = vec3(0.62, 0.57, 0.48) * (0.8 + v);
        s.mc = M_WHITE;  // blinds
        s.spec = 0.03;
    } else {
        s.rgb = vec3(0.05, 0.07, 0.09) * (0.8 + 0.5 * v);
        s.mc = M_GLASS;
        s.spec = 0.14;
    }
}

void shopMat(float u, float y, ivec2 c, int face, inout Surf s) {
    s.pn = gNg;
    vec3 signs[5] = vec3[5](vec3(0.46, 0.13, 0.10), vec3(0.12, 0.30, 0.31), vec3(0.62, 0.48, 0.16), vec3(0.78, 0.76, 0.70), vec3(0.14, 0.19, 0.36));
    if (y < 0.45) {
        s.rgb = vec3(0.20, 0.19, 0.18);
        s.mc = M_CONC;
        return;
    }
    if (y > 3.35) {
        // stone fascia, each shop gets its own sign board (or none)
        s.rgb = vec3(0.30, 0.29, 0.27) * (0.85 + 0.25 * fbm(vec2(u, y) * 2.0, 3));
        s.mc = M_CONC;
        float bay = floor(u / 7.2);
        float bu = fract(u / 7.2) * 7.2;
        ivec2 bid = c * 64 + ivec2(int(bay), face);
        if (hash2(bid, 51u) < 0.7 && bu > 0.4 && bu < 6.8 && y > 3.5 && y < 4.25) {
            s.rgb = signs[int(hash2(bid, 52u) * 5.0)];
            s.mc = paintClass(s.rgb);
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
        s.mc = M_METAL;
        return;
    }
    s.rgb = vec3(0.06, 0.07, 0.08);
    s.mc = M_GLASS;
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
    vec3 tn;
    if (style == 1) {
        // real brick scan, toned to this building's brick
        vec3 tx = texSurf(T_BRICK, p, n, tn);
        s.rgb = tx * (lum(base) / TEX_Y[T_BRICK]) * (0.86 + 0.2 * streak);
    } else {
        int tl = style == 3 ? T_CONC : T_PLASTER;
        vec3 tx = texSurf(tl, p, n, tn);
        s.rgb = base * (lum(tx) / TEX_Y[tl]) * (0.9 + 0.15 * grain) * (0.86 + 0.2 * streak);
    }
    s.pn = tn;
    float hb = podium(c, bh);
    bool tower = abs(dot(p - vec3(o.x + 20.0, 0.0, o.y + 20.0), n)) < 10.5;
    float top = tower ? bh : (hb > 0.0 ? hb : bh);
    float halfW = tower ? 8.3 : 11.3;
    s.mc = style == 1 ? M_BRICK : M_CONC;
    s.ao = mix(0.55, 1.0, smoothstep(0.0, 2.5, y));
    s.canyon = smoothstep(0.0, 60.0, y);
    vec2 q = vec2(u, y - 10.0);
    if (bh > 18.0 && length(q) < 3.4 * CLOCK_K) {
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
    if (abs(u) > halfW) return;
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
            s.mc = M_METAL;
            s.spec = 0.05;
            return;
        }
        s.rgb = vec3(0.05, 0.09, 0.11);
        s.mc = M_GLASS;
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
        s.mc = M_CONC;
        return;
    }
    if (fw > x0 && fw < 1.0 - x0 && fy > y0 && fy < y1) {
        float rimU = min(fw - x0, 1.0 - x0 - fw) * w;
        float rimV = min(fy - y0, y1 - fy) * 3.6;
        if (min(rimU, rimV) < 0.09) {
            s.rgb = style == 1 ? vec3(0.80, 0.78, 0.72) : vec3(0.18, 0.18, 0.19);
            s.pn = gNg;
            s.mc = paintClass(s.rgb);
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
    if (inStreet(p.xz)) {
        // one long block each side, except the two cross streets with traffic
        if (min(abs(p.z), abs(p.z - 160.0)) > 20.0) l.y = 20.0;
        b = !inPark(p.xz);
        s.ao = 1.0;  // the bounce rays see the real buildings here
    }
    if (l.x > 5.0 && l.x < 35.0 && l.y > 5.0 && l.y < 35.0) {
        float edge = min(min(l.x - 5.0, 35.0 - l.x), min(l.y - 5.0, 35.0 - l.y));
        if (edge < 0.25) {
            vec3 tn;
            s.rgb = vec3(0.60, 0.58, 0.54) * lum(texSurf(T_CONC, p, vec3(0.0, 1.0, 0.0), tn)) / TEX_Y[T_CONC];
            s.pn = tn;
            s.mc = M_CONC;
            return;
        }
        bool verge = inVerge(p.xz);
        if (b && !verge) {
            float joint = max(step(0.94, fract(l.x / 1.5)), step(0.94, fract(l.y / 1.5)));
            vec3 tn;
            vec3 tx = texSurf(T_PAVE, p, vec3(0.0, 1.0, 0.0), tn);
            s.rgb = vec3(0.46, 0.44, 0.41) * lum(tx) / TEX_Y[T_PAVE] * (0.9 + 0.15 * n1) * (1.0 - 0.18 * joint);
            s.pn = tn;
            s.mc = M_CONC;
        } else if (edge < 1.8 && !verge) {
            s.rgb = vec3(0.52, 0.47, 0.39) * (0.85 + 0.3 * n1);
            s.mc = M_CONC;
        } else {
            // photo grass, toned to a lawn's real albedo (~0.08)
            vec3 tn;
            vec3 tx = texSurf(T_GRASS, p, vec3(0.0, 1.0, 0.0), tn);
            vec3 lawn = mix(vec3(0.05, 0.13, 0.03), vec3(0.10, 0.19, 0.045), fbm(p.xz * 0.15, 3));
            s.rgb = lawn * mix(1.0, lum(tx) / TEX_Y[T_GRASS], 0.8);
            s.pn = tn;
            s.mc = M_GRASS;
        }
        return;
    }
    // photo-scanned asphalt, scaled to weathered asphalt albedo (~0.12)
    vec3 tn;
    vec3 tx = texSurf(T_ASPH, p, vec3(0.0, 1.0, 0.0), tn);
    // the scan is a bit brown, keep its detail but make it the grey of real weathered asphalt
    float ty = lum(tx);
    s.rgb = mix(vec3(ty), tx, 0.25) * vec3(0.98, 0.99, 1.0) * (0.12 / TEX_Y[T_ASPH]) * (0.88 + 0.24 * fbm(p.xz * 0.07, 3));
    s.pn = tn;
    s.mc = M_ASPH;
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
        s.pn = mix(vec3(0.0, 1.0, 0.0), s.pn, 0.4);
        s.mc = wear < 0.22 ? M_WHITE : M_ASPH;
    }
    if (zebra) {
        s.rgb = mix(vec3(0.74, 0.73, 0.69) * (0.8 + 0.25 * n1), s.rgb, wear);
        s.pn = mix(vec3(0.0, 1.0, 0.0), s.pn, 0.4);
        s.mc = wear < 0.22 ? M_WHITE : M_ASPH;
    }
}

void paintMat(vec3 p, vec3 n, ivec2 c, int id, inout Surf s) {
    vec3 cols[6] = vec3[6](vec3(0.72, 0.72, 0.70), vec3(0.03, 0.03, 0.035), vec3(0.45, 0.46, 0.48), vec3(0.55, 0.04, 0.03), vec3(0.06, 0.13, 0.42), vec3(0.85, 0.60, 0.04));
    s.rgb = cols[int(hash2(c, uint(60 + id)) * 6.0)];
    s.mc = paintClass(s.rgb);
    s.spec = 0.12;
    if (p.y < 0.5) {
        s.rgb = vec3(0.06);
        s.mc = M_BLACK;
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
            s.mc = front ? M_WHITE : M_PAINT;
            s.spec = 0.0;
        }
    }
}

void moverGlass(inout Surf s) {
    s.rgb = vec3(0.03, 0.04, 0.05);
    s.mc = M_GLASS;
    s.spec = 0.3;
}

// q is the hit point on the car itself
void moverMat(vec3 q, ivec2 id, int part, inout Surf s) {
    vec3 cols[6] = vec3[6](vec3(0.70, 0.70, 0.69), vec3(0.025, 0.025, 0.028), vec3(0.42, 0.43, 0.45), vec3(0.36, 0.03, 0.03), vec3(0.04, 0.07, 0.20), vec3(0.16, 0.17, 0.18));
    s.mc = M_PAINT;
    s.spec = 0.12;
    bool bus = part >= 8;
    part &= 7;
    if (part == 2) {
        s.rgb = vec3(0.03);
        s.mc = M_BLACK;
        s.spec = 0.0;
        // alloy rims with spokes, otherwise its just black pucks
        vec2 wc = bus ? vec2(0.5, q.z > 0.0 ? 4.0 : -3.6) : vec2(0.34, q.z > 0.0 ? 1.42 : -1.42);
        vec2 rq = q.yz - wc;
        float rr = length(rq);
        if (!bus && abs(q.x) > 0.83 && rr < 0.22) {
            float a = atan(rq.y, rq.x);
            bool hole = rr > 0.07 && rr < 0.19 && abs(fract(a * 5.0 / 6.2831853) - 0.5) < 0.3;
            s.rgb = hole ? vec3(0.02) : vec3(0.48, 0.49, 0.5);
            s.mc = hole ? M_BLACK : M_METAL;
            s.spec = hole ? 0.0 : 0.1;
        } else if (bus && abs(abs(q.x) - 0.96) < 0.01 && rr < 0.28) {
            s.rgb = vec3(0.30, 0.31, 0.32);
            s.mc = M_METAL;
            s.spec = 0.05;
        }
        return;
    }
    if (bus) {
        s.rgb = hash2(id, 303u) < 0.5 ? vec3(0.62, 0.05, 0.04) : vec3(0.05, 0.32, 0.30);
        s.mc = M_PAINT;
        if (q.y > 3.17) {
            s.rgb = vec3(0.80, 0.80, 0.78);
            s.mc = M_WHITE;
            return;
        }
        if (q.y < 0.6) {
            s.rgb = vec3(0.06);
            s.mc = M_BLACK;
            s.spec = 0.02;
            return;
        }
        bool front = q.z > 5.97;
        bool rear = q.z < -5.97;
        if (front || rear) {
            if (q.y > 0.75 && q.y < 1.0 && abs(abs(q.x) - 0.75) < 0.15) {
                s.rgb = front ? vec3(0.92, 0.92, 0.86) : vec3(0.62, 0.015, 0.01);
                s.mc = front ? M_WHITE : M_PAINT;
                s.spec = 0.0;
                return;
            }
            if (front && q.y > 2.62 && q.y < 3.0 && abs(q.x) < 0.85) {
                s.rgb = vec3(0.95, 0.55, 0.05);
                s.spec = 0.0;
                return;
            }
            if (q.y > (front ? 1.2 : 1.6) && q.y < 2.55 && abs(q.x) < 0.9) moverGlass(s);
            return;
        }
        if (q.y > 1.2 && q.y < 1.34) {
            s.rgb = vec3(0.88, 0.87, 0.82);
            s.mc = M_WHITE;
            return;
        }
        float m = abs(fract(q.z / 1.6 + 0.5) - 0.5) * 1.6;
        if (q.y > 1.55 && q.y < 2.75 && m > 0.08 && abs(q.z) < 5.6) moverGlass(s);
        return;
    }
    s.rgb = cols[int(hash2(id, 304u) * 6.0)];
    s.mc = paintClass(s.rgb);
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
        s.mc = M_BLACK;
        s.spec = 0.0;
        s.coat = false;
        if (q.z > 2.1 && ax < 0.3 && q.y > 0.3) {
            s.rgb = vec3(0.7, 0.7, 0.68);  // number plate
            s.mc = M_WHITE;
        }
        return;
    }
    if (abs(q.z) > 2.0 && q.y > 0.66 && q.y < 0.84 && ax > 0.48 && ax < 0.84) {
        s.rgb = q.z > 0.0 ? vec3(0.85, 0.86, 0.84) : vec3(0.5, 0.02, 0.015);
        s.mc = q.z > 0.0 ? M_WHITE : M_PAINT;
        s.spec = 0.25;
        s.coat = false;
        return;
    }
    if (q.z > 2.1 && ax < 0.42 && q.y > 0.55 && q.y < 0.75) {
        s.rgb = vec3(0.03);  // grille
        s.mc = M_BLACK;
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
        s.mc = M_CONC;
        if (id == 1) s.rgb = vec3(0.45, 0.43, 0.40);
        return;
    }
    if (mat == MAST) {
        s.rgb = fract(p.y / 8.0) < 0.5 ? vec3(0.75, 0.08, 0.05) : vec3(0.88, 0.88, 0.86);
        s.mc = paintClass(s.rgb);
        return;
    }
    float y = p.y - (id == 0 ? 168.0 : 212.0);
    if (abs(y) < (id == 0 ? 3.2 : 1.2)) {
        s.rgb = vec3(0.05, 0.08, 0.10);
        s.mc = M_GLASS;
        s.spec = 0.3;
    } else {
        s.rgb = vec3(0.86, 0.85, 0.82);
        s.mc = M_WHITE;
    }
}

// spectral class from colour when the model doesnt say
int autoClass(vec3 c, float kind) {
    float y = lum(c);
    if (y > 0.45) return M_WHITE;
    if (y < 0.03) return M_BLACK;
    if (kind > 0.5 && kind < 1.5) return M_PAINT;
    if (c.r > 1.3 * c.g && c.r > 1.6 * c.b) return M_BRICK;
    if (kind > 2.5 && c.g >= c.r && c.g > c.b) return M_LEAF;
    return M_CONC;
}

void meshMat(Hit h, vec3 p, inout Surf s) {
    int inst = h.cell.x, tri = h.cell.y, m = h.id;
    float u = h.lp.x, v = h.lp.y, w = 1.0 - u - v;
    bool mover = h.mat == MESHMOVER;
    // model -> world for directions: an instance's rows, or a moving car's lane frame
    float wa = mover ? h.lp.z : 0.0;  // a spinning wheel's turn (0 for the body)
    vec4 r0 = vec4(laneToWorld(vec3(1.0, 0.0, 0.0), inst), 0.0), r1 = vec4(laneToWorld(vec3(0.0, cos(wa), sin(wa)), inst), 0.0), r2 = vec4(laneToWorld(vec3(0.0, -sin(wa), cos(wa)), inst), 0.0);
    if (!mover) {
        r0 = texelFetch(uInst, inst * 4);
        r1 = texelFetch(uInst, inst * 4 + 1);
        r2 = texelFetch(uInst, inst * 4 + 2);  // world -> model rows: n.x*r0 + n.y*r1 + n.z*r2 turns n back to world
    }
    vec4 a0 = texelFetch(uTriAtt, tri * 4), a1 = texelFetch(uTriAtt, tri * 4 + 1);
    vec4 a2 = texelFetch(uTriAtt, tri * 4 + 2), a3 = texelFetch(uTriAtt, tri * 4 + 3);
    vec3 e1 = texelFetch(uTriPos, tri * 3 + 1).xyz, e2 = texelFetch(uTriPos, tri * 3 + 2).xyz;
    vec2 uv0 = vec2(a0.w, a1.w), uv1 = vec2(a2.w, a3.x), uv2 = a3.yz;
    vec2 uv = uv0 * w + uv1 * u + uv2 * v;
    vec3 no = a0.xyz * w + a1.xyz * u + a2.xyz * v;
    vec3 ns = r0.xyz * no.x + r1.xyz * no.y + r2.xyz * no.z;
    ns = dot(ns, ns) > 1e-12 ? normalize(ns) : gNg;
    if (dot(ns, gNg) < 0.0) ns = -ns;  // gNg already faces the viewer
    vec4 c0 = texelFetch(uMat, m * 3), c1 = texelFetch(uMat, m * 3 + 1), c2 = texelFetch(uMat, m * 3 + 2);
    vec3 base = c0.rgb;
    // texture detail: texels per metre of this triangle, against the pixel's footprint
    vec2 d1 = uv1 - uv0, d2 = uv2 - uv0;
    float uvA = abs(d1.x * d2.y - d1.y * d2.x);
    float wA = length(cross(e1, e2));
    float texPerM = sqrt(uvA / max(wA, 1e-12));
    float foot = gFoot / sqrt(max(abs(dot(gRd, gNg)), 0.15));
    if (c1.x >= 0.0) base *= textureLod(uMeshAlb, vec3(uv, c1.x), log2(max(foot * texPerM * 1024.0, 1e-6))).rgb;
    vec3 n = ns;
    float r = d1.x * d2.y - d1.y * d2.x;
    if (c1.y >= 0.0 && abs(r) > 1e-14) {
        vec3 T = (e1 * d2.y - e2 * d1.y) / r;
        T = r0.xyz * T.x + r1.xyz * T.y + r2.xyz * T.z;
        T = T - ns * dot(ns, T);
        if (dot(T, T) > 1e-14) {
            T = normalize(T);
            vec3 Bv = (e2 * d1.x - e1 * d2.x) / r;
            Bv = r0.xyz * Bv.x + r1.xyz * Bv.y + r2.xyz * Bv.z;
            vec3 B = cross(ns, T) * (dot(cross(ns, T), Bv) < 0.0 ? -1.0 : 1.0);
            vec3 tn = textureLod(uMeshNrm, vec3(uv, c1.y), log2(max(foot * texPerM * 512.0, 1e-6))).xyz * 2.0 - 1.0;
            // gltf uvs run top-down, its normal maps are y-up: flip green against the uv bitangent
            n = normalize(T * tn.x - B * tn.y + ns * max(tn.z, 0.05));
        }
    }
    s.rgb = clamp(base, 0.0, 0.95);
    s.pn = n;
    s.spec = c2.x;
    s.coat = c2.y > 0.5;
    int cls = int(c1.w);
    s.mc = cls >= 0 ? cls : autoClass(s.rgb, c2.w);
    if (c1.z > 1.5) {
        // glass: keep the frames and tint from the texture, mostly reflection
        s.mc = M_GLASS;
        s.rgb *= 0.35;
        s.spec = max(s.spec, 0.25);
        s.pn = ns;
    }
}

void materialOf(Hit h, vec3 p, inout Surf s) {
    vec3 n = h.n;
    if (h.mat == MESH || h.mat == MESHMOVER) {
        meshMat(h, p, s);
        s.mv = h.mv;
        return;
    }
    if (h.mat == CLOCK) {
        clockFace(h.lp.xy * (3.4 * CLOCK_K / CLK_R), h.t, s);
        return;
    }
    if (h.mat == GROUND) groundMat(p, s);
    else if (h.mat == WALL) wallMat(p, n, h.cell, h.t, s);
    else if (h.mat == ROOF) {
        vec3 tn;
        s.rgb = vec3(0.30, 0.29, 0.27) * (lum(texSurf(T_CONC, p, n, tn)) / TEX_Y[T_CONC]) * (0.8 + 0.35 * fbm(p.xz * 0.5, 3));
        s.pn = tn;
        s.mc = M_CONC;
    } else if (h.mat == LEAF) {
        float tree = hash2(h.cell, uint(floor(p.x * 0.07) + floor(p.z * 0.07) * 7.0));
        s.rgb = mix(vec3(0.035, 0.11, 0.022), vec3(0.11, 0.20, 0.035), fbm(p.xz * 1.4 + p.y, 3)) * (0.8 + 0.4 * tree);
        s.mc = M_LEAF;  // leaves bounce tons of infrared, this is why trees go pink
    } else if (h.mat == BARK) {
        s.rgb = vec3(0.16, 0.11, 0.07) * (0.7 + 0.6 * fbm(vec2(atan(n.x, n.z) * 3.0, p.y * 2.0), 3));
        s.mc = M_WOOD;
    } else if (h.mat == METAL) {
        s.rgb = h.id == 99 ? vec3(0.03) : vec3(0.17, 0.18, 0.19);
        s.mc = h.id == 99 ? M_BLACK : M_METAL;
        s.spec = h.id == 99 ? 0.0 : 0.05;
    } else if (h.mat == PAINT) paintMat(p, n, h.cell, h.id, s);
    else if (h.mat == CARGLASS) {
        s.rgb = vec3(0.03, 0.04, 0.05);
        s.mc = M_GLASS;
        s.spec = 0.3;
    } else if (h.mat == MOVER) {
        moverMat(h.lp, h.cell, h.id, s);
        s.mv = h.mv;
    } else towerMat(p, n, h.mat, h.id, s);
}

// surface temperature: 20 C air, plus sun heating by how much it absorbs
// sunlit asphalt ends up ~48 C, leaves stay near air temp (they sweat)
float surfTemp(vec3 rgb, int mc, float sunTerm) {
    float absorb = 1.0 - clamp(dot(rgb, vec3(0.2126, 0.7152, 0.0722)), 0.0, 1.0);
    float heat = (mc == M_GRASS || mc == M_LEAF) ? 6.0 : (mc == M_METAL ? 15.0 : 40.0);
    return 293.0 + heat * absorb * sunTerm;
}

Surf shade(vec3 ro, vec3 rd) {
    Surf s;
    s.sky = true;
    s.dir = rd;
    s.rgb = vec3(0.5);
    s.mc = M_CONC;
    s.sc = vec3(0.0);
    s.kuv = 1.0;
    s.kir = 1.0;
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
    s.rmc = M_CONC;
    s.rsc = vec3(0.0);
    s.rkuv = 1.0;
    s.rkir = 1.0;
    s.rsun = 0.0;
    s.rsky = 0.0;
    s.rfog = 0.0;
    s.gi = false;
    s.bsky = false;
    s.bw = 0.0;
    s.nrm = vec3(0.0);
    s.dist = 0.0;
    s.bdir = vec3(0.0, 1.0, 0.0);
    s.brgb = vec3(0.0);
    s.bmc = M_CONC;
    s.bsc = vec3(0.0);
    s.bk = 1.0;
    s.bsun = 0.0;
    s.bamb = 0.0;
    s.btemp = 293.0;
    s.bfog = 0.0;
#ifdef SHADEPASS
    vec4 F = rec(L_F), P3 = rec(L_P + 3);
    Hit h = unpackHit(rec(L_P), rec(L_P + 1), rec(L_P + 2));
    h.nr = P3.xyz;
    if (P3.w != 0.0) h.mv = (abs(P3.w) > 1.5 ? vec3(0.0, 0.0, sign(P3.w)) : vec3(sign(P3.w), 0.0, 0.0)) * clamp(uCarBeta, 0.0, 0.995);
#else
    gRayKind = 8;
    Hit h = trace(ro, rd, 6000.0, gTime);
#endif
    if (h.mat == SKY) {
        clouds(ro, rd, s.cloud, s.cloudLit);
        return s;
    }
    s.sky = false;
    vec3 p = ro + rd * h.t;
    vec3 n = h.n;
    vec3 ng = h.n;
    gRd = rd;
    gNg = ng;
    gFoot = h.t * gPixAng;
    s.pn = ng;
    materialOf(h, p, s);
    n = s.pn;
    if (h.mat == LEAF) {
        // lumpy leaves, not perfect balls
        vec3 bump = vec3(fbm(p.xz * 1.9 + p.y, 3), fbm(p.yz * 1.9 + 3.1, 3), fbm(p.xy * 1.9 + 7.3, 3)) - 0.5;
        n = normalize(n + bump * 1.3);
        s.ao *= mix(0.45, 1.0, clamp(h.n.y * 0.5 + 0.6, 0.0, 1.0));
    }
    float tp = gTime - ((fx & 8) != 0 ? h.t / uC : 0.0);
    // soft shadows: the sun is a bit wide, jitter the shadow ray per sample
#ifdef SHADEPASS
    float lit = F.x > 0.5 ? cloudShadow(p) : 0.0;
#else
    vec3 j = cosDir(uSun);
    vec3 sd = normalize(uSun + (j - uSun * dot(j, uSun)) * 0.006);
    gAny = true;
    gRayKind = 2;
    float lit = trace(p + ng * 0.05, sd, 900.0, tp).mat == SKY ? cloudShadow(p) : 0.0;
    gAny = false;
#endif
    // one ao ray per sample, 16 samples average it out
    float occ = 1.0;
    // bounce rays on every other sample only (x2 weight), 8 rays a pixel is plenty after the denoise
    int every = gSamples >= 8 ? 2 : 1;
    if (length(h.mv) < 1e-5) s.gi = true;
#ifdef SHADEPASS
    if (s.gi && gSample % every == 0 && F.y > 0.5) {
        vec3 bd = rec(L_BD).xyz;
        vec4 B2 = rec(L_B + 2);
        Hit bh = unpackHit(rec(L_B), rec(L_B + 1), B2);
#else
    if (s.gi && gSample % every == 0) {
        // one bounce: follow a cosine ray, light whatever it hits with sun + rough sky
        vec3 bd = cosDirN(n, gSample / every, gSamples / every);
        if (dot(bd, ng) < 0.0) bd = reflect(bd, ng);
        gRayKind = 1;
        Hit bh = trace(p + ng * 0.05, bd, 2500.0, tp);
#endif
        s.bw = float(every);
        s.bdir = bd;
        if (bh.mat == SKY) {
            s.bsky = true;
        } else {
            Surf b = s;
            b.mc = M_CONC;
            b.spec = 0.0;
            vec3 bp = p + ng * 0.05 + bd * bh.t;
            gRd = bd;
            gNg = bh.n;
            gFoot = 0.3;  // bounce light is blurry anyway, sample the textures coarse
            materialOf(bh, bp, b);
            s.brgb = b.rgb;
            s.bmc = b.mc;
#ifdef SHADEPASS
            float bl = B2.w;
#else
            gAny = true;
            gRayKind = 2;
            float bl = trace(bp + bh.n * 0.05, uSun, 600.0, tp).mat == SKY ? 1.0 : 0.0;
            gAny = false;
#endif
            s.bsun = max(dot(bh.n, uSun), 0.0) * bl;
            s.bamb = (0.55 + 0.45 * bh.n.y) * b.ao;
            s.btemp = surfTemp(b.rgb, b.mc, s.bsun);
            s.bfog = 1.0 - exp(-bh.t / FOGD);
        }
    }
    // cars get lit in their own frame
    // shadow test stays in city frame, blocked is blocked
    vec3 nl = n;
    vec3 sunDir = uSun;
    float bm = length(h.mv);
    s.rel = (h.mat == MOVER || h.mat == MESHMOVER) && (fx & 2) != 0 && bm > 1e-5 && (uLegacy & 1) == 0;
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
    s.temp = surfTemp(s.rgb, s.mc, s.sunTerm);
    s.fog = 1.0 - exp(-h.t / FOGD);
    s.nrm = ng;
    s.dist = h.t;
    if (s.spec >= 0.14 || s.coat) {
        // glass and car paint: more mirror at grazing angles, and it actually reflects the city
        float cv = clamp(-dot(rd, n), 0.0, 1.0);
        s.spec = s.spec + ((s.coat ? 0.6 : 0.85) - s.spec) * pow(1.0 - cv, 5.0);
        if (!s.rel) {
#ifdef SHADEPASS
            Hit rh;
            take(rh, 3000.0, vec3(0.0, 1.0, 0.0), SKY, ivec2(0), 0);
            vec4 R2 = vec4(0.0);
            if (F.z > 0.5) {
                s.refl = rec(L_RD).xyz;
                R2 = rec(L_R + 2);
                rh = unpackHit(rec(L_R), rec(L_R + 1), R2);
            }
#else
            gRayKind = 4;
            Hit rh = trace(p + ng * 0.05, s.refl, 3000.0, tp);
#endif
            if (rh.mat != SKY) {
                Surf r = s;
                r.spec = 0.0;
                r.mc = M_CONC;
                vec3 rp = p + ng * 0.05 + s.refl * rh.t;
                gRd = s.refl;
                gNg = rh.n;
                gFoot = (h.t + rh.t) * gPixAng;
                materialOf(rh, rp, r);
                s.rhit = true;
                s.rrgb = r.rgb;
                s.rmc = r.mc;
#ifdef SHADEPASS
                s.rsun = max(dot(rh.n, uSun), 0.0) * R2.w;
#else
                gAny = true;
                gRayKind = 2;
                s.rsun = max(dot(rh.n, uSun), 0.0) * (trace(rp + rh.n * 0.05, uSun, 600.0, tp).mat == SKY ? 1.0 : 0.0);
                gAny = false;
#endif
                s.rsky = (0.55 + 0.45 * rh.n.y) * r.ao;
                s.rfog = 1.0 - exp(-(h.t + rh.t) / FOGD);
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

// rayleigh (hansen & travis) + a light aerosol load, times the air mass. 1 when uAirmass is 0
float sunTrans(float um, float m) {
    if (m <= 0.0) return 1.0;
    float l2 = 1.0 / (um * um);
    float tauR = 0.008569 * l2 * l2 * (1.0 + 0.0113 * l2 + 0.00013 * l2 * l2);
    float tauA = 0.18 * pow(um / 0.55, -1.3);  // city air: aerosol depth ~0.18 at 550 nm
    return exp(-m * (tauR + tauA));
}
float gDisc = 1.0;  // disc vs sky light: the disc goes through the full air mass

float skyRadDisc(float um, float sunB, vec3 dir, bool disc) {
    float sun = SUNK * sunB * ozone(um);
    float up = clamp(dir.y, 0.0, 1.0);
    float ray = pow(0.45 / um, 4.0);
    float cs = dot(dir, uSun);
    float rad = sun * (ray * mix(0.30, 0.15, sqrt(up)) + 0.12 * (1.0 - up) * (1.0 - up) + 1.5 * pow(max(cs, 0.0), 48.0));
    if (disc && cs > 0.999989) rad += sunB * gDisc * ozone(um);  // sun is 0.267 deg in radius, cos of that
    rad += 0.8 * planck(um, 255.0);  // cold sky glows at like 255 k
    return rad;
}

float skyRad(float um, float sunB, vec3 dir) {
    return skyRadDisc(um, sunB, dir, true);
}

float cloudRad(float sunL, float skyUp, float lit) {
    return sunL * 0.92 * lit + 0.35 * skyUp;
}

// measured reflectance of a class, um from 0.3 to 16 (held flat outside)
float classRefl(int m, float um) {
    float k = log(um / 0.30) / log(16.0 / 0.30) * 63.0;
    return texture(uClassTex, vec2((k + 0.5) / 64.0, (float(m) + 0.5) / float(NCLS))).r;
}

// jakob & hanika sigmoid spectrum, l in nm
float sigSpec(vec3 c, float l) {
    float t = (l - 380.0) / 400.0;
    float x = (c.x * t + c.y) * t + c.z;
    return 0.5 + 0.5 * x * inversesqrt(1.0 + x * x);
}

float ssmooth(float u) { return u * u * (3.0 - 2.0 * u); }

// rgb -> sigmoid coefficients, same table layout as pbrt (max channel, then the other two over it)
vec3 rgbCoef(vec3 c) {
    c = clamp(c, 0.0, 1.0);
    if (c.r == c.g && c.g == c.b) {
        float v = clamp(c.r, 1e-4, 1.0 - 1e-4);
        return vec3(0.0, 0.0, (v - 0.5) / sqrt(v * (1.0 - v)));
    }
    int i = c.r >= c.g ? (c.r >= c.b ? 0 : 2) : (c.g >= c.b ? 1 : 2);
    float z = c[i];
    float x = c[(i + 1) % 3] / z;
    float y = c[(i + 2) % 3] / z;
    // table z knots are smoothstep(smoothstep(k/31)), find k by bisection
    float lo = 0.0, hi = 1.0;
    for (int it = 0; it < 16; it++) {
        float m = 0.5 * (lo + hi);
        if (ssmooth(ssmooth(m)) < z) lo = m; else hi = m;
    }
    float kf = min(floor(lo * 31.0), 30.0);
    float z0 = ssmooth(ssmooth(kf / 31.0));
    float z1 = ssmooth(ssmooth((kf + 1.0) / 31.0));
    float zf = kf + clamp((z - z0) / (z1 - z0), 0.0, 1.0);
    vec3 uvw = vec3((x * 31.0 + 0.5) / 32.0, (y * 31.0 + 0.5) / 32.0, (float(i) * 32.0 + zf + 0.5) / 96.0);
    return texture(uSpecTex, uvw).rgb;
}

// how bright each class is in sun, made by make_spectra.py
const float CLASS_Y[11] = float[11](0.3016, 0.1006, 0.1144, 0.1128, 0.1639, 0.0430, 0.0819, 0.1066, 0.4985, 0.5003, 0.5846);

// reflectance at um: visible 400-680 nm is the surface's own colour,
// outside it the measured class curve, scaled by how much brighter/darker this surface is than the sample.
// past ~3 um pigment doesnt matter any more, the class curve takes over fully
float matRefl(float um, int mc, vec3 sc, float kuv, float kir) {
    float l = um * 1000.0;
    if (l >= 400.0 && l <= 680.0) return sigSpec(sc, l);
    float k = l < 400.0 ? kuv : mix(kir, 1.0, smoothstep(2.0, 4.0, um));
    float c = min(classRefl(mc, um) * k, 0.98);
    if (l > 680.0 && l < 760.0) return mix(sigSpec(sc, l), c, smoothstep(680.0, 760.0, l));
    if (l < 400.0 && l > 360.0) return mix(sigSpec(sc, l), c, smoothstep(400.0, 360.0, l));
    return c;
}

void prepSpec(inout Surf s) {
    s.sc = rgbCoef(s.rgb);
    s.kuv = clamp(dot(s.rgb, vec3(0.2126, 0.7152, 0.0722)) / CLASS_Y[s.mc], 0.1, 4.0);
    s.kir = s.kuv;
    if (s.bw > 0.0 && !s.bsky) {
        s.bsc = rgbCoef(s.brgb);
        s.bk = clamp(dot(s.brgb, vec3(0.2126, 0.7152, 0.0722)) / CLASS_Y[s.bmc], 0.1, 4.0);
    }
    if (s.rhit) {
        s.rsc = rgbCoef(s.rrgb);
        s.rkuv = clamp(dot(s.rrgb, vec3(0.2126, 0.7152, 0.0722)) / CLASS_Y[s.rmc], 0.1, 4.0);
        s.rkir = s.rkuv;
    }
}

float emitted(float um, Surf s) {
    gInd = 0.0;
    // sky light comes through about half the air the low sun does
    // (skylight is scattered high up and mostly comes down through ~1-2 air masses, so the zenith stays blue)
    float trD = sunTrans(um, uAirmass), trS = sunTrans(um, min(uAirmass * 0.3, 2.5));
    gDisc = trD / trS;
    float sunB = planck(um, 5778.0) * trS;
    float sunL = SUNK * planck(um, 5778.0) * trD * ozone(um);
    float skyUp = skyRad(um, sunB, vec3(0.0, 1.0, 0.0));
    if (s.sky) {
        float sk = skyRad(um, sunB, s.dir);
        return s.cloud > 0.0 ? mix(sk, cloudRad(sunL, skyUp, s.cloudLit), s.cloud) : sk;
    }
    float r = matRefl(um, s.mc, s.sc, s.kuv, s.kir);
    // sun looks bluer or redder to a moving car
    float sunDirect = sunL;
    float skyIn = skyUp;
    float groundIn = sunL;
    if (s.rel) {
        float us = um * s.din;
        sunDirect = SUNK * planck(us, 5778.0) * sunTrans(us, uAirmass) * ozone(us) * s.din * s.din * s.din;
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
            float sun2 = SUNK * planck(u2, 5778.0) * sunTrans(u2, uAirmass) * ozone(u2) * D2 * D2 * D;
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
    float L;
    if (s.gi) {
        // cosine-sampled ray: its radiance is an unbiased estimate of irradiance / pi
        float Lin = 0.0;
        if (s.bw == 0.0) {
            Lin = 0.0;
        } else if (s.bsky) {
            Lin = skyRadDisc(um, sunB, s.bdir, false);
        } else {
            float rb = matRefl(um, s.bmc, s.bsc, s.bk, s.bk);
            Lin = rb * (sunL * s.bsun + 0.6 * skyUp * s.bamb);
            if (um > 2.0) Lin += (1.0 - rb) * planck(um, s.btemp);  // below 2 um body heat is <0.01% of sunlight
            if (s.bfog > 0.01) Lin = mix(Lin, skyRad(um, sunB, normalize(vec3(s.bdir.x, 0.03, s.bdir.z))), s.bfog);
        }
        Lin *= s.bw;
        L = r * (sunDirect * s.sunTerm + Lin);
        gInd = r * Lin * (1.0 - s.fog);
    } else {
        L = r * (sunDirect * s.sunTerm + groundIn * s.bounce + 0.6 * s.skyTerm * skyIn);
    }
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
            float rr2 = matRefl(um, s.rmc, s.rsc, s.rkuv, s.rkir);
            sr = rr2 * (sunL * (s.rsun + 0.15) + 0.6 * s.rsky * skyUp) + (1.0 - rr2) * planck(um, 295.0);
            sr = mix(sr, skyRad(um, sunB, normalize(vec3(s.refl.x, 0.03, s.refl.z))), s.rfog);
        }
        L += s.spec * sr;
    }
    // kirchhoff: whatever it doesnt reflect it emits
    if (um > 2.0) L += (1.0 - r) * planck(um, s.temp);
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

// agx tone curve (the blender 4 one), aces made grass neon
vec3 agx(vec3 v) {
    const mat3 inset = mat3(0.842479062253094, 0.0423282422610123, 0.0423756549057051,
                            0.0784335999999992, 0.878468636469772, 0.0784336,
                            0.0792237451477643, 0.0791661274605434, 0.879142973793104);
    const mat3 outset = mat3(1.19687900512017, -0.0528968517574562, -0.0529716355144438,
                             -0.0980208811401368, 1.15190312990417, -0.0980434501171241,
                             -0.0990297440797205, -0.0989611768448433, 1.15107367264116);
    const float lo = -12.47393;
    const float hi = 4.026069;
    v = inset * max(v, 1e-10);
    v = (clamp(log2(v), lo, hi) - lo) / (hi - lo);
    vec3 v2 = v * v;
    vec3 v4 = v2 * v2;
    v = 15.5 * v4 * v2 - 40.14 * v4 * v + 31.96 * v4 - 6.868 * v2 * v + 0.4298 * v2 + 0.1191 * v - 0.00232;
    // a bit of saturation back, agx is grey otherwise
    float g = dot(v, vec3(0.2126, 0.7152, 0.0722));
    v = g + 1.1 * (v - g);
    v = outset * v;
    return pow(clamp(v, 0.0, 1.0), vec3(2.2));
}

vec3 srgb(vec3 c) {
    return mix(12.92 * c, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c));
}

// where this pixel's light comes from in the city frame (aberration), and its doppler factor
vec3 camWorld(vec2 frag, out float D) {
    fx = frag.x < uSplit * uRes.x ? 0 : uFx;
    vec2 ndc = frag / uRes * 2.0 - 1.0;
    float aspect = uRes.x / uRes.y;
    vec3 seen = normalize(gCamF + ndc.x * uTanHalf * aspect * gCamR + ndc.y * uTanHalf * gCamU);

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
    // doppler, over 1 means bluer: D, set below

    gPixAng = 2.0 * uTanHalf / uRes.y * ((fx & 1) != 0 && b > 1e-5 ? 1.0 / (g * (1.0 - b * co)) : 1.0);
    D = b > 1e-5 ? 1.0 / (g * (1.0 - b * co)) : 1.0;
    return world;
}

vec3 pixel(vec2 frag, out vec3 ind, out vec3 alb, out vec4 nd) {
    float D;
    vec3 world = camWorld(frag, D);
    Surf s = shade(gCamPos, world);
    if (!s.sky) prepSpec(s);
    alb = s.sky ? vec3(0.0) : s.rgb;
    nd = vec4(s.nrm, s.dist);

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
    vec3 xyzI = vec3(0.0);
    vec3 rest = vec3(0.0);
    // 40 wavelengths, 380 to 770 nm
    for (int i = 0; i < BANDS; i++) {
        float l = 380.0 + 10.0 * float(i);
        vec3 w = cmf(l);
        xyz += w * emitted(l * 0.001 * k, s);
        xyzI += w * gInd;
        if (shift && !bright) rest += w * emitted(l * 0.001, rs);
    }
    float scl = bright ? (shift ? pow(Dt, 5.0) : pow(Dt, 4.0)) : 1.0;
    if (shift && !bright) scl = rest.y / max(xyz.y, 1e-20);
    xyz *= scl;
    xyzI *= scl;

    mat3 toRgb = mat3(3.2406, -0.9689, 0.0557, -1.5372, 1.8758, -0.2040, -0.4986, 0.0415, 1.0570);
    ind = max(toRgb * xyzI / uWhite, 0.0);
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

void beginSample(int i, int n) {
    gSeed = pcg(uint(gl_FragCoord.x) * 1973u ^ uint(gl_FragCoord.y) * 9277u ^ uint(i + 1) * 26699u);
    gSample = i;
    gTurn = float(pcg(uint(gl_FragCoord.x) * 7919u ^ uint(gl_FragCoord.y) * 104729u) & 0xffffu) / 65536.0;
    gSamples = n;
    // where in the shutter this sample is (golden-ratio shuffle so it isnt tied to the subpixel spot)
    float sh = 0.5 * fract(float(i) * 0.618034 + gTurn);
    gCamPos = mix(uCamPos, uCamPos0, sh);
    gCamF = normalize(mix(uCamF, uCamF0, sh));
    gCamR = normalize(mix(uCamR, uCamR0, sh));
    gCamU = normalize(mix(uCamU, uCamU0, sh));
    gTime = mix(uTime, uTime0, sh);
}

#ifdef PASSES
// ray directions get their own random stream, so every pass can rebuild them exactly
void raySeed(uint salt) {
    gSeed = pcg(uint(gl_FragCoord.x) * 1973u ^ uint(gl_FragCoord.y) * 9277u ^ uint(gSample + 1) * 26699u ^ salt * 2654435769u);
}

vec3 sunRay() {
    raySeed(11u);
    vec3 j = cosDir(uSun);
    return normalize(uSun + (j - uSun * dot(j, uSun)) * 0.006);
}

void putHit(int l, Hit h, float w) {
    put(l, vec4(h.t, h.n));
    put(l + 1, hitIds(h));
    put(l + 2, vec4(h.lp, w));
}

Hit getHit(int l) { return unpackHit(rec(l), rec(l + 1), rec(l + 2)); }

Hit skyHit(float t) {
    Hit h;
    take(h, t, vec3(0.0, 1.0, 0.0), SKY, ivec2(0), 0);
    return h;
}

// camera ray for this sample: origin in gCamPos, direction returned
vec3 passRay() {
    int n = max(uSpp, 1);
    beginSample(uSampleIdx, n);
    float D;
    return camWorld(gl_FragCoord.xy + sampleOffset(uSampleIdx, n), D);
}
#endif

#if defined(MESHP) || defined(MESHS) || defined(MESHB)
// one tracer per program (two inlined bvh walks make the program big and slow): the parked city's
// triangles, or with MOVERS the moving traffic, run as separate passes over the same records
void meshAny(vec3 o, vec3 d, float t0, inout Hit h) {
#ifdef MOVERS
    meshMovers(o, d, t0, h);
#else
    meshTrace(o, d, h);
#endif
}

Hit storedP3(Hit h, vec4 p3) {
    if (p3.w != 0.0) h.mv = (abs(p3.w) > 1.5 ? vec3(0.0, 0.0, sign(p3.w)) : vec3(sign(p3.w), 0.0, 0.0)) * clamp(uCarBeta, 0.0, 0.995);
    h.nr = h.mat == MESHMOVER ? p3.xyz : h.n;
    return h;
}

float velCode(Hit h) {
    if (length(h.mv) < 1e-5) return 0.0;
    return abs(h.mv.z) > abs(h.mv.x) ? 2.0 * sign(h.mv.z) : sign(h.mv.x);
}
#endif

#if defined(MESHP)
void main() {
    vec3 rd = passRay();
#ifdef MOVERS
    Hit h = storedP3(getHit(L_HM), rec(L_P + 3));
    float t0 = h.t;
    meshAny(gCamPos, rd, gTime, h);
    if (h.t < t0) {
        putHit(L_HM, h, 0.0);
        put(L_P + 3, vec4(h.nr, velCode(h)));
    }
#else
    Hit h = skyHit(6000.0);
    meshAny(gCamPos, rd, gTime, h);
    putHit(L_HM, h, 0.0);
    put(L_P + 3, vec4(h.n, 0.0));
#endif
}
#elif defined(PROCA)
void main() {
    vec3 rd = passRay();
    vec3 ro = gCamPos;
    Hit hm = getHit(L_HM);
    vec4 hm3 = rec(L_P + 3);
    if (hm3.w != 0.0) hm.mv = (abs(hm3.w) > 1.5 ? vec3(0.0, 0.0, sign(hm3.w)) : vec3(sign(hm3.w), 0.0, 0.0)) * clamp(uCarBeta, 0.0, 0.995);
    hm.nr = hm.mat == MESHMOVER ? hm3.xyz : hm.n;
    gRayKind = 8;
    Hit h = trace(ro, rd, hm.mat == SKY ? 6000.0 : hm.t, gTime);
    if (h.mat == SKY && hm.mat != SKY) h = hm;
    float mvc = 0.0;
    if (length(h.mv) > 1e-5) mvc = abs(h.mv.z) > abs(h.mv.x) ? 2.0 * sign(h.mv.z) : sign(h.mv.x);
    putHit(L_P, h, 0.0);
    put(L_P + 3, vec4(h.nr, mvc));
    put(L_F, vec4(0.0));
    if (h.mat == SKY) return;
    vec3 p = ro + rd * h.t;
    vec3 ng = h.n;
    float tp = gTime - ((fx & 8) != 0 ? h.t / uC : 0.0);
    gAny = true;
    gRayKind = 2;
    float vis = trace(p + ng * 0.05, sunRay(), 900.0, tp).mat == SKY ? 1.0 : 0.0;
    gAny = false;
    vec4 F = vec4(vis, 0.0, 0.0, 0.0);
    int every = gSamples >= 8 ? 2 : 1;
    if (length(h.mv) < 1e-5 && gSample % every == 0) {
        raySeed(22u);
        vec3 bd = cosDirN(ng, gSample / every, gSamples / every);
        if (dot(bd, ng) < 0.0) bd = reflect(bd, ng);
        gRayKind = 1;
        putHit(L_B, trace(p + ng * 0.05, bd, 2500.0, tp), 0.0);
        put(L_BD, vec4(bd, 0.0));
        F.y = 1.0;
    }
    // mirror ray for glass and paint (moving cars reflect in their own frame, the ground is matte)
    bool mirror = h.mat != GROUND && !((h.mat == MOVER || h.mat == MESHMOVER) && (fx & 2) != 0 && mvc != 0.0);
    vec3 nrm = ng;
    if (mirror && h.mat == MESHMOVER) {
        vec4 c1 = texelFetch(uMat, h.id * 3 + 1), c2 = texelFetch(uMat, h.id * 3 + 2);
        mirror = c2.x >= 0.14 || c2.y > 0.5 || c1.z > 1.5;
    }
    if (mirror && h.mat == MESH) {
        vec4 c1 = texelFetch(uMat, h.id * 3 + 1), c2 = texelFetch(uMat, h.id * 3 + 2);
        mirror = c2.x >= 0.14 || c2.y > 0.5 || c1.z > 1.5;
        int inst = h.cell.x, tri = h.cell.y;
        vec4 r0 = texelFetch(uInst, inst * 4), r1 = texelFetch(uInst, inst * 4 + 1), r2 = texelFetch(uInst, inst * 4 + 2);
        vec3 no = texelFetch(uTriAtt, tri * 4).xyz * (1.0 - h.lp.x - h.lp.y) + texelFetch(uTriAtt, tri * 4 + 1).xyz * h.lp.x + texelFetch(uTriAtt, tri * 4 + 2).xyz * h.lp.y;
        vec3 ns = r0.xyz * no.x + r1.xyz * no.y + r2.xyz * no.z;
        if (dot(ns, ns) > 1e-12) {
            ns = normalize(ns);
            nrm = dot(ns, ng) < 0.0 ? -ns : ns;
        }
    }
    if (mirror) {
        vec3 dir = reflect(rd, nrm);
        gRayKind = 4;
        putHit(L_R, trace(p + ng * 0.05, dir, 3000.0, tp), 0.0);
        put(L_RD, vec4(dir, 0.0));
        F.z = 1.0;
    }
    put(L_F, F);
}
#elif defined(MESHS)
// sun shadow, bounce and mirror rays: keep the closer hit
void main() {
    vec3 rd = passRay();
    vec4 F = rec(L_F);
    Hit h = getHit(L_P);
    if (h.mat == SKY) return;
    vec3 p = gCamPos + rd * h.t;
    vec3 o = p + h.n * 0.05;
    float tp = gTime - ((fx & 8) != 0 ? h.t / uC : 0.0);
    for (int k = 0; k < 3; k++) {
        float on = k == 0 ? F.x : (k == 1 ? F.y : F.z);
        if (on < 0.5) continue;
        int l = k == 1 ? L_B : L_R;
        vec3 d = k == 0 ? sunRay() : rec(k == 1 ? L_BD : L_RD).xyz;
        Hit t = k == 0 ? skyHit(900.0) : getHit(l);
        float t0 = t.t;
        gAny = k == 0;
        meshAny(o, d, tp, t);
        gAny = false;
        if (t.t >= t0) continue;
        if (k == 0) F.x = 0.0;
        else putHit(l, t, 0.0);
    }
    put(L_F, F);
}
#elif defined(PROCB) || defined(MESHB)
// sun shadows of the bounce and mirror hits; city pass first, mesh passes only where light still gets through
void main() {
    vec3 rd = passRay();
    vec4 F = rec(L_F);
    Hit h = getHit(L_P);
    if (h.mat == SKY) return;
    vec3 o = gCamPos + rd * h.t + h.n * 0.05;
    float tp = gTime - ((fx & 8) != 0 ? h.t / uC : 0.0);
    for (int k = 0; k < 2; k++) {
        if ((k == 0 ? F.y : F.z) < 0.5) continue;
        int l = k == 0 ? L_B : L_R;
        Hit b = getHit(l);
        if (b.mat == SKY) continue;
        vec4 b2 = rec(l + 2);
        vec3 bp = o + rec(k == 0 ? L_BD : L_RD).xyz * b.t + b.n * 0.05;
#ifdef PROCB
        gAny = true;
        gRayKind = 2;
        b2.w = trace(bp, uSun, 600.0, tp).mat == SKY ? 1.0 : 0.0;
        gAny = false;
#else
        if (b2.w < 0.5) continue;
        Hit t = skyHit(600.0);
        gAny = true;
        meshAny(bp, uSun, tp, t);
        gAny = false;
        if (t.mat != SKY) b2.w = 0.0;
#endif
        put(l + 2, b2);
    }
}
#elif defined(SHADEPASS)
// one sample, shaded from the stored hits; the host adds the samples up with blending
void main() {
    int n = max(uSpp, 1);
    int i = uSampleIdx;
    beginSample(i, n);
    vec3 ind, alb;
    vec4 nd;
    vec3 c = pixel(gl_FragCoord.xy + sampleOffset(i, n), ind, alb, nd);
    float ex = uExposure * AGX_GAIN;
    bool first = i == 0;
    fragColor = vec4(agx((c - ind) * ex), first ? nd.w : 0.0);
    oDirect = vec4((c - ind) * ex, first ? nd.x : 0.0);
    oInd = vec4(ind * ex, first ? nd.y : 0.0);
    oAlb = vec4(alb, first ? nd.z : 0.0);
}
#else
void main() {
    int n = max(uSpp, 1);
    vec3 lin = vec3(0.0);
    vec3 col = vec3(0.0);
    vec3 linI = vec3(0.0);
    vec3 colD = vec3(0.0);
    vec3 albS = vec3(0.0);
    vec4 nd0 = vec4(0.0);
    for (int i = 0; i < n; i++) {
        beginSample(i, n);
        vec3 ind, alb;
        vec4 nd;
        vec3 c = pixel(gl_FragCoord.xy + sampleOffset(i, n), ind, alb, nd);
        lin += c;
        linI += ind;
        albS += alb;
        if (i == 0) nd0 = nd;
        col += agx(c * uExposure * AGX_GAIN);
        colD += agx((c - ind) * uExposure * AGX_GAIN);
    }
    lin /= float(n);
    col /= float(n);
    colD /= float(n);
    linI /= float(n);
    albS /= float(n);
    if (uRaw == 1) {
        fragColor = vec4(dot(lin, vec3(0.2126, 0.7152, 0.0722)), 0.0, 0.0, 1.0);
        return;
    }
    bool line = uSplit > 0.0 && abs(gl_FragCoord.x - uSplit * uRes.x) < 1.5;
    if (uDenoise == 1) {
        // tone-mapped colour stays as is, the denoise pass swaps the noisy bounce light for a filtered one
        float ex = uExposure * AGX_GAIN;
        // direct light tone-mapped per sample (clean bright edges), bounce light gets added after filtering
        fragColor = vec4(line ? vec3(1.0) : colD, line ? 0.0 : nd0.w);
        oDirect = vec4((lin - linI) * ex, nd0.x);
        oInd = vec4(linI * ex, nd0.y);
        oAlb = vec4(albS, nd0.z);
        return;
    }
    vec3 rgb = srgb(col);
    if (line) rgb = vec3(1.0);
    fragColor = vec4(rgb, 1.0);
}
#endif
