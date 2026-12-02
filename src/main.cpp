// todo
// cars at different speeds, needs traffic lights first

#define _CRT_SECURE_NO_WARNINGS
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <GL/gl.h>
#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <map>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#pragma comment(lib, "opengl32.lib")
#pragma comment(lib, "user32.lib")
#pragma comment(lib, "gdi32.lib")

typedef char GLchar;

#define GL_FRAGMENT_SHADER 0x8B30
#define GL_VERTEX_SHADER 0x8B31
#define GL_COMPILE_STATUS 0x8B81
#define GL_LINK_STATUS 0x8B82
#define GL_FRAMEBUFFER 0x8D40
#define GL_COLOR_ATTACHMENT0 0x8CE0
#define GL_FRAMEBUFFER_COMPLETE 0x8CD5
#define GL_BGRA 0x80E1

#define GL_LIST(X) \
    X(GLuint, glCreateShader, GLenum) \
    X(void, glShaderSource, GLuint, GLsizei, const GLchar* const*, const GLint*) \
    X(void, glCompileShader, GLuint) \
    X(void, glGetShaderiv, GLuint, GLenum, GLint*) \
    X(void, glGetShaderInfoLog, GLuint, GLsizei, GLsizei*, GLchar*) \
    X(void, glDeleteShader, GLuint) \
    X(GLuint, glCreateProgram, void) \
    X(void, glAttachShader, GLuint, GLuint) \
    X(void, glLinkProgram, GLuint) \
    X(void, glGetProgramiv, GLuint, GLenum, GLint*) \
    X(void, glGetProgramInfoLog, GLuint, GLsizei, GLsizei*, GLchar*) \
    X(void, glDeleteProgram, GLuint) \
    X(void, glUseProgram, GLuint) \
    X(GLint, glGetUniformLocation, GLuint, const GLchar*) \
    X(void, glUniform1f, GLint, GLfloat) \
    X(void, glUniform2f, GLint, GLfloat, GLfloat) \
    X(void, glUniform3f, GLint, GLfloat, GLfloat, GLfloat) \
    X(void, glUniform1i, GLint, GLint) \
    X(void, glUniform4fv, GLint, GLsizei, const GLfloat*) \
    X(void, glUniform2i, GLint, GLint, GLint) \
    X(void, glUniform1iv, GLint, GLsizei, const GLint*) \
    X(void, glUniform1fv, GLint, GLsizei, const GLfloat*) \
    X(void, glGenVertexArrays, GLsizei, GLuint*) \
    X(void, glBindVertexArray, GLuint) \
    X(void, glGenFramebuffers, GLsizei, GLuint*) \
    X(void, glDeleteFramebuffers, GLsizei, const GLuint*) \
    X(void, glBindFramebuffer, GLenum, GLuint) \
    X(void, glFramebufferTexture2D, GLenum, GLenum, GLenum, GLuint, GLint) \
    X(GLenum, glCheckFramebufferStatus, GLenum) \
    X(void, glActiveTexture, GLenum) \
    X(void, glDrawBuffers, GLsizei, const GLenum*) \
    X(void, glGenerateMipmap, GLenum) \
    X(void, glTexImage3D, GLenum, GLint, GLint, GLsizei, GLsizei, GLsizei, GLint, GLenum, GLenum, const void*) \
    X(void, glGenBuffers, GLsizei, GLuint*) \
    X(void, glBindBuffer, GLenum, GLuint) \
    X(void, glBufferData, GLenum, ptrdiff_t, const void*, GLenum) \
    X(void, glTexBuffer, GLenum, GLenum, GLuint) \
    X(void, glBindImageTexture, GLuint, GLuint, GLint, GLboolean, GLint, GLenum, GLenum) \
    X(void, glMemoryBarrier, GLbitfield) \
    X(void, glFramebufferParameteri, GLenum, GLenum, GLint)

#define X(ret, name, ...) typedef ret(APIENTRY* name##_t)(__VA_ARGS__); static name##_t name;
GL_LIST(X)
#undef X

// load gl functions by hand, no glew no problem
static bool loadGl() {
    bool ok = true;
#define X(ret, name, ...) \
    name = (name##_t)wglGetProcAddress(#name); \
    if (!name) { printf("missing %s\n", #name); ok = false; }
    GL_LIST(X)
#undef X
    return ok;
}

struct V3 {
    float x = 0, y = 0, z = 0;
};
static V3 v3(float x, float y, float z) { return {x, y, z}; }
static V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static V3 operator*(V3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
static float dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static V3 cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
static float len(V3 a) { return sqrtf(dot(a, a)); }
static V3 norm(V3 a) {
    float l = len(a);
    return l > 0 ? a * (1.0f / l) : a;
}

static const float kCell = 40.0f;
static const float kLot0 = 8.0f;
static const float kLot1 = 32.0f;
static const float kSunK = 2.16e-5f;
static const int kBands = 40;

static uint32_t pcg(uint32_t v) {
    uint32_t s = v * 747796405u + 2891336453u;
    uint32_t w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

static float hash2(int cx, int cz, uint32_t salt) {
    return float(pcg((uint32_t)cx * 1973u ^ (uint32_t)cz * 9277u ^ salt * 26699u) & 0xffffffu) / 16777216.0f;
}

static bool building(int cx, int cz, float& h) {
    h = 0;
    if (hash2(cx, cz, 1u) < 0.14f) return false;
    float r = hash2(cx, cz, 2u);
    h = 14.0f + 90.0f * r * r;
    return true;
}

static bool insideBuilding(V3 p) {
    float tx = p.x - 0.0f, tz = p.z - 600.0f;
    if (tx * tx + tz * tz < 7.6f * 7.6f) return true;
    int cx = (int)floorf(p.x / kCell);
    int cz = (int)floorf(p.z / kCell);
    float h;
    if (!building(cx, cz, h)) return false;
    float lx = p.x - cx * kCell;
    float lz = p.z - cz * kCell;
    float m = 0.4f;
    return lx > kLot0 - m && lx < kLot1 + m && lz > kLot0 - m && lz < kLot1 + m && p.y < h;
}

static float lobe(float l, float m, float a, float b) {
    float t = (l - m) / (l < m ? a : b);
    return expf(-0.5f * t * t);
}

static void cmf(float l, double& x, double& y, double& z) {
    x = 1.056 * lobe(l, 599.8f, 37.9f, 31.0f) + 0.362 * lobe(l, 442.0f, 16.0f, 26.7f) - 0.065 * lobe(l, 501.1f, 20.4f, 26.2f);
    y = 0.821 * lobe(l, 568.8f, 46.9f, 40.5f) + 0.286 * lobe(l, 530.9f, 16.3f, 31.1f);
    z = 1.217 * lobe(l, 437.0f, 11.8f, 36.0f) + 0.681 * lobe(l, 459.0f, 26.0f, 13.8f);
}

static double planck(double um, double T) {
    double a = 14388.0 / (um * T);
    if (a > 85.0) return 0.0;
    return 1.191e8 / (pow(um, 5.0) * (exp(a) - 1.0));
}

// sunlight counts as white or everything looks peach
static void whitePoint(float out[3]) {
    double X = 0, Y = 0, Z = 0;
    for (int i = 0; i < kBands; i++) {
        float l = 380.0f + 10.0f * i;
        double L = kSunK * planck(l * 0.001, 5778.0);
        double x, y, z;
        cmf(l, x, y, z);
        X += x * L;
        Y += y * L;
        Z += z * L;
    }
    out[0] = (float)(3.2406 * X - 1.5372 * Y - 0.4986 * Z);
    out[1] = (float)(-0.9689 * X + 1.8758 * Y + 0.0415 * Z);
    out[2] = (float)(0.0557 * X - 0.2040 * Y + 1.0570 * Z);
}

struct Sim {
    V3 pos = {-6.0f, 1.7f, -4.0f};
    float yaw = 0.0f;
    float pitch = 0.0f;
    V3 cel;
    float c = 6.0f;
    double tau = 0.0;
    double world = 0.0;
    int fx = 31;
    float carBeta = 0.8f;
    bool traffic = true;
    int hud = 2;
    float exposure = 1.0f;
    float split = 0.0f;
    float fov = 70.0f;
    bool autoExp = true;
    float gain = 1.0f;
    int spp = 4;
    V3 shotBeta;
    bool useShotBeta = false;
    // sun direction; set with --sun, which also turns on the air between us and the sun
    float sunAz = -2.27f, sunEl = 0.894f;
    bool atmo = false;
    int legacy = 0;  // bug switches for comparing, see uLegacy in city.frag
};

static void basis(const Sim& s, V3& f, V3& r, V3& u) {
    f = v3(sinf(s.yaw) * cosf(s.pitch), sinf(s.pitch), cosf(s.yaw) * cosf(s.pitch));
    r = norm(cross(f, v3(0, 1, 0)));
    u = cross(r, f);
}

// gamma from celerity so you never actually hit c
static float gammaOf(const Sim& s) { return sqrtf(1.0f + dot(s.cel, s.cel) / (s.c * s.c)); }

static V3 betaOf(const Sim& s) {
    if (s.useShotBeta) return s.shotBeta;
    return s.cel * (1.0f / (gammaOf(s) * s.c));
}

static std::string readFile(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static const char* kVert =
    "#version 330\n"
    "out vec2 vUv;\n"
    "void main() {\n"
    "    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);\n"
    "    vUv = p;\n"
    "    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);\n"
    "}\n";

static GLuint compile(GLenum type, const std::string& src) {
    GLuint sh = glCreateShader(type);
    const char* p = src.c_str();
    glShaderSource(sh, 1, &p, nullptr);
    glCompileShader(sh);
    GLint ok = 0;
    glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        static char log[16384];
        glGetShaderInfoLog(sh, sizeof log, nullptr, log);
        printf("shader error:\n%s\n", log);
        glDeleteShader(sh);
        return 0;
    }
    return sh;
}

static GLuint buildProgramSrc(const std::string& src);
static std::string gFragSrc;  // the city shader's source, the split-frame passes are built from it
static GLuint gPass[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
static GLuint buildProgram(const std::string& fragPath) {
    std::string src = readFile(fragPath);
    gFragSrc = src;
    for (GLuint& q : gPass) q = 0;  // rebuilt on next use
    if (src.empty()) {
        printf("cannot read %s\n", fragPath.c_str());
        return 0;
    }
    return buildProgramSrc(src);
}

static GLuint buildProgramSrc(const std::string& src) {
    GLuint vs = compile(GL_VERTEX_SHADER, kVert);
    GLuint fs = compile(GL_FRAGMENT_SHADER, src);
    if (!vs || !fs) return 0;
    GLuint prog = glCreateProgram();
    glAttachShader(prog, vs);
    glAttachShader(prog, fs);
    glLinkProgram(prog);
    glDeleteShader(vs);
    glDeleteShader(fs);
    GLint ok = 0;
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        static char log[16384];
        glGetProgramInfoLog(prog, sizeof log, nullptr, log);
        printf("link error:\n%s\n", log);
        glDeleteProgram(prog);
        return 0;
    }
    return prog;
}

static float gWhite[3];
// tone curve shared with city.frag (copied in so the denoise pass matches it exactly)
static const std::string gAgxSrc = R"GLSL(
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
)GLSL";
static std::string gSpecDir;
// previous frame's camera, for motion blur (only set while rendering a path)
static bool gHavePrev = false;
static V3 gPrevPos, gPrevF, gPrevR, gPrevU;
static double gPrevWorld = 0.0;
static int gFrameNo = 0;
static GLuint gClassTex = 0, gSpecTex = 0, gAlbTex = 0, gNrmTex = 0;
static std::string gTexDir;

// measured material spectra + the rgb->spectrum table, both made by spectra/make_spectra.py
static void loadSpectra() {
    std::string a = readFile(gSpecDir + "classes.bin");
    std::string b = readFile(gSpecDir + "rgb2spec.bin");
    if (a.size() != 11 * 64 * 4 || b.size() != 96 * 32 * 32 * 3 * 4) {
        printf("spectra tables missing or wrong size in %s (run make_spectra.py)\n", gSpecDir.c_str());
        exit(1);
    }
    glGenTextures(1, &gClassTex);
    glBindTexture(GL_TEXTURE_2D, gClassTex);
    glTexImage2D(GL_TEXTURE_2D, 0, 0x822E, 64, 11, 0, 0x1903, GL_FLOAT, a.data());  // R32F, RED
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, 0x812F);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, 0x812F);
    glGenTextures(1, &gSpecTex);
    glBindTexture(0x806F, gSpecTex);  // 3d
    glTexImage3D(0x806F, 0, 0x8815, 32, 32, 96, 0, GL_RGB, GL_FLOAT, b.data());  // RGB32F
    glTexParameteri(0x806F, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(0x806F, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(0x806F, GL_TEXTURE_WRAP_S, 0x812F);
    glTexParameteri(0x806F, GL_TEXTURE_WRAP_T, 0x812F);
    glTexParameteri(0x806F, 0x8072, 0x812F);
    glBindTexture(GL_TEXTURE_2D, 0);

    // photo textures: 7 layers of 1024x1024, colour (srgb) and normal maps, made by textures/make_textures.py
    std::string ta = readFile(gTexDir + "albedo.raw");
    std::string tn = readFile(gTexDir + "normal.raw");
    if (ta.size() != 7u * 1024 * 1024 * 3 || tn.size() != ta.size()) {
        printf("textures missing in %s (run make_textures.py)\n", gTexDir.c_str());
        exit(1);
    }
    GLuint* ids[2] = {&gAlbTex, &gNrmTex};
    const std::string* data[2] = {&ta, &tn};
    for (int k = 0; k < 2; k++) {
        glGenTextures(1, ids[k]);
        glBindTexture(0x8C1A, *ids[k]);  // 2d array
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glTexImage3D(0x8C1A, 0, k == 0 ? 0x8C41 : 0x8051, 1024, 1024, 7, 0, GL_RGB, GL_UNSIGNED_BYTE, data[k]->data());  // SRGB8 / RGB8
        glGenerateMipmap(0x8C1A);
        glTexParameteri(0x8C1A, GL_TEXTURE_MIN_FILTER, 0x2703);  // trilinear
        glTexParameteri(0x8C1A, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(0x8C1A, GL_TEXTURE_WRAP_S, GL_REPEAT);
        glTexParameteri(0x8C1A, GL_TEXTURE_WRAP_T, GL_REPEAT);
        glTexParameterf(0x8C1A, 0x84FE, 16.0f);  // anisotropic, the road is always at a grazing angle
    }
    glBindTexture(0x8C1A, 0);
}

#include "mesh.h"

static void setUniforms(GLuint prog, const Sim& s, int w, int h, bool raw, int denoise) {
    V3 f, r, u;
    basis(s, f, r, u);
    V3 b = betaOf(s);
    // default: sun up and to the left, (-0.5, 0.78, -0.42)
    V3 sun = s.atmo ? v3(sinf(s.sunAz) * cosf(s.sunEl), sinf(s.sunEl), cosf(s.sunAz) * cosf(s.sunEl)) : norm(v3(-0.5f, 0.78f, -0.42f));
    glViewport(0, 0, w, h);
    glUseProgram(prog);
    if (!gClassTex) loadSpectra();
    glActiveTexture(0x84C1);
    glBindTexture(GL_TEXTURE_2D, gClassTex);
    glActiveTexture(0x84C2);
    glBindTexture(0x806F, gSpecTex);
    glActiveTexture(0x84C0);
    glUniform1i(glGetUniformLocation(prog, "uClassTex"), 1);
    glUniform1i(glGetUniformLocation(prog, "uSpecTex"), 2);
    glActiveTexture(0x84C0 + 7);
    glBindTexture(0x8C1A, gAlbTex);
    glActiveTexture(0x84C0 + 8);
    glBindTexture(0x8C1A, gNrmTex);
    glActiveTexture(0x84C0);
    glUniform1i(glGetUniformLocation(prog, "uAlbTex"), 7);
    glUniform1i(glGetUniformLocation(prog, "uNrmTex"), 8);
    glUniform2f(glGetUniformLocation(prog, "uRes"), (float)w, (float)h);
    glUniform3f(glGetUniformLocation(prog, "uCamPos"), s.pos.x, s.pos.y, s.pos.z);
    glUniform3f(glGetUniformLocation(prog, "uCamF"), f.x, f.y, f.z);
    glUniform3f(glGetUniformLocation(prog, "uCamR"), r.x, r.y, r.z);
    glUniform3f(glGetUniformLocation(prog, "uCamU"), u.x, u.y, u.z);
    V3 p0 = gHavePrev ? gPrevPos : s.pos, f0 = gHavePrev ? gPrevF : f, r0 = gHavePrev ? gPrevR : r, u0 = gHavePrev ? gPrevU : u;
    glUniform3f(glGetUniformLocation(prog, "uCamPos0"), p0.x, p0.y, p0.z);
    glUniform3f(glGetUniformLocation(prog, "uCamF0"), f0.x, f0.y, f0.z);
    glUniform3f(glGetUniformLocation(prog, "uCamR0"), r0.x, r0.y, r0.z);
    glUniform3f(glGetUniformLocation(prog, "uCamU0"), u0.x, u0.y, u0.z);
    glUniform1f(glGetUniformLocation(prog, "uTime0"), (float)(gHavePrev ? gPrevWorld : s.world));
    glUniform1f(glGetUniformLocation(prog, "uTanHalf"), tanf(s.fov * 0.5f * 3.14159265f / 180.0f));
    glUniform3f(glGetUniformLocation(prog, "uBeta"), b.x, b.y, b.z);
    glUniform1f(glGetUniformLocation(prog, "uC"), s.c);
    glUniform1f(glGetUniformLocation(prog, "uTime"), (float)s.world);
    glUniform1i(glGetUniformLocation(prog, "uFx"), s.fx);
    glUniform1f(glGetUniformLocation(prog, "uExposure"), s.exposure * (s.autoExp ? s.gain : 1.0f));
    glUniform1i(glGetUniformLocation(prog, "uRaw"), raw ? 1 : 0);
    glUniform1i(glGetUniformLocation(prog, "uSpp"), raw ? 1 : s.spp);
    glUniform3f(glGetUniformLocation(prog, "uWhite"), gWhite[0], gWhite[1], gWhite[2]);
    glUniform3f(glGetUniformLocation(prog, "uSun"), sun.x, sun.y, sun.z);
    glUniform1f(glGetUniformLocation(prog, "uSplit"), s.split);
    glUniform1f(glGetUniformLocation(prog, "uCarBeta"), s.carBeta);
    glUniform1i(glGetUniformLocation(prog, "uTraffic"), s.traffic ? 1 : 0);
    glUniform1i(glGetUniformLocation(prog, "uDenoise"), denoise);
    // kasten & young air mass for the sun's elevation (only with --sun, without it the sky looks like before)
    float elDeg = std::max(asinf(std::max(sun.y, -0.05f)) * 57.29578f, -0.9f);
    float airmass = 1.0f / (sinf(elDeg / 57.29578f) + 0.50572f * powf(elDeg + 6.07995f, -1.6364f));
    glUniform1f(glGetUniformLocation(prog, "uAirmass"), s.atmo ? airmass : 0.0f);
    glUniform1i(glGetUniformLocation(prog, "uLegacy"), s.legacy);
    glUniform1i(glGetUniformLocation(prog, "uProf"), getenv("LS_PROF") ? atoi(getenv("LS_PROF")) : 0);
    bindMesh(prog);
}

// split frame for the test street. the full shader is so big the gpu runs few pixels at once and
// ray tracing in it crawls (40x slower than the same rays in a small shader). so per sample:
//   A: small shader traces camera ray, sun shadow, bounce ray + its shadow, stores the hits (8 targets)
//   B: small shader traces the mirror ray + its shadow (4 targets)
//   S: the full shader shades from the stored hits, no tracing; samples add up with blending
// then a tiny pass divides by the sample count into the denoise targets.
static const char* kResolveFrag = R"GLSL(#version 330
uniform sampler2D a0;
uniform sampler2D a1;
uniform sampler2D a2;
uniform sampler2D a3;
uniform float uInvN;
layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;
layout(location = 2) out vec4 o2;
layout(location = 3) out vec4 o3;
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    vec4 x0 = texelFetch(a0, p, 0), x1 = texelFetch(a1, p, 0), x2 = texelFetch(a2, p, 0), x3 = texelFetch(a3, p, 0);
    o0 = vec4(x0.rgb * uInvN, x0.a);
    o1 = vec4(x1.rgb * uInvN, x1.a);
    o2 = vec4(x2.rgb * uInvN, x2.a);
    o3 = vec4(x3.rgb * uInvN, x3.a);
}
)GLSL";
static GLuint gProgRes = 0;
static GLuint gRecArr = 0, gAccTex[4], gFboE = 0, gFboS = 0;
static int gRecW = 0, gRecH = 0;

static GLuint passProgram(const char* def, bool noMesh, bool movers = false) {
    std::string src = gFragSrc;
    size_t v = src.find("#version 330");
    if (v != std::string::npos) src.replace(v, 12, "#version 460");
    std::string defs = std::string("#define PASSES\n#define ") + def + "\n" + (noMesh ? "#define NOMESH\n" : "") + (movers ? "#define MOVERS\n" : "");
    src.insert(src.find('\n') + 1, defs);
    GLuint p = buildProgramSrc(src);
    if (!p) {
        printf("pass %s failed to build\n", def);
        exit(1);
    }
    return p;
}

static void bindTex(GLuint prog, const char* name, int unit, GLuint tex) {
    glActiveTexture(0x84C0 + unit);
    glBindTexture(GL_TEXTURE_2D, tex);
    glUniform1i(glGetUniformLocation(prog, name), unit);
}

static void meshFrame(const Sim& s, int w, int h) {
    GLint prev = 0;
    glGetIntegerv(0x8CA6, &prev);
    // 0 MESHP, 1 MESHP movers, 2 PROCA, 3 MESHS, 4 MESHS movers, 5 PROCB, 6 MESHB, 7 MESHB movers, 8 SHADEPASS
    if (!gPass[0]) {
        gPass[0] = passProgram("MESHP", false);
        gPass[1] = passProgram("MESHP", false, true);
        gPass[2] = passProgram("PROCA", true);
        gPass[3] = passProgram("MESHS", false);
        gPass[4] = passProgram("MESHS", false, true);
        gPass[5] = passProgram("PROCB", true);
        gPass[6] = passProgram("MESHB", false);
        gPass[7] = passProgram("MESHB", false, true);
        gPass[8] = passProgram("SHADEPASS", false);
    }
    if (!gProgRes) gProgRes = buildProgramSrc(kResolveFrag);
    if (gRecW != w || gRecH != h) {
        if (gRecArr) {
            glDeleteTextures(1, &gRecArr);
            glDeleteTextures(4, gAccTex);
            glDeleteFramebuffers(1, &gFboE);
            glDeleteFramebuffers(1, &gFboS);
        }
        // hit records: 16 rgba32f layers per pixel
        glGenTextures(1, &gRecArr);
        glBindTexture(0x8C1A, gRecArr);
        glTexImage3D(0x8C1A, 0, 0x8814, w, h, 16, 0, GL_RGBA, GL_FLOAT, nullptr);
        glTexParameteri(0x8C1A, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(0x8C1A, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glBindTexture(0x8C1A, 0);
        // the record passes only write images: a framebuffer with no attachments, just a size
        glGenFramebuffers(1, &gFboE);
        glBindFramebuffer(GL_FRAMEBUFFER, gFboE);
        glFramebufferParameteri(GL_FRAMEBUFFER, 0x9310, w);
        glFramebufferParameteri(GL_FRAMEBUFFER, 0x9311, h);
        // sums of the shaded samples
        glGenTextures(4, gAccTex);
        glGenFramebuffers(1, &gFboS);
        glBindFramebuffer(GL_FRAMEBUFFER, gFboS);
        for (int i = 0; i < 4; i++) {
            glBindTexture(GL_TEXTURE_2D, gAccTex[i]);
            glTexImage2D(GL_TEXTURE_2D, 0, 0x8814, w, h, 0, GL_RGBA, GL_FLOAT, nullptr);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0 + i, GL_TEXTURE_2D, gAccTex[i], 0);
        }
        GLenum bufs[4] = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT0 + 1, GL_COLOR_ATTACHMENT0 + 2, GL_COLOR_ATTACHMENT0 + 3};
        glDrawBuffers(4, bufs);
        if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
            printf("split-frame targets incomplete\n");
            exit(1);
        }
        gRecW = w;
        gRecH = h;
    }
    int n = std::max(s.spp, 1);
    bool timing = getenv("LS_PASSTIME") != nullptr;
    double tp[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    LARGE_INTEGER qf, qa, qb;
    QueryPerformanceFrequency(&qf);
    if (timing) {
        glFinish();
        QueryPerformanceCounter(&qa);
    }
    for (int i = 0; i < n; i++) {
        for (int k = 0; k < 9; k++) {
            if ((k == 1 || k == 4 || k == 7) && !s.traffic) continue;  // no moving traffic, no mover passes
            GLuint prog = gPass[k];
            glBindFramebuffer(GL_FRAMEBUFFER, k == 8 ? gFboS : gFboE);
            if (k == 8 && i == 0) {
                glClearColor(0, 0, 0, 0);
                glClear(GL_COLOR_BUFFER_BIT);
            }
            setUniforms(prog, s, w, h, false, 1);
            glUniform1i(glGetUniformLocation(prog, "uSampleIdx"), i);
            glBindImageTexture(0, gRecArr, 0, GL_TRUE, 0, 0x88BA, 0x8814);  // read-write, rgba32f
            glUniform1i(glGetUniformLocation(prog, "uRec"), 0);
            if (k == 8) {
                glEnable(GL_BLEND);
                glBlendFunc(GL_ONE, GL_ONE);
            }
            glDrawArrays(GL_TRIANGLES, 0, 3);
            if (k == 8) glDisable(GL_BLEND);
            glMemoryBarrier(0x20);  // image access: the next pass reads what this one wrote
            if (timing) {
                glFinish();
                QueryPerformanceCounter(&qb);
                tp[k] += (qb.QuadPart - qa.QuadPart) * 1000.0 / qf.QuadPart;
                qa = qb;
            }
        }
        glFlush();
    }
    if (timing) printf("passes %dx%d: mesh cam %.0f + movers %.0f, city %.0f, mesh rays %.0f + movers %.0f, city shadows %.0f, mesh shadows %.0f + movers %.0f, shade %.0f ms\n", w, h, tp[0], tp[1], tp[2], tp[3], tp[4], tp[5], tp[6], tp[7], tp[8]);
    glBindFramebuffer(GL_FRAMEBUFFER, (GLuint)prev);
    glUseProgram(gProgRes);
    const char* an[4] = {"a0", "a1", "a2", "a3"};
    for (int k = 0; k < 4; k++) bindTex(gProgRes, an[k], 17 + k, gAccTex[k]);
    glUniform1f(glGetUniformLocation(gProgRes, "uInvN"), 1.0f / n);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glActiveTexture(0x84C0);
}

static void drawPass(GLuint prog, const Sim& s, int w, int h, bool raw, int denoise) {
    if (gMeshOn && !raw && denoise == 1 && !getenv("LS_ONEPASS")) {
        glViewport(0, 0, w, h);
        meshFrame(s, w, h);
        return;
    }
    setUniforms(prog, s, w, h, raw, denoise);
    if (!gMeshOn) {
        glDrawArrays(GL_TRIANGLES, 0, 3);
        return;
    }
    // the meshes make one frame take seconds; windows resets the gpu after ~2 s per job,
    // so draw in strips and let each one finish on its own
    glEnable(0x0C11);  // scissor test
    int strip = 48;
    for (int y = 0; y < h; y += strip) {
        glScissor(0, y, w, std::min(strip, h - y));
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glFinish();
    }
    glDisable(0x0C11);
}

// denoise: the city shader writes tone-mapped colour + direct + bounce light + surface colour + normal/depth,
// this pass blurs only the bounce light, and only across pixels with the same normal and depth
static const char* kDenoiseFrag = R"GLSL(#version 330
uniform sampler2D tCol;
uniform sampler2D tDir;
uniform sampler2D tInd;
uniform sampler2D tAlb;
uniform int uDbg;
uniform int uFrame;
out vec4 o;
@AGX@
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    ivec2 sz = textureSize(tCol, 0);
    vec4 c0 = texelFetch(tCol, p, 0);
    vec4 d0 = texelFetch(tDir, p, 0);
    vec4 i0 = texelFetch(tInd, p, 0);
    vec4 a0 = texelFetch(tAlb, p, 0);
    vec3 col = c0.rgb;
    float z0 = c0.a;
    // lens glare: a little of the light spreads wide, like a real camera (mip chain of the direct light)
    vec2 uv = (vec2(p) + 0.5) / vec2(sz);
    // halo from the finer mips only, sampled in a ring: coarse mips (30x17 and below) drew blocks with an offset copy
    vec3 g4 = vec3(0.0);
    vec2 px1 = 1.0 / vec2(sz);
    for (int k = 0; k < 12; k++) {
        float a = 0.5235988 * float(k);
        g4 += textureLod(tDir, uv + vec2(cos(a), sin(a)) * px1 * 28.0, 4.0).rgb;
    }
    vec3 glow = 0.6 * textureLod(tDir, uv, 3.0).rgb + 0.4 * g4 / 12.0;
    // only light brighter than paper-white blooms, so shade stays deep
    vec3 extra = 0.06 * max(glow - 2.0, 0.0);
    extra = extra / (1.0 + extra / 0.3);  // soft cap: a thousand-times-brighter middle at 0.99c must not flood the whole frame
    if (z0 <= 0.0) col += agx(d0.rgb + i0.rgb + extra) - agx(d0.rgb);
    if (z0 > 0.0) {
        vec3 n0 = vec3(d0.a, i0.a, a0.a);
        vec3 sum = vec3(0.0);
        float ws = 0.0;
        for (int y = -3; y <= 3; y++) {
            for (int x = -3; x <= 3; x++) {
                ivec2 q = clamp(p + ivec2(x, y) * 2, ivec2(0), sz - 1);
                vec4 cq = texelFetch(tCol, q, 0);
                if (cq.a <= 0.0) continue;
                vec4 iq = texelFetch(tInd, q, 0);
                vec4 aq = texelFetch(tAlb, q, 0);
                vec3 nq = vec3(texelFetch(tDir, q, 0).a, iq.a, aq.a);
                float w = exp(-float(x * x + y * y) / 8.0) * pow(max(dot(n0, nq), 0.0), 16.0) *
                          exp(-abs(cq.a - z0) / (0.03 * z0 + 0.05));
                sum += w * iq.rgb / max(aq.rgb, vec3(0.02));
                ws += w;
            }
        }
        vec3 ind = ws > 0.0 ? sum / ws * max(a0.rgb, vec3(0.02)) : i0.rgb;
        col += agx(d0.rgb + ind + extra) - agx(d0.rgb);
        if (uDbg == 1) col = agx(d0.rgb);
        if (uDbg == 2) col = agx(i0.rgb);
        if (uDbg == 3) col = agx(ind);
    }
    // soft vignette and a touch of grain, new every frame
    vec2 vc = uv - 0.5;
    col *= 1.0 - 0.22 * dot(vc, vc) * 2.0;
    uint hs = uint(p.x) * 1973u ^ uint(p.y) * 9277u ^ uint(uFrame) * 26699u;
    hs = hs * 747796405u + 2891336453u;
    hs = ((hs >> ((hs >> 28u) + 4u)) ^ hs) * 277803737u;
    float gr = float((hs >> 22u) ^ hs & 0xffffu) / 65536.0 - 0.5;
    // grain goes on after the display curve, otherwise the dark parts get way too much of it
    o = vec4(clamp(srgb(clamp(col, 0.0, 1.0)) + gr * 0.008, 0.0, 1.0), 1.0);
}
)GLSL";

static GLuint gDnProg = 0, gDnFbo = 0, gDnTex[4] = {0, 0, 0, 0};
static int gDnW = 0, gDnH = 0;

static void draw(GLuint prog, const Sim& s, int w, int h, bool raw = false) {
    if (raw || glGetUniformLocation(prog, "uDenoise") < 0) {
        drawPass(prog, s, w, h, raw, 0);  // old shaders draw straight out
        return;
    }
    GLint prev = 0;
    glGetIntegerv(0x8CA6, &prev);  // whatever fbo the caller had bound
    if (!gDnProg) {
        std::string src = kDenoiseFrag;
        src.replace(src.find("@AGX@"), 5, gAgxSrc);
        gDnProg = buildProgramSrc(src);
        if (!gDnProg) exit(1);
    }
    if (gDnW != w || gDnH != h) {
        if (gDnFbo) {
            glDeleteFramebuffers(1, &gDnFbo);
            glDeleteTextures(4, gDnTex);
        }
        glGenTextures(4, gDnTex);
        glGenFramebuffers(1, &gDnFbo);
        glBindFramebuffer(GL_FRAMEBUFFER, gDnFbo);
        for (int i = 0; i < 4; i++) {
            glBindTexture(GL_TEXTURE_2D, gDnTex[i]);
            glTexImage2D(GL_TEXTURE_2D, 0, 0x881A, w, h, 0, GL_RGBA, GL_FLOAT, nullptr);  // RGBA16F
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, i == 1 ? 0x2703 : GL_NEAREST);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, i == 1 ? GL_LINEAR : GL_NEAREST);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, 0x812F);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, 0x812F);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0 + i, GL_TEXTURE_2D, gDnTex[i], 0);
        }
        gDnW = w;
        gDnH = h;
    }
    glBindFramebuffer(GL_FRAMEBUFFER, gDnFbo);
    GLenum bufs[4] = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT0 + 1, GL_COLOR_ATTACHMENT0 + 2, GL_COLOR_ATTACHMENT0 + 3};
    glDrawBuffers(4, bufs);
    drawPass(prog, s, w, h, false, 1);
    glBindTexture(GL_TEXTURE_2D, gDnTex[1]);
    glGenerateMipmap(GL_TEXTURE_2D);  // for the glare
    glBindFramebuffer(GL_FRAMEBUFFER, (GLuint)prev);
    glViewport(0, 0, w, h);
    glUseProgram(gDnProg);
    const char* names[4] = {"tCol", "tDir", "tInd", "tAlb"};
    for (int i = 0; i < 4; i++) {
        glActiveTexture(0x84C0 + 3 + i);
        glBindTexture(GL_TEXTURE_2D, gDnTex[i]);
        glUniform1i(glGetUniformLocation(gDnProg, names[i]), 3 + i);
    }
    glUniform1i(glGetUniformLocation(gDnProg, "uFrame"), gFrameNo++);
    glUniform1i(glGetUniformLocation(gDnProg, "uDbg"), getenv("LS_DNDEBUG") ? atoi(getenv("LS_DNDEBUG")) : 0);
    glActiveTexture(0x84C0);
    glDrawArrays(GL_TRIANGLES, 0, 3);
}

// hud  gdi draws the text, tiny shader puts it on top

static const char* kHudFrag =
    "#version 330\n"
    "uniform sampler2D uTex;\n"
    "uniform vec2 uRes;\n"
    "uniform float uSh;\n"
    "out vec4 o;\n"
    "float ink(vec2 uv) {\n"
    "    vec4 t = texture(uTex, uv);\n"
    "    return max(t.g, t.b);\n"
    "}\n"
    "void main() {\n"
    "    vec2 uv = vec2(gl_FragCoord.x / uRes.x, 1.0 - gl_FragCoord.y / uRes.y);\n"
    "    vec2 px = 1.0 / uRes;\n"
    "    vec2 off = vec2(0.5, 0.8) * uSh * px;\n"
    "    float sh = 0.0;\n"
    "    for (int y = -2; y <= 2; y++)\n"
    "        for (int x = -2; x <= 2; x++) sh += ink(uv - off + vec2(x, y) * uSh * 0.45 * px);\n"
    "    sh = min(sh / 25.0 * 1.6, 1.0) * 0.6;\n"
    "    vec4 t = texture(uTex, uv);\n"
    "    vec3 c = vec3(0.0);\n"
    "    float a = sh;\n"
    "    c = vec3(0.784, 1.0, 0.235) * t.g + c * (1.0 - t.g);\n"
    "    a = t.g + a * (1.0 - t.g);\n"
    "    c = vec3(t.b) + c * (1.0 - t.b);\n"
    "    a = t.b + a * (1.0 - t.b);\n"
    "    o = vec4(c, a);\n"
    "}\n";

static const COLORREF kLime = RGB(0, 255, 0);
static const COLORREF kWhite = RGB(0, 0, 255);
static const COLORREF kGrey = RGB(0, 0, 135);

struct Hud {
    HDC dc = nullptr;
    HBITMAP bmp = nullptr;
    uint8_t* bits = nullptr;
    int w = 0, h = 0;
    int fontH = 0;
    HFONT big = nullptr, mid = nullptr, label = nullptr, text = nullptr;
    GLuint tex = 0, prog = 0;
    int texW = 0, texH = 0;
    std::wstring last;
    bool fontsLoaded = false;
};
static Hud gHud;
static std::string gRoot;

static HFONT makeFont(int px, int weight, const wchar_t* face) {
    return CreateFontW(-px, 0, 0, 0, weight, 0, 0, 0, DEFAULT_CHARSET, OUT_TT_PRECIS, CLIP_DEFAULT_PRECIS,
                       ANTIALIASED_QUALITY, DEFAULT_PITCH, face);
}

static void hudFonts(Hud& u, int h) {
    if (!u.fontsLoaded) {
        u.fontsLoaded = true;
        const char* files[] = {"BigShouldersDisplay[wght].ttf", "Barlow-SemiBold.ttf", "Barlow-Bold.ttf"};
        for (const char* f : files) {
            std::string p = gRoot + "\\library\\fonts\\" + f;
            if (!AddFontResourceExA(p.c_str(), FR_PRIVATE, 0)) printf("font not loaded: %s\n", p.c_str());
        }
    }
    if (u.fontH == h) return;
    for (HFONT f : {u.big, u.mid, u.label, u.text})
        if (f) DeleteObject(f);
    float k = h / 1080.0f;
    u.big = makeFont((int)(74 * k), FW_EXTRABOLD, L"Big Shoulders Display");
    u.mid = makeFont((int)(50 * k), FW_BOLD, L"Big Shoulders Display");
    u.label = makeFont((int)(19 * k), FW_SEMIBOLD, L"Barlow SemiBold");
    u.text = makeFont((int)(22 * k), FW_SEMIBOLD, L"Barlow SemiBold");
    u.fontH = h;
}

static void hudSurface(Hud& u, int w, int h) {
    if (u.w == w && u.h == h && u.dc) return;
    if (u.bmp) DeleteObject(u.bmp);
    if (!u.dc) u.dc = CreateCompatibleDC(nullptr);
    BITMAPINFO bi = {};
    bi.bmiHeader.biSize = sizeof bi.bmiHeader;
    bi.bmiHeader.biWidth = w;
    bi.bmiHeader.biHeight = -h;
    bi.bmiHeader.biPlanes = 1;
    bi.bmiHeader.biBitCount = 32;
    bi.bmiHeader.biCompression = BI_RGB;
    u.bmp = CreateDIBSection(u.dc, &bi, DIB_RGB_COLORS, (void**)&u.bits, nullptr, 0);
    SelectObject(u.dc, u.bmp);
    SetBkMode(u.dc, TRANSPARENT);
    u.w = w;
    u.h = h;
    u.last.clear();
}

struct HudText {
    HFONT font;
    int x, y;
    COLORREF col;
    int align;
    int track;
    std::wstring s;
};

static void hudPut(std::vector<HudText>& out, HFONT f, float x, float y, COLORREF col, const std::wstring& s, int align = 0,
                   int track = 0) {
    out.push_back({f, (int)lroundf(x), (int)lroundf(y), col, align, track, s});
}

static std::wstring wfmt(const wchar_t* f, ...) {
    wchar_t buf[256];
    va_list a;
    va_start(a, f);
    _vsnwprintf(buf, 255, f, a);
    va_end(a);
    buf[255] = 0;
    return buf;
}

static float gammaOf(const Sim& s);
static V3 betaOf(const Sim& s);

// hud levels: 0 off, 1 just the speed, 2 speed + both clocks
// no boxes, just text w a shadow. the boxes looked mid fr
static void hudLayout(Hud& u, const Sim& s, int w, int h, std::vector<HudText>& t) {
    float k = h / 1080.0f;
    float W = w / k;
    int tr = (int)lroundf(2.0f * k);
    float bl = len(betaOf(s));
    bool split = s.split > 0.0f && s.split < 1.0f;

    // y is the baseline not the top, learned that the hard way
    if (!split) hudPut(t, u.big, 54 * k, 1030 * k, kLime, bl >= 0.99f ? wfmt(L"%.3fc", bl) : wfmt(L"%.2fc", bl));
    if (s.hud >= 2) {
        hudPut(t, u.label, 252 * k, 984 * k, kGrey, L"YOUR WATCH", 0, tr);
        hudPut(t, u.mid, 250 * k, 1030 * k, kWhite, wfmt(L"%.1f s", s.tau));
        hudPut(t, u.label, 432 * k, 984 * k, kGrey, L"CITY CLOCKS", 0, tr);
        hudPut(t, u.mid, 430 * k, 1030 * k, kWhite, wfmt(L"%.1f s", s.world));
    }
    if (split) {
        hudPut(t, u.text, s.split * W * 0.5f * k, 72 * k, kWhite, L"NEWTON", 1, tr);
        hudPut(t, u.text, (s.split * W + W) * 0.5f * k, 72 * k, kLime, L"RELATIVITY", 1, tr);
    }
}

static void hudDraw(const Sim& s, int w, int h) {
    Hud& u = gHud;
    if (!u.prog) {
        GLuint vs = compile(GL_VERTEX_SHADER, kVert);
        GLuint fs = compile(GL_FRAGMENT_SHADER, kHudFrag);
        u.prog = glCreateProgram();
        glAttachShader(u.prog, vs);
        glAttachShader(u.prog, fs);
        glLinkProgram(u.prog);
        glDeleteShader(vs);
        glDeleteShader(fs);
        glGenTextures(1, &u.tex);
    }
    hudSurface(u, w, h);
    hudFonts(u, h);
    std::vector<HudText> t;
    hudLayout(u, s, w, h, t);
    std::wstring sig;
    for (auto& x : t) sig += x.s + L"|" + std::to_wstring(x.x) + L"," + std::to_wstring(x.y) + L"," + std::to_wstring(x.col);
    glBindTexture(GL_TEXTURE_2D, u.tex);
    if (sig != u.last || u.texW != w || u.texH != h) {
        memset(u.bits, 0, (size_t)w * h * 4);
        for (auto& x : t) {
            SelectObject(u.dc, x.font);
            SetTextColor(u.dc, x.col);
            SetTextCharacterExtra(u.dc, x.track);
            SetTextAlign(u.dc, TA_BASELINE | (x.align == 1 ? TA_CENTER : x.align == 2 ? TA_RIGHT : TA_LEFT));
            TextOutW(u.dc, x.x, x.y, x.s.c_str(), (int)x.s.size());
        }
        GdiFlush();
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, 0x812F);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, 0x812F);
        if (u.texW != w || u.texH != h) {
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_BGRA, GL_UNSIGNED_BYTE, u.bits);
            u.texW = w;
            u.texH = h;
        } else {
            glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, GL_BGRA, GL_UNSIGNED_BYTE, u.bits);
        }
        u.last = sig;
    }
    glViewport(0, 0, w, h);
    glUseProgram(u.prog);
    glUniform2f(glGetUniformLocation(u.prog, "uRes"), (float)w, (float)h);
    glUniform1f(glGetUniformLocation(u.prog, "uSh"), 3.0f * h / 1080.0f);
    glUniform1i(glGetUniformLocation(u.prog, "uTex"), 0);
    glEnable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glDisable(GL_BLEND);
}

static uint32_t gCrc[256];

static void crcInit() {
    for (uint32_t n = 0; n < 256; n++) {
        uint32_t c = n;
        for (int k = 0; k < 8; k++) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
        gCrc[n] = c;
    }
}

static uint32_t crc(const uint8_t* p, size_t n) {
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; i++) c = gCrc[(c ^ p[i]) & 255] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

static void put32(std::vector<uint8_t>& v, uint32_t x) {
    v.push_back((uint8_t)(x >> 24));
    v.push_back((uint8_t)(x >> 16));
    v.push_back((uint8_t)(x >> 8));
    v.push_back((uint8_t)x);
}

static void chunk(std::vector<uint8_t>& out, const char* type, const std::vector<uint8_t>& data) {
    put32(out, (uint32_t)data.size());
    size_t at = out.size();
    out.insert(out.end(), type, type + 4);
    out.insert(out.end(), data.begin(), data.end());
    put32(out, crc(&out[at], data.size() + 4));
}

// png by hand, zero compression bc lazy
static bool writePng(const std::string& path, int w, int h, const std::vector<uint8_t>& rgb) {
    std::vector<uint8_t> raw;
    raw.reserve((size_t)(w * 3 + 1) * h);
    for (int y = h - 1; y >= 0; y--) {
        raw.push_back(0);
        raw.insert(raw.end(), rgb.begin() + (size_t)y * w * 3, rgb.begin() + (size_t)(y + 1) * w * 3);
    }
    std::vector<uint8_t> z = {0x78, 0x01};
    size_t pos = 0;
    while (pos < raw.size()) {
        size_t n = std::min<size_t>(65535, raw.size() - pos);
        uint16_t len16 = (uint16_t)n;
        uint16_t nlen = (uint16_t)~len16;
        z.push_back(pos + n == raw.size() ? 1 : 0);
        z.push_back((uint8_t)(len16 & 255));
        z.push_back((uint8_t)(len16 >> 8));
        z.push_back((uint8_t)(nlen & 255));
        z.push_back((uint8_t)(nlen >> 8));
        z.insert(z.end(), raw.begin() + pos, raw.begin() + pos + n);
        pos += n;
    }
    uint32_t a = 1, b = 0;
    for (uint8_t c : raw) {
        a = (a + c) % 65521;
        b = (b + a) % 65521;
    }
    put32(z, (b << 16) | a);
    std::vector<uint8_t> ihdr;
    put32(ihdr, (uint32_t)w);
    put32(ihdr, (uint32_t)h);
    ihdr.insert(ihdr.end(), {8, 2, 0, 0, 0});
    std::vector<uint8_t> out = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
    chunk(out, "IHDR", ihdr);
    chunk(out, "IDAT", z);
    chunk(out, "IEND", {});
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return false;
    fwrite(out.data(), 1, out.size(), f);
    fclose(f);
    return true;
}

static bool shoot(GLuint prog, const Sim& s, int w, int h, const std::string& path) {
    GLuint tex = 0, fbo = 0;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    bool ok = glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;
    std::vector<uint8_t> px((size_t)w * h * 3);
    if (ok) {
        draw(prog, s, w, h);
        if (s.hud) hudDraw(s, w, h);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glPixelStorei(GL_PACK_ALIGNMENT, 1);
        glReadPixels(0, 0, w, h, GL_RGB, GL_UNSIGNED_BYTE, px.data());
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &tex);
    if (!ok) {
        printf("framebuffer incomplete\n");
        return false;
    }
    if (!writePng(path, w, h, px)) {
        printf("cannot write %s\n", path.c_str());
        return false;
    }
    printf("saved %s\n", path.c_str());
    return true;
}

static const float kMeterKey = 0.111f;  // exposure targets, tuned by eye
static const float kPeakKey = 2.5f;

static float meter(GLuint prog, const Sim& s, float* peak = nullptr) {
    const int w = 96, h = 54;
    static GLuint tex = 0, fbo = 0;
    if (!fbo) {
        glGenTextures(1, &tex);
        glBindTexture(GL_TEXTURE_2D, tex);
        glTexImage2D(GL_TEXTURE_2D, 0, 0x881A, w, h, 0, GL_RGBA, GL_FLOAT, nullptr);
        glGenFramebuffers(1, &fbo);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    }
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    draw(prog, s, w, h, true);
    static float px[w * h];
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, w, h, GL_RED, GL_FLOAT, px);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    double sum = 0;
    for (int i = 0; i < w * h; i++) sum += log(std::max(px[i], 1e-5f));
    if (peak) {
        static float sorted[w * h];
        std::copy(px, px + w * h, sorted);
        std::nth_element(sorted, sorted + w * h * 95 / 100, sorted + w * h);
        *peak = sorted[w * h * 95 / 100];
    }
    return (float)exp(sum / (w * h));
}

static float targetGain(GLuint prog, const Sim& s, float* mean = nullptr, float* peak = nullptr) {
    float p = 0;
    float m = meter(prog, s, &p);
    if (mean) *mean = m;
    if (peak) *peak = p;
    return std::min(kMeterKey / std::max(m, 1e-6f), kPeakKey / std::max(p, 1e-6f));
}

// camera paths, keys are on my watch not city time
// moves same as live mode so the clocks stay right

static const float kDeg = 3.14159265f / 180.0f;

struct PathKey {
    float t = 0;
    std::map<std::string, float> v;
    bool hasPos = false;
    V3 pos;
};

static bool loadPath(const std::string& file, std::vector<PathKey>& keys, float& fps, float& end) {
    static const char* known[] = {"beta", "move", "yaw", "pitch", "fov", "split", "car", "c", "exp", "fx", "hud", "traffic", "world"};
    std::ifstream f(file);
    if (!f) {
        printf("cannot read %s\n", file.c_str());
        return false;
    }
    std::string line;
    int ln = 0;
    while (std::getline(f, line)) {
        ln++;
        size_t cut = line.find('#');
        if (cut != std::string::npos) line.resize(cut);
        std::istringstream ss(line);
        std::string word;
        if (!(ss >> word)) continue;
        if (word == "fps") {
            ss >> fps;
            continue;
        }
        if (word == "end") {
            ss >> end;
            continue;
        }
        if (word != "key") {
            printf("%s:%d: unknown line '%s'\n", file.c_str(), ln, word.c_str());
            return false;
        }
        PathKey k;
        std::string name;
        while (ss >> name) {
            if (name == "pos") {
                if (!(ss >> k.pos.x >> k.pos.y >> k.pos.z)) {
                    printf("%s:%d: pos needs three numbers\n", file.c_str(), ln);
                    return false;
                }
                k.hasPos = true;
                continue;
            }
            float x;
            if (!(ss >> x)) {
                printf("%s:%d: '%s' needs a number\n", file.c_str(), ln, name.c_str());
                return false;
            }
            if (name == "t") {
                k.t = x;
                continue;
            }
            bool ok = false;
            for (const char* q : known) ok = ok || name == q;
            if (!ok) {
                printf("%s:%d: unknown field '%s'\n", file.c_str(), ln, name.c_str());
                return false;
            }
            k.v[name] = x;
        }
        keys.push_back(k);
    }
    std::stable_sort(keys.begin(), keys.end(), [](const PathKey& a, const PathKey& b) { return a.t < b.t; });
    if (keys.empty()) {
        printf("%s: no keys\n", file.c_str());
        return false;
    }
    if (end <= 0) end = keys.back().t;
    return true;
}

static float pathValue(const std::vector<PathKey>& keys, const char* name, float t, float def, bool step = false,
                       bool* found = nullptr) {
    const PathKey* a = nullptr;
    const PathKey* b = nullptr;
    for (auto& k : keys) {
        if (!k.v.count(name)) continue;
        if (k.t <= t) a = &k;
        else if (!b) b = &k;
    }
    if (found) *found = a || b;
    if (!a && !b) return def;
    if (!a) return b->v.at(name);
    float va = a->v.at(name);
    if (step || !b) return va;
    float u = (t - a->t) / std::max(b->t - a->t, 1e-6f);
    u = u * u * (3.0f - 2.0f * u);
    return va + (b->v.at(name) - va) * u;
}

static int renderPath(GLuint prog, Sim s, const std::string& pathFile, const std::string& video,
                      const std::string& framesDir, int w, int h, int spp) {
    std::vector<PathKey> keys;
    float fps = 60.0f, end = 0.0f;
    if (!loadPath(pathFile, keys, fps, end)) return 1;
    int n = std::max(1, (int)ceilf(end * fps - 1e-3f));
    float dt = 1.0f / fps;

    GLuint tex = 0, fbo = 0;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
        printf("framebuffer incomplete\n");
        return 1;
    }

    FILE* pipe = nullptr;
    std::string base;
    if (!video.empty()) {
        char cmd[2048];
        snprintf(cmd, sizeof cmd,
                 "ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb24 -s %dx%d -r %g -i - "
                 "-vf \"vflip,scale=out_color_matrix=bt709:out_range=tv\" -c:v libx264 -preset slow -crf 12 "
                 "-pix_fmt yuv420p -colorspace bt709 -color_primaries bt709 -color_trc bt709 -movflags +faststart \"%s\"",
                 w, h, fps, video.c_str());
        pipe = _popen(cmd, "wb");
        if (!pipe) {
            printf("cannot start ffmpeg\n");
            return 1;
        }
        base = video.substr(0, video.find_last_of('.'));
    }
    if (!framesDir.empty()) {
        CreateDirectoryA(framesDir.c_str(), nullptr);
        if (base.empty()) base = framesDir + "\\telemetry";
    }
    FILE* csv = fopen((base + ".csv").c_str(), "w");
    if (csv) fprintf(csv, "frame,your_watch_s,city_s,beta,gamma,x,y,z,yaw_deg,pitch_deg,fx,car_beta,light_mps\n");

    s.useShotBeta = false;
    s.spp = spp;
    size_t nextCut = 0;
    int inside = 0;
    std::vector<uint8_t> px((size_t)w * h * 3);
    LARGE_INTEGER f0, a0, a1;
    QueryPerformanceFrequency(&f0);
    QueryPerformanceCounter(&a0);
    printf("%s: %d frames at %gx%g, %g fps, %d samples\n", pathFile.c_str(), n, (float)w, (float)h, fps, spp);
    for (int f = 0; f < n; f++) {
        float tau = f * dt;
        while (nextCut < keys.size() && keys[nextCut].t <= tau + 1e-5f) {
            const PathKey& k = keys[nextCut++];
            if (k.hasPos) s.pos = k.pos;
            if (k.v.count("world")) s.world = k.v.at("world");
            if (k.hasPos || k.v.count("world")) gHavePrev = false;  // a cut, dont smear across it
        }
        s.yaw = pathValue(keys, "yaw", tau, 0.0f) * kDeg;
        s.pitch = pathValue(keys, "pitch", tau, 0.0f) * kDeg;
        s.fov = pathValue(keys, "fov", tau, 70.0f);
        s.split = pathValue(keys, "split", tau, 0.0f);
        s.carBeta = pathValue(keys, "car", tau, 0.8f);
        s.c = pathValue(keys, "c", tau, 6.0f);
        s.exposure = pathValue(keys, "exp", tau, 1.0f);
        s.fx = (int)pathValue(keys, "fx", tau, 31.0f, true);
        s.hud = (int)lroundf(pathValue(keys, "hud", tau, 1.0f, true));
        s.traffic = pathValue(keys, "traffic", tau, 1.0f, true) != 0.0f;
        float beta = std::max(0.0f, std::min(pathValue(keys, "beta", tau, 0.0f), 0.9999f));
        bool hasMove = false;
        float mv = pathValue(keys, "move", tau, 0.0f, false, &hasMove);
        float moveYaw = hasMove ? mv * kDeg : s.yaw;
        float g = 1.0f / sqrtf(1.0f - beta * beta);
        s.cel = v3(sinf(moveYaw), 0.0f, cosf(moveYaw)) * (g * beta * s.c);
        s.tau = tau;

        if (s.autoExp) {
            float target = targetGain(prog, s);
            if (f == 0) s.gain = target;
            else s.gain = expf(logf(s.gain) + (logf(target) - logf(s.gain)) * (1.0f - expf(-dt / 0.35f)));
        }
        if (f == 0) gHavePrev = false;
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        draw(prog, s, w, h);
        basis(s, gPrevF, gPrevR, gPrevU);
        gPrevPos = s.pos;
        gPrevWorld = s.world;
        gHavePrev = true;
        if (s.hud) hudDraw(s, w, h);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glPixelStorei(GL_PACK_ALIGNMENT, 1);
        glReadPixels(0, 0, w, h, GL_RGB, GL_UNSIGNED_BYTE, px.data());
        if (pipe && fwrite(px.data(), 1, px.size(), pipe) != px.size()) {
            printf("ffmpeg stopped taking frames at frame %d\n", f);
            break;
        }
        if (!framesDir.empty()) {
            char name[64];
            snprintf(name, sizeof name, "\\%05d.png", f);
            writePng(framesDir + name, w, h, px);
        }
        if (csv)
            fprintf(csv, "%d,%.4f,%.4f,%.5f,%.5f,%.3f,%.3f,%.3f,%.2f,%.2f,%d,%.3f,%.3f\n", f, s.tau, s.world, beta, g, s.pos.x,
                    s.pos.y, s.pos.z, s.yaw / kDeg, s.pitch / kDeg, s.fx, s.carBeta, s.c);
        if (insideBuilding(s.pos)) inside++;
        s.world += g * dt;
        s.pos = s.pos + s.cel * dt;
        if ((f + 1) % 60 == 0 || f + 1 == n) {
            QueryPerformanceCounter(&a1);
            double sec = (a1.QuadPart - a0.QuadPart) / (double)f0.QuadPart;
            printf("  frame %d/%d  %.1f s elapsed, %.0f ms per frame\n", f + 1, n, sec, sec * 1000.0 / (f + 1));
        }
    }
    if (csv) fclose(csv);
    int rc = pipe ? _pclose(pipe) : 0;
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &tex);
    if (inside) printf("warning: the camera was inside a building for %d frames\n", inside);
    if (rc != 0) {
        printf("ffmpeg failed (%d)\n", rc);
        return 1;
    }
    if (!video.empty()) printf("saved %s\n", video.c_str());
    printf("telemetry %s.csv\n", base.c_str());
    return 0;
}

static Sim gSim;
static bool gCaptured = false;
static bool gQuit = false;
static bool gReload = false;
static bool gShot = false;
static int gW = 1280;
static int gH = 720;
static long gMdx = 0;
static long gMdy = 0;

static void capture(HWND hw, bool on) {
    if (on == gCaptured) return;
    gCaptured = on;
    if (on) {
        RECT rc;
        GetClientRect(hw, &rc);
        MapWindowPoints(hw, nullptr, (POINT*)&rc, 2);
        ClipCursor(&rc);
        while (ShowCursor(FALSE) >= 0) {
        }
    } else {
        ClipCursor(nullptr);
        while (ShowCursor(TRUE) < 0) {
        }
    }
}

static void onKey(HWND hw, WPARAM k) {
    Sim& s = gSim;
    switch (k) {
    case '1': s.fx ^= 1; break;
    case '2': s.fx ^= 2; break;
    case '3': s.fx ^= 4; break;
    case '4': s.fx ^= 8; break;
    case '5': s.fx ^= 16; break;
    case '0': s.fx = s.fx ? 0 : 31; break;
    case 'T': s.traffic = !s.traffic; break;
    case 'H': s.hud = (s.hud + 1) % 3; break;
    case 'N': s.carBeta = std::max(0.0f, s.carBeta - 0.05f); break;
    case 'M': s.carBeta = std::min(0.99f, s.carBeta + 0.05f); break;
    case 'V': s.split = s.split > 0.0f ? 0.0f : 0.5f; break;
    case 'E': s.autoExp = !s.autoExp; break;
    case 'Q': s.spp = s.spp == 1 ? 4 : 1; break;
    case 'R': s = Sim(); break;
    case VK_SPACE: s.cel = V3(); break;
    case VK_OEM_4: s.c /= 1.25f; break;
    case VK_OEM_6: s.c *= 1.25f; break;
    case VK_OEM_MINUS: s.exposure /= 1.25f; break;
    case VK_OEM_PLUS: s.exposure *= 1.25f; break;
    case VK_F5: gReload = true; break;
    case VK_F12: gShot = true; break;
    case VK_ESCAPE:
        if (gCaptured) capture(hw, false);
        else gQuit = true;
        break;
    }
}

static LRESULT CALLBACK wndProc(HWND hw, UINT m, WPARAM wp, LPARAM lp) {
    switch (m) {
    case WM_CLOSE: gQuit = true; return 0;
    case WM_SIZE:
        gW = std::max(1, (int)LOWORD(lp));
        gH = std::max(1, (int)HIWORD(lp));
        return 0;
    case WM_LBUTTONDOWN: capture(hw, true); return 0;
    case WM_KILLFOCUS: capture(hw, false); return 0;
    case WM_KEYDOWN:
        if (!(lp & (1 << 30))) onKey(hw, wp);
        return 0;
    case WM_INPUT: {
        RAWINPUT ri;
        UINT size = sizeof ri;
        if (GetRawInputData((HRAWINPUT)lp, RID_INPUT, &ri, &size, sizeof(RAWINPUTHEADER)) != (UINT)-1 &&
            ri.header.dwType == RIM_TYPEMOUSE && gCaptured) {
            gMdx += ri.data.mouse.lLastX;
            gMdy += ri.data.mouse.lLastY;
        }
        break;
    }
    }
    return DefWindowProcA(hw, m, wp, lp);
}

static bool down(int vk) { return (GetAsyncKeyState(vk) & 0x8000) != 0; }

static void step(Sim& s, HWND hw, float dt) {
    if (gCaptured) {
        s.yaw -= gMdx * 0.0022f;  // mouse feel, pure vibes
        s.pitch -= gMdy * 0.0022f;
        s.pitch = std::max(-1.5f, std::min(1.5f, s.pitch));
    }
    gMdx = gMdy = 0;
    V3 fwd = v3(sinf(s.yaw), 0, cosf(s.yaw));
    V3 right = norm(cross(fwd, v3(0, 1, 0)));
    V3 dir;
    if (GetForegroundWindow() == hw) {
        if (down('W')) dir = dir + fwd;
        if (down('S')) dir = dir - fwd;
        if (down('D')) dir = dir + right;
        if (down('A')) dir = dir - right;
    }
    float accel = down(VK_SHIFT) ? 14.0f : 5.0f;
    if (len(dir) > 0) {
        s.cel = s.cel + norm(dir) * (accel * dt);
    } else {
        s.cel = s.cel * expf(-1.8f * dt);
        if (len(s.cel) < 0.02f) s.cel = V3();
    }
    float maxCel = s.c * 40.0f;  // cap it, 0.9997c is plenty
    if (len(s.cel) > maxCel) s.cel = norm(s.cel) * maxCel;
    float g = gammaOf(s);
    // my watch ticks dt, the city ticks gamma dt
    s.tau += dt;
    s.world += g * dt;
    V3 move = s.cel * dt;
    V3 p = s.pos;
    V3 px = v3(p.x + move.x, p.y, p.z);
    if (!insideBuilding(px)) p = px;
    else s.cel.x = 0;
    V3 pz = v3(p.x, p.y, p.z + move.z);
    if (!insideBuilding(pz)) p = pz;
    else s.cel.z = 0;
    s.pos = p;
}

static std::string exeDir() {
    char buf[MAX_PATH];
    GetModuleFileNameA(nullptr, buf, MAX_PATH);
    std::string p = buf;
    return p.substr(0, p.find_last_of("\\/"));
}

int main(int argc, char** argv) {
    crcInit();
    whitePoint(gWhite);
    std::string dir = exeDir();
    std::string fragPath = dir + "\\src\\city.frag";
    gRoot = dir + "\\..\\..\\..";

    gSpecDir = dir + "\\spectra\\";
    gTexDir = dir + "\\textures\\";
    gMeshDir = dir + "\\assets\\street\\";
    if (getenv("LS_MESHDIR")) gMeshDir = std::string(getenv("LS_MESHDIR")) + "\\";  // another bake (e.g. the collision shell one below)
    std::string shotPath, pathFile, videoOut, framesOut;
    int hudArg = -1;
    int shotW = 1920, shotH = 1080;
    int bench = 0;
    int shotSpp = 16;
    Sim& s = gSim;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto num = [&](int k) { return (float)atof(argv[std::min(i + k, argc - 1)]); };
        if (a == "--shot" && i + 1 < argc) shotPath = argv[++i];
        else if (a == "--w") { shotW = (int)num(1); i++; }
        else if (a == "--h") { shotH = (int)num(1); i++; }
        else if (a == "--pos") { s.pos = v3(num(1), num(2), num(3)); i += 3; }
        else if (a == "--yaw") { s.yaw = num(1) * 3.14159265f / 180.0f; i++; }
        else if (a == "--pitch") { s.pitch = num(1) * 3.14159265f / 180.0f; i++; }
        else if (a == "--c") { s.c = num(1); i++; }
        else if (a == "--t") { s.world = num(1); i++; }
        else if (a == "--fx") { s.fx = (int)num(1); i++; }
        else if (a == "--exp") { s.exposure = num(1); i++; }
        else if (a == "--split") { s.split = num(1); i++; }
        else if (a == "--fov") { s.fov = num(1); i++; }
        else if (a == "--fixed") s.autoExp = false;
        else if (a == "--mesh") gMeshOn = true;
        else if (a == "--legacy") { s.legacy = (int)num(1); i++; }
        else if (a == "--sun") { s.sunAz = num(1) * 3.14159265f / 180.0f; s.sunEl = num(2) * 3.14159265f / 180.0f; s.atmo = true; i += 2; }
        else if (a == "--bench") { bench = (int)num(1); i++; }
        else if (a == "--spp") { shotSpp = (int)num(1); i++; }
        else if (a == "--carbeta") { s.carBeta = num(1); i++; }
        else if (a == "--traffic") { s.traffic = num(1) != 0.0f; i++; }
        else if (a == "--hud") { hudArg = (int)num(1); i++; }
        else if (a == "--path" && i + 1 < argc) pathFile = argv[++i];
        else if (a == "--video" && i + 1 < argc) videoOut = argv[++i];
        else if (a == "--frames" && i + 1 < argc) framesOut = argv[++i];
        else if (a == "--frag" && i + 1 < argc) fragPath = argv[++i];
        else if (a == "--beta") {
            V3 f, r, u;
            basis(s, f, r, u);
            s.shotBeta = f * num(1);
            s.useShotBeta = true;
            i++;
        }
    }
    bool pathMode = !pathFile.empty();
    bool shotMode = !shotPath.empty() || pathMode;
    if (pathMode && videoOut.empty() && framesOut.empty()) {
        printf("--path needs --video out.mp4 and/or --frames folder\n");
        return 1;
    }
    s.hud = hudArg < 0 ? (shotMode ? 0 : 2) : hudArg;
    if (shotMode && s.useShotBeta) {
        V3 f, r, u;
        basis(s, f, r, u);
        s.shotBeta = f * len(s.shotBeta);
    }

    HINSTANCE inst = GetModuleHandleA(nullptr);
    WNDCLASSA wc = {};
    wc.style = CS_OWNDC;
    wc.lpfnWndProc = wndProc;
    wc.hInstance = inst;
    wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
    wc.lpszClassName = "lightspeed";
    RegisterClassA(&wc);
    RECT rc = {0, 0, gW, gH};
    AdjustWindowRect(&rc, WS_OVERLAPPEDWINDOW, FALSE);
    HWND hw = CreateWindowA("lightspeed", "lightspeed", WS_OVERLAPPEDWINDOW | (shotMode ? 0 : WS_VISIBLE), CW_USEDEFAULT,
                            CW_USEDEFAULT, rc.right - rc.left, rc.bottom - rc.top, nullptr, nullptr, inst, nullptr);
    HDC dc = GetDC(hw);
    PIXELFORMATDESCRIPTOR pfd = {};
    pfd.nSize = sizeof pfd;
    pfd.nVersion = 1;
    pfd.dwFlags = PFD_DRAW_TO_WINDOW | PFD_SUPPORT_OPENGL | PFD_DOUBLEBUFFER;
    pfd.iPixelType = PFD_TYPE_RGBA;
    pfd.cColorBits = 32;
    pfd.cDepthBits = 24;
    SetPixelFormat(dc, ChoosePixelFormat(dc, &pfd), &pfd);
    HGLRC glrc = wglCreateContext(dc);
    wglMakeCurrent(dc, glrc);
    if (!loadGl()) return 1;
    printf("%s, gl %s\n", (const char*)glGetString(GL_RENDERER), (const char*)glGetString(GL_VERSION));

    GLuint vao = 0;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    GLuint prog = buildProgram(fragPath);
    if (!prog) return 1;

    if (pathMode) return renderPath(prog, s, pathFile, videoOut, framesOut, shotW, shotH, shotSpp);

    if (shotMode) {
        float m = 0, p = 0;
        float g = targetGain(prog, s, &m, &p);
        if (s.autoExp) s.gain = g;
        printf("meter %.4f peak %.3f gain %.3f\n", m, p, s.gain);
        s.spp = shotSpp;
        bool ok = shoot(prog, s, shotW, shotH, shotPath);
        if (bench > 0) {
            GLuint tex = 0, fbo = 0;
            glGenTextures(1, &tex);
            glBindTexture(GL_TEXTURE_2D, tex);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, shotW, shotH, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
            glGenFramebuffers(1, &fbo);
            LARGE_INTEGER f0, a0, a1;
            QueryPerformanceFrequency(&f0);
            glFinish();
            QueryPerformanceCounter(&a0);
            for (int i = 0; i < bench; i++) {
                glBindFramebuffer(GL_FRAMEBUFFER, fbo);
                glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
                draw(prog, s, shotW, shotH);
                targetGain(prog, s);
            }
            unsigned char probe[4];
            glBindFramebuffer(GL_FRAMEBUFFER, fbo);
            glReadPixels(shotW / 2, shotH / 2, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, probe);
            glFinish();
            QueryPerformanceCounter(&a1);
            double ms = (a1.QuadPart - a0.QuadPart) * 1000.0 / f0.QuadPart / bench;
            printf("%dx%d: %.2f ms per frame including metering (%.0f fps)\n", shotW, shotH, ms, 1000.0 / ms);
        }
        return ok ? 0 : 1;
    }

    typedef BOOL(APIENTRY * swapFn)(int);
    swapFn swapInterval = (swapFn)wglGetProcAddress("wglSwapIntervalEXT");
    if (swapInterval) swapInterval(1);

    RAWINPUTDEVICE rid = {1, 2, 0, hw};
    RegisterRawInputDevices(&rid, 1, sizeof rid);

    printf("click to look around, WASD to move, Shift to push harder, Space to stop\n");
    printf("1 aberration  2 colour shift  3 brightness  4 light delay  5 length contraction  0 all  V split view\n");
    printf("T traffic on/off  N M car speed down/up  H heads-up display\n");
    printf("[ ] light speed  - = exposure  E auto exposure  Q smooth edges  F5 reload shader  F12 screenshot  R reset  Esc release/quit\n");

    CreateDirectoryA((dir + "\\shots").c_str(), nullptr);
    LARGE_INTEGER freq, last, now;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&last);
    double titleTimer = 0;
    int frames = 0;
    int shotCount = 0;
    while (!gQuit) {
        MSG msg;
        while (PeekMessageA(&msg, nullptr, 0, 0, PM_REMOVE)) {
            TranslateMessage(&msg);
            DispatchMessageA(&msg);
        }
        QueryPerformanceCounter(&now);
        float dt = (float)((now.QuadPart - last.QuadPart) / (double)freq.QuadPart);
        last = now;
        dt = std::min(dt, 0.1f);
        step(s, hw, dt);
        if (s.autoExp) {
            float target = targetGain(prog, s);
            float k = 1.0f - expf(-dt / 0.35f);
            s.gain = expf(logf(s.gain) + (logf(target) - logf(s.gain)) * k);
        }
        if (gReload) {
            gReload = false;
            GLuint np = buildProgram(fragPath);
            if (np) {
                glDeleteProgram(prog);
                prog = np;
                printf("shader reloaded\n");
            }
        }
        if (gShot) {
            gShot = false;
            char name[64];
            snprintf(name, sizeof name, "\\shots\\shot-%03d.png", shotCount++);
            int keep = s.spp;
            s.spp = 16;
            shoot(prog, s, 1920, 1080, dir + name);
            s.spp = keep;
        }
        draw(prog, s, gW, gH);
        if (s.hud) hudDraw(s, gW, gH);
        SwapBuffers(dc);
        frames++;
        titleTimer += dt;
        if (titleTimer > 0.25) {
            V3 b = betaOf(s);
            float bl = len(b);
            char t[256];
            snprintf(t, sizeof t,
                     "lightspeed | v = %.3f c (%.1f m/s)  gamma %.2f  light %.2f m/s | cars %.2f c | your watch %.1f s  world %.1f s | %s%s%s%s%s | %.0f fps",
                     bl, bl * s.c, gammaOf(s), s.c, s.traffic ? s.carBeta : 0.0f, s.tau, s.world, (s.fx & 1) ? "ABR " : "",
                     (s.fx & 2) ? "DOP " : "", (s.fx & 4) ? "BRI " : "", (s.fx & 8) ? "DLY " : "", (s.fx & 16) ? "LEN" : "",
                     frames / titleTimer);
            SetWindowTextA(hw, t);
            titleTimer = 0;
            frames = 0;
        }
    }
    capture(hw, false);
    return 0;
}
