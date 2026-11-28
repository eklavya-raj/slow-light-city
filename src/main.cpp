#define _CRT_SECURE_NO_WARNINGS
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <GL/gl.h>
#include <algorithm>
#include <cmath>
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
    X(void, glGenVertexArrays, GLsizei, GLuint*) \
    X(void, glBindVertexArray, GLuint) \
    X(void, glGenFramebuffers, GLsizei, GLuint*) \
    X(void, glDeleteFramebuffers, GLsizei, const GLuint*) \
    X(void, glBindFramebuffer, GLenum, GLuint) \
    X(void, glFramebufferTexture2D, GLenum, GLenum, GLenum, GLuint, GLint) \
    X(GLenum, glCheckFramebufferStatus, GLenum)

#define X(ret, name, ...) typedef ret(APIENTRY* name##_t)(__VA_ARGS__); static name##_t name;
GL_LIST(X)
#undef X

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
    V3 pos = {0.0f, 1.7f, -2.0f};
    float yaw = 0.0f;
    float pitch = 0.0f;
    V3 cel;
    float c = 6.0f;
    double tau = 0.0;
    double world = 0.0;
    int fx = 15;
    float exposure = 1.0f;
    float split = 0.0f;
    float fov = 70.0f;
    bool autoExp = true;
    float gain = 1.0f;
    int spp = 4;
    V3 shotBeta;
    bool useShotBeta = false;
};

static void basis(const Sim& s, V3& f, V3& r, V3& u) {
    f = v3(sinf(s.yaw) * cosf(s.pitch), sinf(s.pitch), cosf(s.yaw) * cosf(s.pitch));
    r = norm(cross(f, v3(0, 1, 0)));
    u = cross(r, f);
}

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

static GLuint buildProgram(const std::string& fragPath) {
    std::string src = readFile(fragPath);
    if (src.empty()) {
        printf("cannot read %s\n", fragPath.c_str());
        return 0;
    }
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

static void draw(GLuint prog, const Sim& s, int w, int h, bool raw = false) {
    V3 f, r, u;
    basis(s, f, r, u);
    V3 b = betaOf(s);
    V3 sun = norm(v3(-0.5f, 0.78f, -0.42f));
    glViewport(0, 0, w, h);
    glUseProgram(prog);
    glUniform2f(glGetUniformLocation(prog, "uRes"), (float)w, (float)h);
    glUniform3f(glGetUniformLocation(prog, "uCamPos"), s.pos.x, s.pos.y, s.pos.z);
    glUniform3f(glGetUniformLocation(prog, "uCamF"), f.x, f.y, f.z);
    glUniform3f(glGetUniformLocation(prog, "uCamR"), r.x, r.y, r.z);
    glUniform3f(glGetUniformLocation(prog, "uCamU"), u.x, u.y, u.z);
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
    glDrawArrays(GL_TRIANGLES, 0, 3);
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

static const float kMeterKey = 0.111f;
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
    case '0': s.fx = s.fx ? 0 : 15; break;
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
        s.yaw -= gMdx * 0.0022f;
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
    float maxCel = s.c * 40.0f;
    if (len(s.cel) > maxCel) s.cel = norm(s.cel) * maxCel;
    float g = gammaOf(s);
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

    std::string shotPath;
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
        else if (a == "--bench") { bench = (int)num(1); i++; }
        else if (a == "--spp") { shotSpp = (int)num(1); i++; }
        else if (a == "--beta") {
            V3 f, r, u;
            basis(s, f, r, u);
            s.shotBeta = f * num(1);
            s.useShotBeta = true;
            i++;
        }
    }
    bool shotMode = !shotPath.empty();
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
    printf("%s\n", (const char*)glGetString(GL_RENDERER));

    GLuint vao = 0;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    GLuint prog = buildProgram(fragPath);
    if (!prog) return 1;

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
    printf("1 aberration  2 colour shift  3 brightness  4 light delay  0 all  V split view\n");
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
        SwapBuffers(dc);
        frames++;
        titleTimer += dt;
        if (titleTimer > 0.25) {
            V3 b = betaOf(s);
            float bl = len(b);
            char t[256];
            snprintf(t, sizeof t,
                     "lightspeed | v = %.3f c (%.1f m/s)  gamma %.2f  light %.2f m/s | your watch %.1f s  world %.1f s | %s%s%s%s | %.0f fps",
                     bl, bl * s.c, gammaOf(s), s.c, s.tau, s.world, (s.fx & 1) ? "ABR " : "", (s.fx & 2) ? "DOP " : "",
                     (s.fx & 4) ? "BRI " : "", (s.fx & 8) ? "DLY" : "", frames / titleTimer);
            SetWindowTextA(hw, t);
            titleTimer = 0;
            frames = 0;
        }
    }
    capture(hw, false);
    return 0;
}
