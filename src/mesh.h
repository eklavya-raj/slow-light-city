// triangle meshes for the test street: loads assets/street (made by assets/bake_street.py),
// builds a bvh per model (binned sah) and one over the placed copies, and hands it all to the
// shader as texture buffers. included from main.cpp after the gl function list.

struct MBox {
    float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f};
    void add(const float* p) {
        for (int k = 0; k < 3; k++) {
            lo[k] = std::min(lo[k], p[k]);
            hi[k] = std::max(hi[k], p[k]);
        }
    }
    void add(const MBox& b) {
        add(b.lo);
        add(b.hi);
    }
    float area() const {
        float d[3] = {hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]};
        if (d[0] < 0) return 0;
        return 2 * (d[0] * d[1] + d[1] * d[2] + d[2] * d[0]);
    }
};

struct MNode {
    MBox b;
    int first = 0, count = 0;  // count > 0: leaf of prims [first, first+count), else children first, first+1
};

// top-down binned sah over boxes; order gets the prim order the leaves point into
static void bvhBuild(const std::vector<MBox>& prim, std::vector<int>& order, std::vector<MNode>& nodes, int maxLeaf) {
    int n = (int)prim.size();
    order.resize(n);
    for (int i = 0; i < n; i++) order[i] = i;
    std::vector<float> cen(n * 3);
    for (int i = 0; i < n; i++)
        for (int k = 0; k < 3; k++) cen[i * 3 + k] = 0.5f * (prim[i].lo[k] + prim[i].hi[k]);
    nodes.clear();
    nodes.reserve(n * 2 / std::max(maxLeaf, 1) + 16);
    nodes.push_back({});
    struct Job {
        int node, a, b;
    };
    std::vector<Job> stack = {{0, 0, n}};
    const int NB = 16;
    while (!stack.empty()) {
        Job j = stack.back();
        stack.pop_back();
        MBox bb, cb;
        for (int i = j.a; i < j.b; i++) {
            bb.add(prim[order[i]]);
            cb.add(&cen[order[i] * 3]);
        }
        nodes[j.node].b = bb;
        int cnt = j.b - j.a;
        auto leaf = [&]() {
            nodes[j.node].first = j.a;
            nodes[j.node].count = cnt;
        };
        if (cnt <= maxLeaf) {
            leaf();
            continue;
        }
        float bestCost = 1e30f;
        int bestAxis = -1, bestSplit = 0;
        for (int ax = 0; ax < 3; ax++) {
            float lo = cb.lo[ax], ext = cb.hi[ax] - lo;
            if (ext < 1e-9f) continue;
            MBox bin[NB];
            int bc[NB] = {0};
            for (int i = j.a; i < j.b; i++) {
                int k = std::min(NB - 1, (int)((cen[order[i] * 3 + ax] - lo) / ext * NB));
                bin[k].add(prim[order[i]]);
                bc[k]++;
            }
            float la[NB], ra[NB];
            int lc[NB], rc[NB];
            MBox acc;
            int c = 0;
            for (int k = 0; k < NB - 1; k++) {
                if (bc[k]) acc.add(bin[k]);
                c += bc[k];
                la[k] = acc.area();
                lc[k] = c;
            }
            acc = MBox();
            c = 0;
            for (int k = NB - 1; k > 0; k--) {
                if (bc[k]) acc.add(bin[k]);
                c += bc[k];
                ra[k - 1] = acc.area();
                rc[k - 1] = c;
            }
            for (int k = 0; k < NB - 1; k++) {
                if (!lc[k] || !rc[k]) continue;
                float cost = la[k] * lc[k] + ra[k] * rc[k];
                if (cost < bestCost) {
                    bestCost = cost;
                    bestAxis = ax;
                    bestSplit = k;
                }
            }
        }
        int mid;
        bool good = bestAxis >= 0 && (bestCost < bb.area() * cnt || cnt > maxLeaf * 4);
        if (!good) {
            if (cnt <= 64) {
                leaf();
                continue;
            }
            // degenerate (all centroids equal): split in half anyway
            mid = j.a + cnt / 2;
        } else {
            float lo = cb.lo[bestAxis], ext = cb.hi[bestAxis] - lo;
            int* p = order.data();
            mid = (int)(std::partition(p + j.a, p + j.b, [&](int i) {
                       return std::min(NB - 1, (int)((cen[i * 3 + bestAxis] - lo) / ext * NB)) <= bestSplit;
                   }) - p);
            if (mid == j.a || mid == j.b) mid = j.a + cnt / 2;
        }
        int c0 = (int)nodes.size();
        nodes.push_back({});
        nodes.push_back({});
        nodes[j.node].first = c0;
        nodes[j.node].count = 0;
        stack.push_back({c0 + 1, mid, j.b});
        stack.push_back({c0, j.a, mid});
    }
}

static GLuint gMeshTex[8];  // blas, tlas, tripos, triatt, inst, mat (buffers), alb, nrm (arrays)
static GLuint gMeshBuf[6];
static bool gMeshOn = false;
static std::string gMeshDir;
static std::vector<float> gClk;  // wall clocks: x, height, z, facing
static std::vector<int> gMovModel, gMovRoot;  // moving traffic: model index (bus first), bvh root
// their wheels: model, centre + radius, half width; per mover the first wheel and how many
static std::vector<int> gWhModel, gWhRoot, gMovW0, gMovWn;
static std::vector<float> gWhC, gWhW;

static float asF(int i) {
    float f;
    memcpy(&f, &i, 4);
    return f;
}

static void meshUpload(int k, const std::vector<float>& v) {
    glGenBuffers(1, &gMeshBuf[k]);
    glBindBuffer(0x8C2A, gMeshBuf[k]);  // texture buffer
    glBufferData(0x8C2A, v.size() * 4, v.data(), 0x88E4);  // static draw
    glGenTextures(1, &gMeshTex[k]);
    glBindTexture(0x8C2A, gMeshTex[k]);
    glTexBuffer(0x8C2A, 0x8814, gMeshBuf[k]);  // RGBA32F
    glBindTexture(0x8C2A, 0);
    glBindBuffer(0x8C2A, 0);
}

static void loadMesh() {
    std::string f = readFile(gMeshDir + "scene.bin");
    if (f.size() < 40 || memcmp(f.data(), "LSMESH01", 8) != 0) {
        printf("mesh scene missing in %s (run assets/bake_street.py)\n", gMeshDir.c_str());
        exit(1);
    }
    const char* p = f.data() + 8;
    int hd[8];
    memcpy(hd, p, 32);
    p += 32;
    int nModels = hd[0], nInst = hd[1], nMat = hd[2], nTri = hd[3], nAlb = hd[4], albSz = hd[5], nNrm = hd[6], nrmSz = hd[7];
    std::vector<int> mfirst(nModels), mcount(nModels);
    for (int i = 0; i < nModels; i++) {
        memcpy(&mfirst[i], p, 4);
        memcpy(&mcount[i], p + 4, 4);
        p += 8;
    }
    const float* tri = (const float*)p;
    p += (size_t)nTri * 25 * 4;
    const float* mat = (const float*)p;
    p += (size_t)nMat * 12 * 4;
    const float* inst = (const float*)p;
    p += (size_t)nInst * 5 * 4;
    if (p + 4 <= f.data() + f.size()) {
        int nc = 0;
        memcpy(&nc, p, 4);
        p += 4;
        nc = std::min(nc, 16);
        gClk.assign((const float*)p, (const float*)p + nc * 4);
        printf("mesh: %d wall clocks\n", nc);
        p += nc * 4 * 4;
        if (p + 4 <= f.data() + f.size()) {
            int nm = 0;
            memcpy(&nm, p, 4);
            p += 4;
            gMovModel.assign((const int*)p, (const int*)p + std::min(nm, 8));
            p += nm * 4;
            for (int k = 0; k < nm && p + 4 <= f.data() + f.size(); k++) {
                int nw = 0;
                memcpy(&nw, p, 4);
                p += 4;
                gMovW0.push_back((int)gWhModel.size());
                gMovWn.push_back(nw);
                for (int w = 0; w < nw; w++) {
                    int wm = 0;
                    float c[5];
                    memcpy(&wm, p, 4);
                    memcpy(c, p + 4, 20);
                    p += 24;
                    gWhModel.push_back(wm);
                    gWhC.insert(gWhC.end(), {c[0], c[1], c[2], c[3]});
                    gWhW.push_back(c[4]);
                }
            }
            printf("mesh: %d moving models, %d wheels\n", (int)gMovModel.size(), (int)gWhModel.size());
        }
    }
    printf("mesh: %d models, %d placed, %d triangles, %d materials\n", nModels, nInst, nTri, nMat);
    double t0 = (double)GetTickCount64();

    // per-model bvh, all nodes in one list; triangles reordered to match the leaves
    std::vector<float> blas, tpos, tatt;
    tpos.reserve((size_t)nTri * 12);
    tatt.reserve((size_t)nTri * 16);
    std::vector<int> root(nModels);
    std::vector<MBox> rootBox(nModels);
    for (int m = 0; m < nModels; m++) {
        std::vector<MBox> pb(mcount[m]);
        for (int i = 0; i < mcount[m]; i++) {
            const float* t = tri + (size_t)(mfirst[m] + i) * 25;
            pb[i].add(t);
            pb[i].add(t + 3);
            pb[i].add(t + 6);
        }
        std::vector<int> order;
        std::vector<MNode> nodes;
        bvhBuild(pb, order, nodes, 4);
        // gpu layout: interior nodes only, each holding both children's boxes (4 texels), so one
        // visit is one read. child: count > 0 leaf (first triangle), 0 interior node, -1 empty
        int base = (int)blas.size() / 16, triBase = (int)tpos.size() / 12;
        rootBox[m] = nodes[0].b;
        auto child = [&](const MNode& c, int cid, std::vector<int>& nid) {
            if (c.count > 0) {
                blas.insert(blas.end(), {c.b.lo[0], c.b.lo[1], c.b.lo[2], asF(c.first + triBase), c.b.hi[0], c.b.hi[1], c.b.hi[2], asF(c.count)});
            } else {
                blas.insert(blas.end(), {c.b.lo[0], c.b.lo[1], c.b.lo[2], asF(nid[cid]), c.b.hi[0], c.b.hi[1], c.b.hi[2], asF(0)});
            }
        };
        std::vector<int> nid(nodes.size(), -1);
        if (nodes[0].count > 0) {
            // tiny model, the root is a leaf: wrap it
            root[m] = base;
            child(nodes[0], 0, nid);
            blas.insert(blas.end(), {1e30f, 1e30f, 1e30f, asF(0), -1e30f, -1e30f, -1e30f, asF(-1)});
        } else {
            int k = 0;
            for (size_t i = 0; i < nodes.size(); i++)
                if (nodes[i].count == 0) nid[i] = base + k++;
            root[m] = nid[0];
            for (size_t i = 0; i < nodes.size(); i++) {
                if (nodes[i].count != 0) continue;
                child(nodes[nodes[i].first], nodes[i].first, nid);
                child(nodes[nodes[i].first + 1], nodes[i].first + 1, nid);
            }
        }
        for (int i : order) {
            const float* t = tri + (size_t)(mfirst[m] + i) * 25;
            const float *a = t, *b = t + 3, *c = t + 6, *n = t + 9, *uv = t + 18;
            int mi = (int)t[24];
            float cut = mat[mi * 12 + 6] == 1.0f ? 1.0f : 0.0f;
            tpos.insert(tpos.end(), {a[0], a[1], a[2], asF(mi), b[0] - a[0], b[1] - a[1], b[2] - a[2], cut, c[0] - a[0], c[1] - a[1], c[2] - a[2], 0.0f});
            tatt.insert(tatt.end(), {n[0], n[1], n[2], uv[0], n[3], n[4], n[5], uv[1], n[6], n[7], n[8], uv[2], uv[3], uv[4], uv[5], 0.0f});
        }
    }
    for (int mm : gMovModel) gMovRoot.push_back(root[mm]);
    for (int wm : gWhModel) gWhRoot.push_back(root[wm]);
    // placed copies: world box from the model's root box, then a bvh over them
    std::vector<MBox> ib(nInst);
    std::vector<float> rows(nInst * 16);
    for (int i = 0; i < nInst; i++) {
        const float* q = inst + i * 5;
        int m = (int)q[0];
        float c = cosf(q[1]), s = sinf(q[1]);
        float T[3] = {q[2], q[3], q[4]};
        // world = R p + T with R = [[c,0,s],[0,1,0],[-s,0,c]]; inverse rows = R^T
        float Ri[3][3] = {{c, 0, -s}, {0, 1, 0}, {s, 0, c}};
        for (int r = 0; r < 3; r++) {
            float tw = -(Ri[r][0] * T[0] + Ri[r][1] * T[1] + Ri[r][2] * T[2]);
            rows[i * 16 + r * 4 + 0] = Ri[r][0];
            rows[i * 16 + r * 4 + 1] = Ri[r][1];
            rows[i * 16 + r * 4 + 2] = Ri[r][2];
            rows[i * 16 + r * 4 + 3] = tw;
        }
        rows[i * 16 + 12] = asF(root[m]);
        rows[i * 16 + 13] = rows[i * 16 + 14] = rows[i * 16 + 15] = 0.0f;
        const MBox& b = rootBox[m];
        for (int k = 0; k < 8; k++) {
            float lp[3] = {(k & 1) ? b.hi[0] : b.lo[0], (k & 2) ? b.hi[1] : b.lo[1], (k & 4) ? b.hi[2] : b.lo[2]};
            float w[3] = {c * lp[0] + s * lp[2] + T[0], lp[1] + T[1], -s * lp[0] + c * lp[2] + T[2]};
            ib[i].add(w);
        }
    }
    std::vector<int> iorder;
    std::vector<MNode> tn;
    bvhBuild(ib, iorder, tn, 1);
    std::vector<float> tlas, instv;
    for (auto& nd : tn) tlas.insert(tlas.end(), {nd.b.lo[0], nd.b.lo[1], nd.b.lo[2], asF(nd.first), nd.b.hi[0], nd.b.hi[1], nd.b.hi[2], asF(nd.count)});
    for (int i : iorder) instv.insert(instv.end(), rows.begin() + i * 16, rows.begin() + i * 16 + 16);
    std::vector<float> matv(mat, mat + (size_t)nMat * 12);
    printf("mesh: bvh %zu + %zu nodes in %.1f s\n", blas.size() / 16, tn.size(), ((double)GetTickCount64() - t0) / 1000.0);

    meshUpload(0, blas);
    meshUpload(1, tlas);
    meshUpload(2, tpos);
    meshUpload(3, tatt);
    meshUpload(4, instv);
    meshUpload(5, matv);

    // textures: colour (srgb + alpha for cut-outs) and normal maps, mipmapped
    std::string ta = readFile(gMeshDir + "alb.raw");
    std::string tnr = readFile(gMeshDir + "nrm.raw");
    if (ta.size() != (size_t)nAlb * albSz * albSz * 4 || tnr.size() != (size_t)nNrm * nrmSz * nrmSz * 3) {
        printf("mesh textures wrong size\n");
        exit(1);
    }
    for (int k = 0; k < 2; k++) {
        glGenTextures(1, &gMeshTex[6 + k]);
        glBindTexture(0x8C1A, gMeshTex[6 + k]);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        int sz = k == 0 ? albSz : nrmSz, layers = std::max(k == 0 ? nAlb : nNrm, 1);
        const void* data = (k == 0 ? ta : tnr).empty() ? nullptr : (k == 0 ? ta : tnr).data();
        glTexImage3D(0x8C1A, 0, k == 0 ? 0x8C43 : 0x8051, sz, sz, layers, 0, k == 0 ? GL_RGBA : GL_RGB, GL_UNSIGNED_BYTE, data);  // SRGB8_ALPHA8 / RGB8
        glGenerateMipmap(0x8C1A);
        glTexParameteri(0x8C1A, GL_TEXTURE_MIN_FILTER, 0x2703);
        glTexParameteri(0x8C1A, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(0x8C1A, GL_TEXTURE_WRAP_S, GL_REPEAT);
        glTexParameteri(0x8C1A, GL_TEXTURE_WRAP_T, GL_REPEAT);
        glTexParameterf(0x8C1A, 0x84FE, 8.0f);
    }
    glBindTexture(0x8C1A, 0);
    printf("mesh: loaded in %.1f s\n", ((double)GetTickCount64() - t0) / 1000.0);
}

static void bindMesh(GLuint prog) {
    glUniform1i(glGetUniformLocation(prog, "uMesh"), gMeshOn ? 1 : 0);
    if (!gMeshOn) return;
    if (!gMeshTex[0]) loadMesh();
    glUniform1i(glGetUniformLocation(prog, "uNClk"), (int)gClk.size() / 4);
    glUniform1i(glGetUniformLocation(prog, "uNMov"), (int)gMovRoot.size());
    for (size_t k = 0; k < gMovRoot.size(); k++) {
        char nm[32];
        sprintf(nm, "uMovRoot[%d]", (int)k);
        glUniform1i(glGetUniformLocation(prog, nm), gMovRoot[k]);
    }
    if (!gClk.empty()) glUniform4fv(glGetUniformLocation(prog, "uClk"), (int)gClk.size() / 4, gClk.data());
    for (size_t k = 0; k < gMovW0.size() && k < 8; k++) {
        char nm[32];
        sprintf(nm, "uMovW[%d]", (int)k);
        glUniform2i(glGetUniformLocation(prog, nm), gMovW0[k], gMovWn[k]);
    }
    int nw = std::min((int)gWhRoot.size(), 32);
    if (nw > 0) {
        glUniform1iv(glGetUniformLocation(prog, "uWhRoot"), nw, gWhRoot.data());
        glUniform4fv(glGetUniformLocation(prog, "uWhC"), nw, gWhC.data());
        glUniform1fv(glGetUniformLocation(prog, "uWhW"), nw, gWhW.data());
    }
    const char* names[8] = {"uBlas", "uTlas", "uTriPos", "uTriAtt", "uInst", "uMat", "uMeshAlb", "uMeshNrm"};
    for (int k = 0; k < 8; k++) {
        glActiveTexture(0x84C0 + 9 + k);
        glBindTexture(k < 6 ? 0x8C2A : 0x8C1A, gMeshTex[k]);
        glUniform1i(glGetUniformLocation(prog, names[k]), 9 + k);
    }
    glActiveTexture(0x84C0);
}
