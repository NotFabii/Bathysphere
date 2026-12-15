// Bathysphere sim – arena setup (original code, written by Claude). See arena_host.h.
#include "arena_host.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <tuple>

namespace bsim {
namespace {

struct D3 { double x, y, z; };
D3 sub(D3 a, D3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
double ddot(D3 a, D3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
D3 dcross(D3 a, D3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
D3 dadd(D3 a, D3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
D3 dmul(D3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
double dlen(D3 a) { return std::sqrt(ddot(a, a)); }

D3 closestD(D3 p, D3 a, D3 b, D3 c)
{
    const D3 ab = sub(b, a), ac = sub(c, a), ap = sub(p, a);
    const double d1 = ddot(ab, ap), d2 = ddot(ac, ap);
    if (d1 <= 0 && d2 <= 0) return a;
    const D3 bp = sub(p, b);
    const double d3 = ddot(ab, bp), d4 = ddot(ac, bp);
    if (d3 >= 0 && d4 <= d3) return b;
    const D3 cp = sub(p, c);
    const double d5 = ddot(ab, cp), d6 = ddot(ac, cp);
    if (d6 >= 0 && d5 <= d6) return c;
    const double vc = d1 * d4 - d3 * d2;
    if (vc <= 0 && d1 >= 0 && d3 <= 0) return dadd(a, dmul(ab, d1 / (d1 - d3)));
    const double vb = d5 * d2 - d1 * d6;
    if (vb <= 0 && d2 >= 0 && d6 <= 0) return dadd(a, dmul(ac, d2 / (d2 - d6)));
    const double va = d3 * d6 - d5 * d4;
    if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) return dadd(b, dmul(sub(c, b), (d4 - d3) / ((d4 - d3) + (d5 - d6))));
    const double den = 1.0 / (va + vb + vc);
    return dadd(a, dadd(dmul(ab, vb * den), dmul(ac, vc * den)));
}

struct RawMesh { std::vector<std::array<float, 3>> v; std::vector<std::array<int, 3>> t; };

bool readCmf(const std::filesystem::path& p, RawMesh& m)
{
    std::ifstream f(p, std::ios::binary);
    if (!f) return false;
    int32_t nt = 0, nv = 0;
    f.read((char*)&nt, 4); f.read((char*)&nv, 4);
    if (nt <= 0 || nv <= 0 || nt > 1000000 || nv > 1000000) return false;
    m.t.resize(nt); m.v.resize(nv);
    f.read((char*)m.t.data(), (std::streamsize)nt * 12);
    f.read((char*)m.v.data(), (std::streamsize)nv * 12);
    return (bool)f;
}

void buildGrid(GridHost& g, const std::vector<TriData>& tris, float cellUU, float radiusUU)
{
    const double cell = cellUU * UU_TO_BT, R = radiusUU * UU_TO_BT;
    // whole arena (uu): x [-4224, 4224], y [-6080, 6080], z [-64, 2112]
    g.cell = (float)cell;
    g.origin = {(float)(-4224.0 * UU_TO_BT), (float)(-6080.0 * UU_TO_BT), (float)(-64.0 * UU_TO_BT)};
    g.nx = (int)std::ceil(2 * 4224.0 * UU_TO_BT / cell);
    g.ny = (int)std::ceil(2 * 6080.0 * UU_TO_BT / cell);
    g.nz = (int)std::ceil((2112.0 + 64.0) * UU_TO_BT / cell);
    const size_t nCells = (size_t)g.nx * g.ny * g.nz;
    std::vector<std::vector<uint16_t>> lists(nCells);
    const double halfDiag = cell * std::sqrt(3.0) * 0.5;
    for (size_t ti = 0; ti < tris.size(); ti++) {
        const TriData& t = tris[ti];
        const D3 a{t.a.x, t.a.y, t.a.z}, b{t.b.x, t.b.y, t.b.z}, c{t.c.x, t.c.y, t.c.z};
        const double inf = R + halfDiag;
        auto lo = [&](double v0, double v1, double v2) { return std::min({v0, v1, v2}) - inf; };
        auto hi = [&](double v0, double v1, double v2) { return std::max({v0, v1, v2}) + inf; };
        int x0 = std::max(0, (int)std::floor((lo(a.x, b.x, c.x) - g.origin.x) / cell));
        int x1 = std::min(g.nx - 1, (int)std::floor((hi(a.x, b.x, c.x) - g.origin.x) / cell));
        int y0 = std::max(0, (int)std::floor((lo(a.y, b.y, c.y) - g.origin.y) / cell));
        int y1 = std::min(g.ny - 1, (int)std::floor((hi(a.y, b.y, c.y) - g.origin.y) / cell));
        int z0 = std::max(0, (int)std::floor((lo(a.z, b.z, c.z) - g.origin.z) / cell));
        int z1 = std::min(g.nz - 1, (int)std::floor((hi(a.z, b.z, c.z) - g.origin.z) / cell));
        for (int iz = z0; iz <= z1; iz++)
            for (int iy = y0; iy <= y1; iy++)
                for (int ix = x0; ix <= x1; ix++) {
                    const D3 ctr{g.origin.x + (ix + 0.5) * cell, g.origin.y + (iy + 0.5) * cell, g.origin.z + (iz + 0.5) * cell};
                    if (dlen(sub(ctr, closestD(ctr, a, b, c))) <= inf)
                        lists[((size_t)iz * g.ny + iy) * g.nx + ix].push_back((uint16_t)ti);
                }
    }
    g.cellStart.assign(nCells + 1, 0);
    g.cellTris.clear();
    for (size_t i = 0; i < nCells; i++) {
        g.cellStart[i] = (uint32_t)g.cellTris.size();
        g.cellTris.insert(g.cellTris.end(), lists[i].begin(), lists[i].end());
    }
    g.cellStart[nCells] = (uint32_t)g.cellTris.size();
}

// ---- Bullet BVH traversal order ----
// Replica of btOptimizedBvh::build / btQuantizedBvh::buildTree (Bullet 3.24, zlib license, (c) Erwin Coumans),
// followed closely (same float arithmetic), because the order in which Bullet reports the triangles of a mesh
// determines which points stay in the 4-point manifold. Returns the triangle indices in traversal order
// (subtree headers in creation order, node order within a subtree).
struct QBvh {
    float mn[3], mx[3], q[3];
    struct Leaf { uint16_t qmin[3], qmax[3]; int tri; };
    std::vector<Leaf> leaves;
    struct Node { bool leaf; int tri; int size; };
    std::vector<Node> nodes;
    std::vector<std::pair<int, int>> headers;   // (root node, size)

    void quantize(uint16_t* out, const float* p, bool isMax) const
    {
        for (int i = 0; i < 3; i++) {
            const float v = (p[i] - mn[i]) * q[i];
            out[i] = isMax ? (uint16_t)(((uint16_t)(v + 1.f)) | 1) : (uint16_t)(((uint16_t)v) & 0xfffe);
        }
    }
    void unq(const uint16_t* in, float* out) const
    {
        for (int i = 0; i < 3; i++) out[i] = (float)in[i] / q[i] + mn[i];
    }
    void setQuant(const float* bmin, const float* bmax)
    {
        const float m = 1.f;
        float sz[3];
        for (int i = 0; i < 3; i++) { mn[i] = bmin[i] - m; mx[i] = bmax[i] + m; sz[i] = mx[i] - mn[i]; q[i] = 65533.f / sz[i]; }
        uint16_t v[3]; float u[3];
        quantize(v, mn, false); unq(v, u);
        for (int i = 0; i < 3; i++) mn[i] = std::min(mn[i], u[i] - m);
        for (int i = 0; i < 3; i++) { sz[i] = mx[i] - mn[i]; q[i] = 65533.f / sz[i]; }
        quantize(v, mx, true); unq(v, u);
        for (int i = 0; i < 3; i++) mx[i] = std::max(mx[i], u[i] + m);
        for (int i = 0; i < 3; i++) { sz[i] = mx[i] - mn[i]; q[i] = 65533.f / sz[i]; }
    }
    void center(int i, float* c) const
    {
        float a[3], b[3];
        unq(leaves[i].qmin, a); unq(leaves[i].qmax, b);
        for (int k = 0; k < 3; k++) c[k] = 0.5f * (b[k] + a[k]);
    }
    int splitAxis(int s, int e) const
    {
        float means[3] = {0, 0, 0}, var[3] = {0, 0, 0}, c[3];
        const int n = e - s;
        for (int i = s; i < e; i++) { center(i, c); for (int k = 0; k < 3; k++) means[k] += c[k]; }
        const float inv = 1.f / (float)n;
        for (int k = 0; k < 3; k++) means[k] *= inv;
        for (int i = s; i < e; i++) {
            center(i, c);
            for (int k = 0; k < 3; k++) { const float d = c[k] - means[k]; var[k] += d * d; }
        }
        const float inv2 = 1.f / ((float)n - 1.f);
        for (int k = 0; k < 3; k++) var[k] *= inv2;
        return var[0] < var[1] ? (var[1] < var[2] ? 2 : 1) : (var[0] < var[2] ? 2 : 0);
    }
    int splitIndex(int s, int e, int axis)
    {
        float means[3] = {0, 0, 0}, c[3];
        const int n = e - s;
        for (int i = s; i < e; i++) { center(i, c); for (int k = 0; k < 3; k++) means[k] += c[k]; }
        const float inv = 1.f / (float)n;
        for (int k = 0; k < 3; k++) means[k] *= inv;
        const float sv = means[axis];
        int si = s;
        for (int i = s; i < e; i++) {
            center(i, c);
            if (c[axis] > sv) { std::swap(leaves[i], leaves[si]); si++; }
        }
        const int rb = n / 3;
        if (si <= s + rb || si >= e - 1 - rb) si = s + (n >> 1);
        return si;
    }
    void build(int s, int e)
    {
        const int n = e - s;
        const int cur = (int)nodes.size();
        if (n == 1) { nodes.push_back({true, leaves[s].tri, 1}); return; }
        const int ax = splitAxis(s, e);
        const int si = splitIndex(s, e, ax);
        nodes.push_back({false, -1, 0});
        const int left = (int)nodes.size();
        build(s, si);
        const int right = (int)nodes.size();
        build(si, e);
        const int esc = (int)nodes.size() - cur;
        if (esc * 16 > 2048) {   // MAX_SUBTREE_SIZE_IN_BYTES, sizeof(btQuantizedBvhNode) = 16
            const int ls = nodes[left].leaf ? 1 : nodes[left].size;
            const int rs = nodes[right].leaf ? 1 : nodes[right].size;
            if (ls * 16 <= 2048) headers.push_back({left, ls});
            if (rs * 16 <= 2048) headers.push_back({right, rs});
        }
        nodes[cur].size = esc;
    }
};

QBvh buildQBvh(const std::vector<std::array<float, 3>>& V, const std::vector<std::array<int, 3>>& T)
{
    QBvh b;
    float bmin[3], bmax[3];
    for (int k = 0; k < 3; k++) { bmin[k] = 3.4e38f; bmax[k] = -3.4e38f; }
    for (auto& t : T)   // bounds over the used vertices (btTriangleMeshShape::recalcLocalAabb, margin 0)
        for (int j = 0; j < 3; j++)
            for (int k = 0; k < 3; k++) { bmin[k] = std::min(bmin[k], V[t[j]][k]); bmax[k] = std::max(bmax[k], V[t[j]][k]); }
    b.setQuant(bmin, bmax);
    for (size_t i = 0; i < T.size(); i++) {
        float lo[3], hi[3];
        for (int k = 0; k < 3; k++) {
            lo[k] = std::min({V[T[i][0]][k], V[T[i][1]][k], V[T[i][2]][k]});
            hi[k] = std::max({V[T[i][0]][k], V[T[i][1]][k], V[T[i][2]][k]});
            if (hi[k] - lo[k] < 0.002f) { hi[k] += 0.001f; lo[k] -= 0.001f; }
        }
        QBvh::Leaf L;
        b.quantize(L.qmin, lo, false);
        b.quantize(L.qmax, hi, true);
        L.tri = (int)i;
        b.leaves.push_back(L);
    }
    b.build(0, (int)b.leaves.size());
    if (b.headers.empty()) b.headers.push_back({0, (int)b.nodes.size()});
    return b;
}

std::vector<int> bvhOrder(const QBvh& b)
{
    std::vector<int> order;
    for (auto& h : b.headers)
        for (int n = h.first; n < h.first + h.second; n++)
            if (b.nodes[n].leaf) order.push_back(b.nodes[n].tri);
    return order;
}

// ---- Replica of btRSBroadphase cells (RocketSim, MIT, (c) Zealan; Bullet zlib) ----
// Static AABB after the first btCollisionWorld::updateAabbs (+ gContactBreakingThreshold). Cell occupancy as in
// _UpdateCellsStatic<true>: for each cell in the AABB range (max clamped to maxPos), for meshes only if
// processAllTriangles(cell) reports a triangle (quantized BVH test), then into all 27 neighbour cells,
// in object order (meshes in file order, then floor, ceiling, wall -X, wall +X).
void buildBroadphase(ArenaHost& ah, const std::vector<QBvh>& bvh, const std::vector<V3>& lo, const std::vector<V3>& hi)
{
    const float BIG = 1e18f, thr = 0.02f, off = 0.2f;
    std::vector<V3> mn(N_STATICS), mx(N_STATICS);
    for (int m = 0; m < 16; m++) {   // btTriangleMeshShape::getAabb with identity basis
        const V3 half = (hi[m] - lo[m]) * 0.5f, c = (hi[m] + lo[m]) * 0.5f;
        const V3 e = v3(((half.x * 1.f + half.y * 0.f) + half.z * 0.f), ((half.x * 0.f + half.y * 1.f) + half.z * 0.f),
                        ((half.x * 0.f + half.y * 0.f) + half.z * 1.f));
        mn[m] = c - e; mx[m] = c + e;
    }
    const float H = ARENA_HEIGHT * UU_TO_BT, X = ARENA_EXTENT_X * UU_TO_BT;
    mn[16] = v3(-BIG, -BIG, -BIG); mx[16] = v3(BIG, BIG, 0.f + (0.f + off));       // floor, normal +Z
    mn[17] = v3(-BIG, -BIG, H + (0.f - off)); mx[17] = v3(BIG, BIG, BIG);          // ceiling, normal -Z
    mn[18] = v3(-BIG, -BIG, -BIG); mx[18] = v3(-X + (0.f + off), BIG, BIG);        // wall -X, normal +X
    mn[19] = v3(X + (0.f - off), -BIG, -BIG); mx[19] = v3(BIG, BIG, BIG);          // wall +X, normal -X
    ah.staticAabb.resize(2 * N_STATICS);
    for (int s = 0; s < N_STATICS; s++) {
        ah.staticAabb[2 * s] = mn[s] - v3(thr, thr, thr);
        ah.staticAabb[2 * s + 1] = mx[s] + v3(thr, thr, thr);
    }
    std::vector<std::vector<uint8_t>> cells(BP_CELLS);
    const V3 maxPos = bpMaxPos();
    for (int s = 0; s < N_STATICS; s++) {
        const V3 a0 = ah.staticAabb[2 * s];
        V3 a1 = ah.staticAabb[2 * s + 1];
        a1 = v3(std::min(a1.x, maxPos.x), std::min(a1.y, maxPos.y), std::min(a1.z, maxPos.z));
        int i0, j0, k0, i1, j1, k1;
        bpCellIndices(a0, i0, j0, k0);
        bpCellIndices(a1, i1, j1, k1);
        for (int i = i0; i <= i1; i++)
            for (int j = j0; j <= j1; j++)
                for (int k = k0; k <= k1; k++) {
                    if (s < 16) {
                        // RocketSim calls (btTriangleMeshShape*)->processAllTriangles; the method is not virtual there,
                        // so the brute-force path with TestTriangleAgainstAabb2 runs (exact, without BVH quantization).
                        const V3 cmin = bpMinPos() + v3((float)i, (float)j, (float)k) * BP_CELL;
                        const V3 cmax = cmin + v3(BP_CELL, BP_CELL, BP_CELL);
                        bool hit = false;
                        for (size_t t = 0; t < ah.tris.size() && !hit; t++) {
                            if (ah.meshOf[t] != s) continue;
                            const TriData& d = ah.tris[t];
                            if (std::min(std::min(d.a.x, d.b.x), d.c.x) > cmax.x) continue;
                            if (std::max(std::max(d.a.x, d.b.x), d.c.x) < cmin.x) continue;
                            if (std::min(std::min(d.a.z, d.b.z), d.c.z) > cmax.z) continue;
                            if (std::max(std::max(d.a.z, d.b.z), d.c.z) < cmin.z) continue;
                            if (std::min(std::min(d.a.y, d.b.y), d.c.y) > cmax.y) continue;
                            if (std::max(std::max(d.a.y, d.b.y), d.c.y) < cmin.y) continue;
                            hit = true;
                        }
                        if (!hit) continue;
                    }
                    for (int di = -1; di <= 1; di++)
                        for (int dj = -1; dj <= 1; dj++)
                            for (int dk = -1; dk <= 1; dk++) {
                                const int ci = i + di, cj = j + dj, ck = k + dk;
                                if (ci < 0 || cj < 0 || ck < 0 || ci >= BP_NX || cj >= BP_NY || ck >= BP_NZ) continue;
                                auto& L = cells[ci * BP_NY * BP_NZ + cj * BP_NZ + ck];
                                if (std::find(L.begin(), L.end(), (uint8_t)s) == L.end()) L.push_back((uint8_t)s);
                            }
                }
    }
    ah.bpCellStart.assign(BP_CELLS + 1, 0);
    ah.bpCellStatics.clear();
    for (int c = 0; c < BP_CELLS; c++) {
        ah.bpCellStart[c] = (uint32_t)ah.bpCellStatics.size();
        for (uint8_t s : cells[c]) ah.bpCellStatics.push_back(s);
    }
    ah.bpCellStart[BP_CELLS] = (uint32_t)ah.bpCellStatics.size();
}

} // namespace

bool ArenaHost::load(const std::string& meshDir, float cellUU, float ballRadiusUU, float carRadiusUU)
{
    namespace fs = std::filesystem;
    fs::path dir(meshDir);
    if (fs::exists(dir / "soccar")) dir /= "soccar";
    std::vector<fs::path> files;
    for (auto& e : fs::directory_iterator(dir))
        if (e.path().extension() == ".cmf") files.push_back(e.path());
    std::sort(files.begin(), files.end());
    if (files.empty()) { std::fprintf(stderr, "[arena] no .cmf in %s\n", dir.string().c_str()); return false; }

    tris.clear(); edgeInfo.clear(); meshOf.clear(); bvhOrderOf.clear();
    std::vector<QBvh> meshBvh;
    std::vector<V3> meshLo, meshHi;
    for (size_t mi = 0; mi < files.size(); mi++) {
        RawMesh m;
        if (!readCmf(files[mi], m)) { std::fprintf(stderr, "[arena] read error %s\n", files[mi].string().c_str()); return false; }
        const size_t base = tris.size();
        const QBvh qb = buildQBvh(m.v, m.t);
        const std::vector<int> order = bvhOrder(qb);
        meshBvh.push_back(qb);
        {   // btTriangleMeshShape::recalcLocalAabb (margin 0): extreme values of the used vertices
            float lo[3] = {3.4e38f, 3.4e38f, 3.4e38f}, hi[3] = {-3.4e38f, -3.4e38f, -3.4e38f};
            for (auto& t : m.t)
                for (int j = 0; j < 3; j++)
                    for (int k = 0; k < 3; k++) { lo[k] = std::min(lo[k], m.v[t[j]][k]); hi[k] = std::max(hi[k], m.v[t[j]][k]); }
            meshLo.push_back({lo[0], lo[1], lo[2]}); meshHi.push_back({hi[0], hi[1], hi[2]});
        }
        if (order.size() != m.t.size()) { std::fprintf(stderr, "[arena] BVH order incomplete\n"); return false; }
        { std::vector<std::array<int, 3>> t2; for (int i : order) t2.push_back(m.t[i]); m.t.swap(t2); }
        bvhOrderOf.push_back(order);
        // triangles (mesh data is already in BT), in Bullet's traversal order
        for (auto& t : m.t) {
            TriData d;
            auto V = [&](int i) { return V3{m.v[i][0], m.v[i][1], m.v[i][2]}; };
            d.a = V(t[0]); d.b = V(t[1]); d.c = V(t[2]);
            const V3 n = cross(d.b - d.a, d.c - d.a);
            d.n = n * (1.f / len(n));
            tris.push_back(d);
            meshOf.push_back((uint8_t)mi);
        }
        // Edge info as in btGenerateInternalEdgeInfo (Bullet 3.24, zlib, (c) Erwin Coumans; followed closely):
        // for each triangle A, all triangles B with exactly two shared vertices (distance^2 < 1e-8), in Bullet's
        // traversal order (= storage order); a later neighbour overwrites the angle, flags are OR-ed together.
        for (size_t ia = base; ia < tris.size(); ia++) {
            TriEdgeInfo info;
            info.ang[0] = info.ang[1] = info.ang[2] = 6.283185307179586f;   // SIMD_2_PI = "no edge"
            info.flags = 0;
            const V3 A[3] = {tris[ia].a, tris[ia].b, tris[ia].c};
            const float eqv = 0.0001f * 0.0001f;
            for (size_t ib = base; ib < tris.size(); ib++) {
                if (ib == ia) continue;
                const V3 B[3] = {tris[ib].a, tris[ib].b, tris[ib].c};
                if (len2(cross(B[1] - B[0], B[2] - B[0])) < eqv) continue;
                if (len2(cross(A[1] - A[0], A[2] - A[0])) < eqv) continue;
                int ns = 0, sa[3] = {-1, -1, -1}, sb[3] = {-1, -1, -1};
                bool three = false;
                for (int i = 0; i < 3 && !three; i++)
                    for (int j = 0; j < 3; j++)
                        if (len2(A[i] - B[j]) < eqv) {
                            sa[ns] = i; sb[ns] = j; ns++;
                            if (ns >= 3) { three = true; break; }
                        }
                if (three || ns != 2) continue;
                if (sa[0] == 0 && sa[1] == 2) { sa[0] = 2; sa[1] = 0; std::swap(sb[0], sb[1]); }
                info.flags |= TRI_HAS_INFO;
                const int sumA = sa[0] + sa[1];
                const int otherA = 3 - sumA;
                V3 edge = A[sa[1]] - A[sa[0]];
                const int otherB = 3 - (sb[0] + sb[1]);
                const V3 tb0 = B[sb[1]], tb1 = B[sb[0]], tb2 = B[otherB];
                V3 nA = cross(A[1] - A[0], A[2] - A[0]); nA = nA * (1.f / len(nA));
                V3 nB = cross(tb1 - tb0, tb2 - tb0); nB = nB * (1.f / len(nB));
                edge = edge * (1.f / len(edge));
                V3 eca = cross(edge, nA); eca = eca * (1.f / len(eca));
                if (dot(eca, A[otherA] - A[sa[0]]) < 0.f) eca = eca * -1.f;
                V3 ecb = cross(edge, nB); ecb = ecb * (1.f / len(ecb));
                if (dot(ecb, B[otherB] - B[sb[0]]) < 0.f) ecb = ecb * -1.f;
                V3 calc = cross(eca, ecb);
                const float l2 = len2(calc);
                float corrected = 0.f;
                bool convex = false;
                if (!(l2 < 0.0001f)) {
                    calc = calc * (1.f / sqrtf(l2));
                    V3 cnA = cross(calc, eca); cnA = cnA * (1.f / len(cnA));
                    const float angle2 = atan2f(dot(ecb, cnA), dot(ecb, eca));
                    const float ang4 = 3.1415926535897932f - angle2;
                    convex = dot(nA, ecb) < 0.f;
                    corrected = convex ? ang4 : -ang4;
                }
                int e;            // Bullet edge: 0 = V0V1, 1 = V1V2, 2 = V2V0
                V3 ed;
                if (sumA == 1) { e = 0; ed = A[0] - A[1]; }
                else if (sumA == 2) { e = 2; ed = A[2] - A[0]; }
                else { e = 1; ed = A[1] - A[2]; }
                const V3 cnb = quatRotate(quatAxisAngle(ed, -corrected), nA);
                if (dot(cnb, nB) < 0.f) info.flags |= (uint32_t)(TRI_SWAP0 << e);
                info.ang[e] = -corrected;
                if (convex) info.flags |= (uint32_t)(TRI_CONVEX0 << e);
            }
            edgeInfo.push_back(info);
        }
    }
    if (tris.size() > 65535) { std::fprintf(stderr, "[arena] too many triangles\n"); return false; }
    buildGrid(ballGrid, tris, cellUU, ballRadiusUU);
    if (files.size() != 16) { std::fprintf(stderr, "[arena] expected 16 meshes\n"); return false; }
    buildBroadphase(*this, meshBvh, meshLo, meshHi);
    (void)carRadiusUU;
    carGrid = ballGrid;   // shared grid (same radius)
    // Wheel rays: length = rest length + suspension travel + wheel radius - 0.05 BT: front 48.8 uu, rear 49.6 uu (Octane).
    // Separate finer grid (cell 32 uu, radius 54 uu): a triangle hit by a ray starting in the cell lies at most
    // ray length from the start point, i.e. at most half the cell diagonal + 49.6 uu from the cell centre -> in the
    // list. Lists sorted ascending by triangle index like the car grid -> same hits in the same order.
    buildGrid(wheelGrid, tris, 32.f, 56.f);
    // Compute exact mesh-free octagonal interior (BT) for zero-lookup fast path covering open field + goal boxes!
    auto computeSafeOctagon = [](const GridHost& g, float& safeX, float& safeY, float& safeDiag, float& safeZMax) {
        float sx = 3900.f * UU_TO_BT, sy = 4900.f * UU_TO_BT, sd = 7800.f * UU_TO_BT, sz = 1800.f * UU_TO_BT;
        for (int pass = 0; pass < 6; pass++) {
            bool clean = true;
            for (int iz = 0; iz < g.nz; iz++) {
                const float cz0 = g.origin.z + iz * g.cell;
                if (cz0 >= sz) continue;
                for (int iy = 0; iy < g.ny; iy++) {
                    const float cy0 = g.origin.y + iy * g.cell, cy1 = cy0 + g.cell;
                    if (cy1 <= -sy || cy0 >= sy) continue;
                    const float ay = (cy0 <= 0.f && cy1 >= 0.f) ? 0.f : std::min(std::fabs(cy0), std::fabs(cy1));
                    for (int ix = 0; ix < g.nx; ix++) {
                        const float cx0 = g.origin.x + ix * g.cell, cx1 = cx0 + g.cell;
                        if (cx1 <= -sx || cx0 >= sx) continue;
                        const float ax = (cx0 <= 0.f && cx1 >= 0.f) ? 0.f : std::min(std::fabs(cx0), std::fabs(cx1));
                        if (ax + ay >= sd) continue;
                        const int c = (iz * g.ny + iy) * g.nx + ix;
                        if (g.cellStart[c] != g.cellStart[c + 1]) {
                            // Decide whether this cell is ceiling, side wall, back wall, or diagonal corner
                            if (cz0 > 1200.f * UU_TO_BT && cz0 < sz) {
                                sz = cz0 - g.cell;
                            } else if (ax > 2000.f * UU_TO_BT && ay > 2800.f * UU_TO_BT) {
                                sd = std::min(sd, ax + ay - g.cell * 1.5f);
                            } else if (ax / (sx + 1e-6f) > ay / (sy + 1e-6f)) {
                                sx = std::min(sx, ax - g.cell);
                            } else {
                                sy = std::min(sy, ay - g.cell);
                            }
                            clean = false;
                        }
                    }
                }
            }
            if (clean) break;
        }
        safeX = std::max(0.f, sx);
        safeY = std::max(0.f, sy);
        safeDiag = std::max(0.f, sd);
        safeZMax = std::max(0.f, sz);
    };
    computeSafeOctagon(ballGrid, ballSafeX, ballSafeY, ballSafeDiag, ballSafeZMax);
    computeSafeOctagon(wheelGrid, wheelSafeX, wheelSafeY, wheelSafeDiag, wheelSafeZMax);
    return true;
}

void ArenaHost::printStats() const
{
    auto stats = [](const char* name, const GridHost& g) {
        size_t nonEmpty = 0, maxLen = 0;
        const size_t n = g.cellStart.size() - 1;
        for (size_t i = 0; i < n; i++) {
            const size_t l = g.cellStart[i + 1] - g.cellStart[i];
            if (l) nonEmpty++;
            maxLen = std::max(maxLen, l);
        }
        std::printf("[arena] %s: %dx%dx%d cells, non-empty %zu, list entries %zu (%.1f on average per non-empty cell), max %zu, memory %.2f MB\n",
                    name, g.nx, g.ny, g.nz, nonEmpty, g.cellTris.size(), nonEmpty ? (double)g.cellTris.size() / nonEmpty : 0.0, maxLen,
                    (g.cellStart.size() * 4 + g.cellTris.size() * 2) / 1048576.0);
    };
    std::printf("[arena] %zu triangles (%.2f MB)\n", tris.size(), tris.size() * sizeof(TriData) / 1048576.0);
    stats("ball grid", ballGrid);
    stats("car grid", carGrid);
    stats("wheel grid", wheelGrid);
}

} // namespace bsim
