// Bathysphere sim – arena queries (original design, by Claude).
//
// Structure:
//  * four infinite planes as in RocketSim (floor z=0, ceiling z=2048, side walls x=±4096),
//  * the facets of the game's collision meshes (all 16 meshes, whole arena; triangles per mesh stored in Bullet's
//    BVH traversal order so that contact points are generated in the same order as in RocketSim),
//  * a candidate grid (64 uu): per cell all triangles closer than the query radius (ascending).
//    The originally planned folding onto one quadrant (meshes are mirror-symmetric) was dropped: the
//    mirrored triangles belong to other meshes with a different BVH order, which would break parity.
//
// All coordinates in Bullet units (BT).
#pragma once
#include <cstdint>
#include "vmath.cuh"
#include "consts.cuh"

namespace bsim {

struct TriData {      // one triangle, 12 floats = 48 B
    V3 a, b, c;       // corners (BT)
    V3 n;             // unit normal (b-a)x(c-a), only for rays
};

// Edge info per triangle like btTriangleInfo (Bullet): angle per edge (V0V1, V1V2, V2V0; 2*pi = no
// neighbouring edge) and flags (convex, normal-B swap, info present).
constexpr uint32_t TRI_CONVEX0 = 1, TRI_SWAP0 = 8, TRI_HAS_INFO = 256;   // CONVEX<<e, SWAP<<e
struct TriEdgeInfo {
    float ang[3];
    uint32_t flags;
};

struct GridView {
    const uint32_t* cellStart = nullptr;  // nCells + 1
    const uint16_t* cellTris = nullptr;   // indices into tris
    V3 origin;        // corner (BT)
    float invCell;    // 1 / cell size (BT)
    int nx, ny, nz;
};

struct ArenaView {
    const TriData* tris = nullptr;
    const TriEdgeInfo* triInfo = nullptr; // edge info (Bullet btTriangleInfo)
    const uint8_t* triMesh = nullptr;    // mesh index (= collision object) per triangle
    GridView ballGrid, carGrid;
    GridView wheelGrid;   // wheel rays: cell 32 uu, radius 54 uu (ray <= 49.6 uu), ascending by triangle
    // Reimplementation of btRSBroadphase (RocketSim): per cell the static objects (0..15 meshes, 16..19 planes) in Bullet's
    // order, plus their broadphase AABB (after the first updateAabbs, i.e. + gContactBreakingThreshold).
    const uint32_t* bpCellStart = nullptr;   // BP_CELLS + 1
    const uint8_t* bpCellStatics = nullptr;
    const V3* staticAabb = nullptr;          // 2 * N_STATICS: min, max
    // Exact host-computed mesh-free octagonal interior bounds (BT): inside |x|<safeX && |y|<safeY && |x|+|y|<safeDiag && z<safeZMax,
    // the corresponding triangle grid is guaranteed 100% empty (zero global memory lookups).
    float ballSafeX = 0.f, ballSafeY = 0.f, ballSafeDiag = 0.f, ballSafeZMax = 0.f;
    float wheelSafeX = 0.f, wheelSafeY = 0.f, wheelSafeDiag = 0.f, wheelSafeZMax = 0.f;
};

BSIM_HD bool inBallSafe(const ArenaView& A, V3 p) {
    const float ax = fabsf(p.x), ay = fabsf(p.y);
    return ax < A.ballSafeX && ay < A.ballSafeY && (ax + ay) < A.ballSafeDiag && p.z < A.ballSafeZMax;
}
BSIM_HD bool inWheelSafe(const ArenaView& A, V3 p) {
    const float ax = fabsf(p.x), ay = fabsf(p.y);
    return ax < A.wheelSafeX && ay < A.wheelSafeY && (ax + ay) < A.wheelSafeDiag && p.z < A.wheelSafeZMax;
}

// btRSBroadphase grid with RocketSim's ArenaConfig defaults (minPos/maxPos/maxAABBLen, HEAVY)
constexpr int N_STATICS = 20;
constexpr float BP_CELL = 370.f * UU_TO_BT * 1.f;
constexpr int BP_NX = 31, BP_NY = 33, BP_NZ = 6, BP_CELLS = BP_NX * BP_NY * BP_NZ;
BSIM_HD V3 bpMinPos() { return v3(-5600.f * UU_TO_BT, -6000.f * UU_TO_BT, 0.f * UU_TO_BT); }
BSIM_HD V3 bpMaxPos() { return v3(5600.f * UU_TO_BT, 6000.f * UU_TO_BT, 2200.f * UU_TO_BT); }
// btRSBroadphase::GetCellIndices: (pos - minPos) / cellSize (btVector3 / s = * (1/s)), truncation, clamping
BSIM_HD void bpCellIndices(V3 pos, int& i, int& j, int& k)
{
    const float inv = 1.f / BP_CELL;
    const V3 f = (pos - bpMinPos()) * inv;
    i = (int)f.x; j = (int)f.y; k = (int)f.z;
    i = i < 0 ? 0 : (i > BP_NX - 1 ? BP_NX - 1 : i);
    j = j < 0 ? 0 : (j > BP_NY - 1 ? BP_NY - 1 : j);
    k = k < 0 ? 0 : (k > BP_NZ - 1 ? BP_NZ - 1 : k);
}
BSIM_HD int bpCellIdx(V3 pos) { int i, j, k; bpCellIndices(pos, i, j, k); return i * BP_NY * BP_NZ + j * BP_NZ + k; }

#ifdef __CUDA_ARCH__
template <class T> __device__ __forceinline__ T ldro(const T* p) { return __ldg(p); }
BSIM_HD TriData loadTri(const TriData* t)
{
    const float4* p = reinterpret_cast<const float4*>(t);
    const float4 q0 = __ldg(p), q1 = __ldg(p + 1), q2 = __ldg(p + 2);
    return {{q0.x, q0.y, q0.z}, {q0.w, q1.x, q1.y}, {q1.z, q1.w, q2.x}, {q2.y, q2.z, q2.w}};
}
BSIM_HD TriEdgeInfo loadInfo(const TriEdgeInfo* t)
{
    const float4 q = __ldg(reinterpret_cast<const float4*>(t));
    return {{q.x, q.y, q.z}, __float_as_uint(q.w)};
}
#else
template <class T> inline T ldro(const T* p) { return *p; }
inline TriEdgeInfo loadInfo(const TriEdgeInfo* t) { return *t; }
inline TriData loadTri(const TriData* t) { return *t; }
#endif

// cell range [begin,end) for point q; empty outside the grid
BSIM_HD void cellRange(const GridView& g, V3 q, uint32_t& begin, uint32_t& end)
{
    const int ix = (int)floorf((q.x - g.origin.x) * g.invCell);
    const int iy = (int)floorf((q.y - g.origin.y) * g.invCell);
    const int iz = (int)floorf((q.z - g.origin.z) * g.invCell);
    if (ix < 0 || iy < 0 || iz < 0 || ix >= g.nx || iy >= g.ny || iz >= g.nz) { begin = end = 0; return; }
    const int c = (iz * g.ny + iy) * g.nx + ix;
    begin = ldro(g.cellStart + c);
    end = ldro(g.cellStart + c + 1);
}

// Closest point on a triangle (standard method after Ericson, "Real-Time Collision Detection" 5.1.5;
// RocketSim's Bullet version uses the same case split in SphereTriangleDetector).
BSIM_HD V3 closestOnTri(V3 p, V3 a, V3 b, V3 c)
{
    const V3 ab = b - a, ac = c - a, ap = p - a;
    const float d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0.f && d2 <= 0.f) return a;
    const V3 bp = p - b;
    const float d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0.f && d4 <= d3) return b;
    const V3 cp = p - c;
    const float d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0.f && d5 <= d6) return c;
    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.f && d1 >= 0.f && d3 <= 0.f) return a + ab * (d1 / (d1 - d3));
    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.f && d2 >= 0.f && d6 <= 0.f) return a + ac * (d2 / (d2 - d6));
    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.f && (d4 - d3) >= 0.f && (d5 - d6) >= 0.f) return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    const float denom = 1.f / (va + vb + vc);
    return a + ab * (vb * denom) + ac * (vc * denom);
}

// Is p (projected) inside the triangle? Edge test against the normal.
BSIM_HD bool insideTri(V3 p, V3 a, V3 b, V3 c, V3 n)
{
    return dot(cross(b - a, p - a), n) >= 0.f && dot(cross(c - b, p - b), n) >= 0.f && dot(cross(a - c, p - c), n) >= 0.f;
}

} // namespace bsim
