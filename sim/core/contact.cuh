// Bathysphere sim – sphere-vs-arena contact search with Bullet-style manifolds that persist across ticks (original code, written by Claude).
//
// Reproduced behaviour (Bullet 3.24 as shipped in RocketSim; Bullet: zlib, (c) Erwin Coumans; RocketSim: MIT):
//  * One manifold per collision object (16 meshes, 4 planes) with at most 4 points (btPersistentManifold).
//    RocketSim makes getCacheEntry always return -1: new points never replace old ones but are appended;
//    if the manifold is full, sortCachedPoints (keep deepest point, largest area) picks the one to replace.
//  * Manifolds live for one tick only: RocketSim's btRSBroadphase removes all pairs every tick and recreates them
//    (calculateOverlappingPairs), which frees the algorithm and the manifold. Order of manifolds =
//    order of the static objects (meshes in file order, then floor, ceiling, wall -x, wall +x).
//  * After the contact search, refreshContactPoints per object as in Bullet (practically no effect on fresh points).
//  * Mesh triangles are tested in Bullet's BVH traversal order (triangles are sorted that way on the host,
//    checked against Bullet: 16/16 meshes identical).
//  * Sphere–triangle: closest point, contact if distance < radius + threshold, normal = (center - point)/distance.
//  * Edge correction: btAdjustInternalEdgeContacts fully reimplemented (edge info computed on the host like
//    btGenerateInternalEdgeInfo), including clamping at convex edges.
// The sort/refresh rules follow Bullet closely (same order, same comparisons).
#pragma once
#include "arena.cuh"

namespace bsim {

constexpr int MANIFOLD_POINTS = 4;     // Bullet MANIFOLD_CACHE_SIZE
constexpr int BALL_MANIFOLDS = 6;      // simultaneously occupied objects (meshes + planes) per ball
constexpr int OBJ_PLANE0 = 16;         // object IDs: 0..15 meshes, 16..19 planes

struct MPoint {
    V3 locA;     // point on the ball, in the ball's frame (BT)
    V3 pB;       // point on the arena, world (BT)
    V3 n;        // normal on B (points towards the ball)
    float dist;  // distance (BT), < 0 = penetration
};

struct Manifold {
    int obj;     // -1 = free
    int n;
    MPoint p[MANIFOLD_POINTS];
};

BSIM_HD V3 nearestOnSegment(V3 p, V3 a, V3 b)
{
    const V3 ab = b - a;
    const float l2 = dot(ab, ab);
    float t = l2 > 0.f ? dot(p - a, ab) / l2 : 0.f;
    t = clampf(t, 0.f, 1.f);
    return a + ab * t;
}

BSIM_HD float btAngle(V3 ref0, V3 ref1, V3 swing) { return atan2f(dot(swing, ref0), dot(swing, ref1)); }

// btClampNormal (Bullet)
BSIM_HD bool clampNormal(V3 edge, V3 triN, V3 n, float corrected, V3& out)
{
    V3 ec = cross(edge, triN);
    ec = ec * (1.f / len(ec));
    const float cur = btAngle(ec, triN, n);
    if ((corrected < 0.f && cur < corrected) || (corrected >= 0.f && cur > corrected)) {
        out = mul(quatToMat(quatAxisAngle(edge, corrected - cur)), n);
        return true;
    }
    return false;
}

// btAdjustInternalEdgeContacts (Bullet 3.24, normalAdjustFlags = 0; closely ported). Changes n and pB;
// pA and dist stay (as in Bullet: the point on B is re-projected along the new normal).
BSIM_HD void adjustInternalEdge(const TriData& t, const TriEdgeInfo& info, V3 pA, float dist, V3& pB, V3& n)
{
    if (!(info.flags & TRI_HAS_INFO)) return;
    const float maxAng = 6.283185307179586f;
    const V3 v[3] = {t.a, t.b, t.c};
    V3 triN = cross(v[1] - v[0], v[2] - v[0]);
    triN = triN * (1.f / len(triN));
    const V3 contact = pB;
    V3 ln = n;
    ln = ln * (1.f / len(ln));
    int best = -1;
    float bestD = 1e18f;
    for (int e = 0; e < 3; e++) {
        if (!(fabsf(info.ang[e]) < maxAng)) continue;
        const float l = len(contact - nearestOnSegment(contact, v[e], v[(e + 1) % 3]));
        if (l < bestD) { best = e; bestD = l; }
    }
    if (best < 0 || !(bestD < 0.1f)) return;   // m_edgeDistanceThreshold
    const int e = best;
    bool concaveHit = false;
    if (info.ang[e] == 0.f) concaveHit = true;
    else {
        const bool convex = (info.flags & (TRI_CONVEX0 << e)) != 0;
        const float sw = convex ? 1.f : -1.f;
        const V3 edge = v[e] - v[(e + 1) % 3];
        const V3 nA = triN * sw;
        V3 cnB = quatRotate(quatAxisAngle(edge, info.ang[e]), triN);
        if (info.flags & (TRI_SWAP0 << e)) cnB = cnB * -1.f;
        const V3 nB = cnB * sw;
        if (dot(ln, nA) < 0.f && dot(ln, nB) < 0.f) concaveHit = true;
        else {
            V3 cl;
            if (clampNormal(edge, triN * sw, n, info.ang[e], cl) && dot(cl, triN) > 0.f) {
                n = cl;
                pB = pA - n * dist;
            }
        }
    }
    if (concaveHit) {
        if (dot(triN, ln) < 0.f) return;
        n = triN;
        pB = pA - n * dist;
    }
}

// Sphere (center c, radius r, BT) vs. one triangle. Returns true + point on the triangle (after edge correction),
// normal, distance.
BSIM_HD bool sphereTri(V3 c, float r, float thr, const TriData& t, const TriEdgeInfo& info, V3& pOut, V3& nOut, float& depthOut)
{
    const V3 p = closestOnTri(c, t.a, t.b, t.c);
    const V3 d = c - p;
    const float rt = r + thr;
    const float dist2 = dot(d, d);
    if (dist2 >= rt * rt) return false;
    V3 n;
    if (dist2 > 1.1920929e-7f) { const float dist = sqrtf(dist2); n = d * (1.f / dist); depthOut = dist - r; }
    else { n = t.n; depthOut = -r; }
    if (depthOut > thr) return false;   // btManifoldResult::addContactPoint
    V3 pB = p;
    adjustInternalEdge(t, info, p + n * depthOut, depthOut, pB, n);
    pOut = pB;
    nOut = n;
    return true;
}

// btPersistentManifold::sortCachedPoints (gContactCalcArea3Points = true, KEEP_DEEPEST_POINT)
BSIM_HD int sortCachedPoints(const Manifold& m, const MPoint& pt)
{
    int maxPen = -1;
    float maxPenetration = pt.dist;
    for (int i = 0; i < 4; i++)
        if (m.p[i].dist < maxPenetration) { maxPen = i; maxPenetration = m.p[i].dist; }
    float res[4] = {0.f, 0.f, 0.f, 0.f};
    if (maxPen != 0) res[0] = len2(cross(pt.locA - m.p[1].locA, m.p[3].locA - m.p[2].locA));
    if (maxPen != 1) res[1] = len2(cross(pt.locA - m.p[0].locA, m.p[3].locA - m.p[2].locA));
    if (maxPen != 2) res[2] = len2(cross(pt.locA - m.p[0].locA, m.p[3].locA - m.p[1].locA));
    if (maxPen != 3) res[3] = len2(cross(pt.locA - m.p[0].locA, m.p[2].locA - m.p[1].locA));
    int idx = -1;
    float best = -3.4e38f;
    for (int i = 0; i < 4; i++) { const float a = fabsf(res[i]); if (a > best) { best = a; idx = i; } }
    return idx;
}

BSIM_HD void manifoldAdd(Manifold& m, const MPoint& pt)
{
    int idx = m.n;
    if (idx == MANIFOLD_POINTS) idx = sortCachedPoints(m, pt);
    else m.n++;
    if (idx < 0) idx = 0;
    m.p[idx] = pt;
}

// btPersistentManifold::refreshContactPoints (A = ball with pose pos/rot, B = static arena)
BSIM_HD void manifoldRefresh(Manifold& m, V3 pos, const M3& rot, float thr)
{
    for (int i = m.n - 1; i >= 0; i--) {
        MPoint& q = m.p[i];
        const V3 pA = pos + mul(rot, q.locA);
        q.dist = dot(pA - q.pB, q.n);
    }
    for (int i = m.n - 1; i >= 0; i--) {
        const MPoint& q = m.p[i];
        bool remove = q.dist > thr;
        if (!remove) {
            const V3 pA = pos + mul(rot, q.locA);
            const V3 proj = pA - q.n * q.dist;
            const V3 diff = q.pB - proj;
            remove = dot(diff, diff) > thr * thr;
        }
        if (remove) { m.p[i] = m.p[m.n - 1]; m.n--; }
    }
}

// find or create the manifold for object obj (nullptr if all slots are taken)
BSIM_HD Manifold* manifoldFor(Manifold* ms, int obj)
{
    Manifold* freeSlot = nullptr;
    for (int i = 0; i < BALL_MANIFOLDS; i++) {
        if (ms[i].obj == obj) return &ms[i];
        if (!freeSlot && ms[i].obj < 0) freeSlot = &ms[i];
    }
    if (freeSlot) { freeSlot->obj = obj; freeSlot->n = 0; }
    return freeSlot;
}

BSIM_HD void addBallPoint(Manifold* ms, int obj, V3 pos, const M3& rot, V3 pB, V3 n, float dist)
{
    Manifold* m = manifoldFor(ms, obj);
    if (!m) return;   // overflow (more than BALL_MANIFOLDS objects at once) – not expected
    MPoint pt;
    const V3 pA = pB + n * dist;
    pt.locA = mulT(rot, pA - pos);
    pt.pB = pB; pt.n = n; pt.dist = dist;
    manifoldAdd(*m, pt);
}

// Ball–arena contact search for one tick (fresh manifolds): insert points, then refresh.
BSIM_HD bool ballArenaContacts(const ArenaView& A, Manifold* ms, V3 c, const M3& rot, float r, float thr)
{
    const float H = ARENA_HEIGHT * UU_TO_BT, X = ARENA_EXTENT_X * UU_TO_BT;
    const bool inSafe = inBallSafe(A, c);
    for (int i = 0; i < BALL_MANIFOLDS; i++) { ms[i].obj = -1; ms[i].n = 0; }
    // Fast-out in open air: guaranteed zero mesh triangles and zero plane contacts!
    if (inSafe && (c.z - r) >= thr) return false;
    // meshes (skipped completely in exact mesh-free interior!)
    if (!inSafe) {
        uint32_t b, e;
        cellRange(A.ballGrid, c, b, e);
        for (uint32_t i = b; i < e; i++) {
            const uint16_t ti = ldro(A.ballGrid.cellTris + i);
            const TriData t = loadTri(A.tris + ti);
            V3 p, n;
            float d;
            if (sphereTri(c, r, thr, t, loadInfo(A.triInfo + ti), p, n, d)) addBallPoint(ms, ldro(A.triMesh + ti), c, rot, p, n, d);
        }
    }
    // planes (RocketSim adds them in addition to the meshes; btConvexPlaneCollisionAlgorithm)
    { const float d = c.z - r;       if (d < thr) addBallPoint(ms, OBJ_PLANE0 + 0, c, rot, v3(c.x, c.y, 0.f), v3(0, 0, 1), d); }
    if (!inSafe) {
        { const float d = H - (c.z + r); if (d < thr) addBallPoint(ms, OBJ_PLANE0 + 1, c, rot, v3(c.x, c.y, H), v3(0, 0, -1), d); }
        { const float d = c.x - r + X;   if (d < thr) addBallPoint(ms, OBJ_PLANE0 + 2, c, rot, v3(-X, c.y, c.z), v3(1, 0, 0), d); }
        { const float d = X - (c.x + r); if (d < thr) addBallPoint(ms, OBJ_PLANE0 + 3, c, rot, v3(X, c.y, c.z), v3(-1, 0, 0), d); }
    }
    bool any = false;
    for (int i = 0; i < BALL_MANIFOLDS; i++) {
        if (ms[i].obj >= 0 && ms[i].n > 0) {
            manifoldRefresh(ms[i], c, rot, thr);
            if (ms[i].n > 0) any = true;
        }
    }
    return any;
}

} // namespace bsim
