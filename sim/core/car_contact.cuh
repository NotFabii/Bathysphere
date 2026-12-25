// Bathysphere sim – contacts of the car body with the arena and the contact solver for the car (original code, written by Claude).
//
// Reproduced behaviour (Bullet 3.24 as shipped in RocketSim; Bullet: zlib, (c) Erwin Coumans; RocketSim: MIT, (c) Zealan):
//  * Car body = btCompoundShape with one btBoxShape (child transform = hitbox offset, no rotation).
//  * Box vs. plane: btConvexPlaneCollisionAlgorithm::processCollision, one point per tick (perturbation iterations
//    do not kick in, m_minimumPointsPerturbationThreshold = 0). Support point = box corner including margin.
//  * Box vs. mesh triangle: btConvexConcaveCollisionAlgorithm -> GJK per triangle (car_gjk.cuh).
//  * One manifold per (car, static object), at most 4 points (sortCachedPoints). The game keeps the points for the next
//    tick (KeptSet), followed by refreshContactPoints. RocketSim starts from nothing every tick.
//  * RocketSim Arena::_BtCallback_OnCarWorldCollision: friction 0.3, restitution 0.3, worldContact = last normal.
//    RocketSim calls btAdjustInternalEdgeContacts for all contacts (only meshes have edge info).
//  * Solver: btSequentialImpulseConstraintSolver with SOLVER_SIMD (SSE2 row solver, dot product x+(y+z)),
//    one friction direction (SOLVER_USE_2_FRICTION_DIRECTIONS off), split impulse always on (threshold 1e30 in RocketSim),
//    10 iterations, contact rows before friction rows, friction limits from the contact impulse.
// The order of operations follows Bullet bit-exactly, as far as can be checked on the host.
#pragma once
#include "car.cuh"
#include "ball.cuh"
#if __has_include("car_gjk.cuh")
#include "car_gjk.cuh"
#else
namespace bsim { BSIM_HD bool gjkBoxTri(const M3&, V3, V3, float, V3, V3, V3, float, V3&, V3&, float&) { return false; } }
#endif

namespace bsim {

constexpr int CAR_MANIFOLDS = 6;
constexpr int CAR_MAX_ROWS = CAR_MANIFOLDS * MANIFOLD_POINTS;
constexpr float CARWORLD_FRICTION = 0.3f;      // RLConst::CARWORLD_COLLISION_FRICTION
constexpr float CARWORLD_RESTITUTION = 0.3f;   // RLConst::CARWORLD_COLLISION_RESTITUTION

struct CPoint {
    V3 locA;     // point on the car, in the car's body frame (btTransform::invXform)
    V3 locB;     // point on B in the static object's frame
    V3 pA, pB;   // world points (after refreshContactPoints)
    V3 n;        // normal on B (points towards the car)
    float dist;
};

struct CManifold {
    int obj;     // -1 free; 0..15 meshes, 16..19 planes
    int n;
    V3 org;      // origin of the static object (world, BT)
    CPoint p[MANIFOLD_POINTS];
};

// SSE dot product of the row solvers (btSimdDot3): x + (y + z)
BSIM_HD float dotS(V3 a, V3 b) { const float x = a.x * b.x, y = a.y * b.y, z = a.z * b.z; return x + (y + z); }

// sortCachedPoints for CPoint (same rules as contact.cuh)
BSIM_HD int sortCachedPointsC(const CManifold& m, const CPoint& pt)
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

struct CarWorldCtx {
    V3 pos;
    M3 rot, rotT;
    float thr;
    bool worldContact;
    V3 worldNormal;
};

BSIM_HD CManifold* cManifoldFor(CManifold* ms, int obj, V3 org)
{
    CManifold* freeSlot = nullptr;
    for (int i = 0; i < CAR_MANIFOLDS; i++) {
        if (ms[i].obj == obj) return &ms[i];
        if (!freeSlot && ms[i].obj < 0) freeSlot = &ms[i];
    }
    if (freeSlot) { freeSlot->obj = obj; freeSlot->n = 0; freeSlot->org = org; }
    return freeSlot;
}

// btManifoldResult::addContactPoint + RocketSim's contact callback
BSIM_HD CPoint* carAddPoint(CarWorldCtx& x, CManifold* ms, int obj, V3 org, V3 n, V3 pB, float depth)
{
    if (depth > x.thr) return nullptr;
    CManifold* m = cManifoldFor(ms, obj, org);
    if (!m) return nullptr;
    CPoint pt;
    const V3 pA = pB + n * depth;
    pt.locA = mul(x.rotT, pA - x.pos);
    pt.locB = pB - org;   // static objects without rotation: invXform = v - origin
    pt.pA = pA; pt.pB = pB; pt.n = n; pt.dist = depth;
    int idx = -1;
    {   // btPersistentManifold::getCacheEntry
        float best = x.thr * x.thr;
        for (int i = 0; i < m->n; i++) { const float q = len2(m->p[i].locA - pt.locA); if (q < best) { best = q; idx = i; } }
    }
    if (idx < 0) {
        idx = m->n;
        if (idx == MANIFOLD_POINTS) idx = sortCachedPointsC(*m, pt);
        else m->n++;
        if (idx < 0) idx = 0;
    }
    m->p[idx] = pt;
    x.worldContact = true;
    x.worldNormal = n;   // RocketSim: the callback sets the normal before btAdjustInternalEdgeContacts
    return &m->p[idx];
}

// btPersistentManifold::refreshContactPoints (A = car, B = static without rotation)
BSIM_HD void cManifoldRefresh(CManifold& m, const CarWorldCtx& x)
{
    for (int i = m.n - 1; i >= 0; i--) {
        CPoint& q = m.p[i];
        q.pA = mul(x.rot, q.locA) + x.pos;
        q.pB = q.locB + m.org;
        q.dist = dot(q.pA - q.pB, q.n);
    }
    for (int i = m.n - 1; i >= 0; i--) {
        const CPoint& q = m.p[i];
        bool remove = q.dist > x.thr;
        if (!remove) {
            const V3 proj = q.pA - q.n * q.dist;
            const V3 diff = q.pB - proj;
            remove = dot(diff, diff) > x.thr * x.thr;
        }
        if (remove) { m.p[i] = m.p[m.n - 1]; m.n--; }
    }
}

// btBoxShape::localGetSupportingVertex (btFsels: component >= 0 -> +h)
BSIM_HD V3 boxSupport(V3 d, V3 h) { return v3(d.x >= 0.f ? h.x : -h.x, d.y >= 0.f ? h.y : -h.y, d.z >= 0.f ? h.z : -h.z); }

// btConvexPlaneCollisionAlgorithm::processCollision (plane without rotation with origin org, plane constant 0)
BSIM_HD void carPlaneContact(CarWorldCtx& x, CManifold* ms, int obj, const CarConst& K, V3 cOrig, V3 n, V3 org)
{
    const V3 dir = mul(x.rotT, -n);                    // planeInConvex.getBasis() * -planeNormal
    const V3 vtx = boxSupport(dir, K.halfExt);
    const V3 vtxInPlane = mul(x.rot, vtx) + (cOrig + -org);
    const float distance = dot(n, vtxInPlane) - 0.f;
    if (!(distance < x.thr)) return;
    const V3 proj = vtxInPlane - n * distance;
    const V3 pB = proj + org;
    carAddPoint(x, ms, OBJ_PLANE0 + obj, org, n, pB, distance);
}

// btConvexConcaveCollisionAlgorithm for one mesh triangle (meshes sit at the origin without rotation):
// TestTriangleAgainstAabb2, early-out via support points (BT_DISABLE_CONVEX_CONCAVE_EARLY_OUT is not set),
// GJK (car_gjk.cuh), addContactPoint, RocketSim's callback, btAdjustInternalEdgeContacts.
// Split in three: carTriNear are the cheap tests, carTriGjk the expensive search, carTriAdd the rest.
BSIM_HD bool carTriNear(const CarWorldCtx& x, const CarConst& K, V3 cOrig, const M3& Rinv, V3 aMin, V3 aMax, const TriData& t)
{
    if (fminf(fminf(t.a.x, t.b.x), t.c.x) > aMax.x) return false;
    if (fmaxf(fmaxf(t.a.x, t.b.x), t.c.x) < aMin.x) return false;
    if (fminf(fminf(t.a.y, t.b.y), t.c.y) > aMax.y) return false;
    if (fmaxf(fmaxf(t.a.y, t.b.y), t.c.y) < aMin.y) return false;
    if (fminf(fminf(t.a.z, t.b.z), t.c.z) > aMax.z) return false;
    if (fmaxf(fmaxf(t.a.z, t.b.z), t.c.z) < aMin.z) return false;
    {
        V3 tn = btNormalize(cross(t.b - t.a, t.c - t.a));
        V3 lp = boxSupport(mul(Rinv, tn), K.halfExt);
        V3 wp = mul(x.rot, lp) + cOrig;
        if (dot(tn, t.a) - dot(tn, wp) > x.thr) return false;
        tn = tn * -1.f;
        lp = boxSupport(mul(Rinv, tn), K.halfExt);
        wp = mul(x.rot, lp) + cOrig;
        if (dot(tn, t.a) - dot(tn, wp) > x.thr) return false;
    }
    return true;
}

BSIM_HD bool carTriGjk(const M3& rot, V3 cOrig, const CarConst& K, const TriData& t, V3& nB, V3& pB, float& d)
{
    const float md = K.margin + 0.f + K.contactThr;
    return gjkBoxTri(rot, cOrig, K.halfImpl, K.margin, t.a, t.b, t.c, md * md, nB, pB, d);
}

BSIM_HD void carTriAdd(CarWorldCtx& x, CManifold* ms, const TriData& t, const TriEdgeInfo& info, int mesh, V3 nB, V3 pB, float d)
{
    CPoint* cp = carAddPoint(x, ms, mesh, zero3(), nB, pB, d);
    if (!cp) return;
    V3 pb = cp->pB, nn = cp->n;
    adjustInternalEdge(t, info, cp->pA, cp->dist, pb, nn);
    cp->pB = pb; cp->n = nn; cp->locB = pb - zero3();
}

// Triangles close to the car, one after the other in the order of Bullet.
struct TriSearch {
    const ArenaView& A;
    const CarWorldCtx& x;
    const CarConst& K;
    V3 cOrig, aMin, aMax;
    M3 Rinv;
    uint32_t i, e;
    BSIM_HD TriSearch(const ArenaView& A_, const CarWorldCtx& x_, const CarConst& K_, V3 cOrig_) : A(A_), x(x_), K(K_), cOrig(cOrig_)
    {
        const M3 aR = {v3(fabsf(x.rot.r0.x), fabsf(x.rot.r0.y), fabsf(x.rot.r0.z)), v3(fabsf(x.rot.r1.x), fabsf(x.rot.r1.y), fabsf(x.rot.r1.z)),
                       v3(fabsf(x.rot.r2.x), fabsf(x.rot.r2.y), fabsf(x.rot.r2.z))};
        const V3 ext = mul(aR, K.halfExt);
        aMin = cOrig - ext; aMax = cOrig + ext;
        Rinv = inverse(x.rot);
        cellRange(A.carGrid, cOrig, i, e);
    }
    BSIM_HD int next(TriData& tri)      // index of the triangle, -1 at the end
    {
        while (i < e) {
            const int ti = ldro(A.carGrid.cellTris + i);
            i++;
            tri = loadTri(A.tris + ti);
            if (carTriNear(x, K, cOrig, Rinv, aMin, aMax, tri)) return ti;
        }
        return -1;
    }
};

// Results of the GJK for the triangles of a car, computed on the spot. The GPU has a stage of its own for them (StoredTris).
struct LocalTris {
    TriSearch search;
    BSIM_HD int next(TriData& tri, bool& hit, V3& nB, V3& pB, float& d)
    {
        const int ti = search.next(tri);
        if (ti >= 0) hit = carTriGjk(search.x.rot, search.cOrig, search.K, tri, nB, pB, d);
        return ti;
    }
};

template <class Tris>
BSIM_HD_NOINLINE void carMeshContacts(const ArenaView& A, CarWorldCtx& x, CManifold* ms, Tris& tris)
{
    int curMesh = -1;
    TriData tri;
    V3 nB, pB;
    float d;
    bool hit = false;
    for (int ti; (ti = tris.next(tri, hit, nB, pB, d)) >= 0;) {
        const int mesh = ldro(A.triMesh + ti);
        if (mesh != curMesh) {
            if (curMesh >= 0) for (int k = 0; k < CAR_MANIFOLDS; k++) if (ms[k].obj == curMesh && ms[k].n > 0) cManifoldRefresh(ms[k], x);
            curMesh = mesh;
        }
        if (hit) carTriAdd(x, ms, tri, loadInfo(A.triInfo + ti), mesh, nB, pB, d);
    }
    if (curMesh >= 0) for (int k = 0; k < CAR_MANIFOLDS; k++) if (ms[k].obj == curMesh && ms[k].n > 0) cManifoldRefresh(ms[k], x);
}

// Can the car body touch the arena? False when it is above the floor and inside the mesh-free interior.
BSIM_HD bool carNearArena(const ArenaView& A, V3 pos, const M3& rot, const CarConst& K)
{
    const V3 cOrig = mul(rot, K.hitboxOfs) + pos;
    if (!inBallSafe(A, cOrig)) return true;
    const float floorZ = fabsf(rot.r2.x) * K.halfExt.x + fabsf(rot.r2.y) * K.halfExt.y + fabsf(rot.r2.z) * K.halfExt.z;
    return !((cOrig.z - floorZ) >= K.contactThr);
}

BSIM_HD V3 planeOrigin(int i)
{
    const float H = ARENA_HEIGHT * UU_TO_BT, X = ARENA_EXTENT_X * UU_TO_BT;
    return i == 0 ? v3(0, 0, 0) : i == 1 ? v3(0, 0, H) : i == 2 ? v3(-X, 0, H / 2) : v3(X, 0, H / 2);
}

// Car–arena contact search for one tick. Returns true if any contact point exists after refresh.
template <class Tris>
BSIM_HD bool carArenaContacts(const ArenaView& A, CarWorldCtx& x, CManifold* ms, const CarConst& K, Tris* tris, KeptSet* keep = nullptr)
{
    const V3 cOrig = mul(x.rot, K.hitboxOfs) + x.pos;
    const bool inSafe = inBallSafe(A, cOrig);
    // Fast-out when car body is safely above floor & inside mesh-free interior (very common while driving/flying!)
    if (inSafe) {
        const float floorZ = fabsf(x.rot.r2.x) * K.halfExt.x + fabsf(x.rot.r2.y) * K.halfExt.y + fabsf(x.rot.r2.z) * K.halfExt.z;
        if ((cOrig.z - floorZ) >= x.thr) {
            ms[0].obj = -1; ms[0].n = 0;
            if (keep) keep->n = 0;
            return false;
        }
    }
    for (int i = 0; i < CAR_MANIFOLDS; i++) { ms[i].obj = -1; ms[i].n = 0; }
    if (keep) {
        for (int i = 0; i < keep->n; i++) {
            const KeptPoint& q = keep->p[i];
            CManifold* m = cManifoldFor(ms, q.obj, q.obj < OBJ_PLANE0 ? zero3() : planeOrigin(q.obj - OBJ_PLANE0));
            if (!m || m->n == MANIFOLD_POINTS) continue;
            CPoint& p = m->p[m->n++];
            p.locA = q.locA; p.locB = q.locB; p.n = q.n;
        }
        for (int i = 0; i < CAR_MANIFOLDS; i++) if (ms[i].obj >= 0) cManifoldRefresh(ms[i], x);
    }
    if (!inSafe) {
        if (tris) carMeshContacts(A, x, ms, *tris);
        else { LocalTris local{TriSearch(A, x, K, cOrig)}; carMeshContacts(A, x, ms, local); }
    }
    const float H = ARENA_HEIGHT * UU_TO_BT, X = ARENA_EXTENT_X * UU_TO_BT;
    carPlaneContact(x, ms, 0, K, cOrig, v3(0, 0, 1), v3(0, 0, 0));
    if (!inSafe) {
        carPlaneContact(x, ms, 1, K, cOrig, v3(0, 0, -1), v3(0, 0, H));
        carPlaneContact(x, ms, 2, K, cOrig, v3(1, 0, 0), v3(-X, 0, H / 2));
        carPlaneContact(x, ms, 3, K, cOrig, v3(-1, 0, 0), v3(X, 0, H / 2));
    }
    bool any = false;
    for (int i = 0; i < CAR_MANIFOLDS; i++) {
        if (ms[i].obj >= OBJ_PLANE0 && ms[i].n > 0) cManifoldRefresh(ms[i], x);
        if (ms[i].obj >= 0 && ms[i].n > 0) any = true;
    }
    if (keep) {
        keep->n = 0;
        for (int i = 0; i < CAR_MANIFOLDS; i++) if (ms[i].obj >= 0)
            for (int j = 0; j < ms[i].n && keep->n < KEPT_POINTS; j++) keep->p[keep->n++] = {ms[i].p[j].locA, ms[i].p[j].locB, ms[i].p[j].n, ms[i].obj};
    }
    return any;
}

// Contact of the car body with the arena, reduced to what the solver needs.
struct CarHit {
    V3 n, rel;      // normal on the arena, contact point relative to the car's centre
    float dist;
    int obj;
};

// Contacts of one car in solver order. Returns their number. tris: nullptr or results of the GJK that already exist.
template <class Tris>
BSIM_HD int carArenaHits(const ArenaView& A, V3 pos, const M3& rot, const CarConst& K, CarHit* out, bool& worldContact, V3& worldNormal, Tris* tris, KeptSet* keep = nullptr)
{
    CManifold ms[CAR_MANIFOLDS];
    CarWorldCtx x;
    x.pos = pos; x.rot = rot; x.rotT = transpose(rot); x.thr = K.contactThr;
    x.worldContact = false; x.worldNormal = zero3();
    for (int m = 0; m < CAR_MANIFOLDS; m++) { ms[m].obj = -1; ms[m].n = 0; }
    carArenaContacts(A, x, ms, K, tris, keep);
    worldContact = x.worldContact; worldNormal = x.worldNormal;
    int n = 0;
    for (int m = 0; m < CAR_MANIFOLDS; m++) {
        if (ms[m].obj < 0) continue;
        for (int j = 0; j < ms[m].n; j++) out[n++] = {ms[m].p[j].n, ms[m].p[j].pA - pos, ms[m].p[j].dist, ms[m].obj};
    }
    return n;
}

// solver row: car vs. static world
struct CRow {
    V3 n, rxn, angComp;
    float jacInv, rhs, rhsPen, applied, appliedPush, lo, hi, friction;
    int contactIdx;
};

// gResolveSingleConstraintRowLowerLimit_sse2 / Generic_sse2 (body B static: contribution 0, cfm 0)
BSIM_HD float cRowSolve(CRow& c, bool generic, float invMass, V3& dLin, V3& dAng)
{
    const float app0 = c.applied;
    float delta = c.rhs - app0 * 0.f;
    const float dv1 = dotS(c.n, dLin) + dotS(c.rxn, dAng);
    delta = delta - dv1 * c.jacInv;
    const float sum = app0 + delta;
    const bool lowerLess = sum < c.lo, upperLess = sum < c.hi;
    if (lowerLess) { delta = c.lo - app0; c.applied = c.lo; }
    else c.applied = sum;
    if (generic && !upperLess) { delta = c.hi - app0; c.applied = c.hi; }
    const V3 lin = v3(c.n.x * invMass, c.n.y * invMass, c.n.z * invMass);
    dLin = dLin + lin * delta;
    dAng = dAng + c.angComp * delta;
    return delta;
}

// gResolveSplitPenetrationImpulse_sse2
BSIM_HD float cRowSplit(CRow& c, float invMass, V3& push, V3& turn)
{
    if (c.rhsPen == 0.f) return 0.f;
    const float app0 = c.appliedPush;
    float delta = c.rhsPen - app0 * 0.f;
    const float dv1 = dotS(c.n, push) + dotS(c.rxn, turn);
    delta = delta - dv1 * c.jacInv;
    const float sum = app0 + delta;
    if (sum < c.lo) { delta = c.lo - app0; c.appliedPush = c.lo; }
    else c.appliedPush = sum;
    const V3 lin = v3(c.n.x * invMass, c.n.y * invMass, c.n.z * invMass);
    push = push + lin * delta;
    turn = turn + c.angComp * delta;
    return delta;
}

// One Bullet step for a car without other dynamic bodies: contact search (pose at tick start), solver,
// write-back (writebackVelocityAndTransform), integration (predictIntegratedTransform).
BSIM_HD void carWorldStep(const ArenaView& A, CarState& c, const CarConst& K)
{
    if (c.isDemoed) return;
    const float dt = TICK_DT;
    CarWorldCtx x;
    x.pos = c.pos; x.rot = c.rot; x.rotT = transpose(c.rot); x.thr = K.contactThr;
    x.worldContact = false; x.worldNormal = zero3();
    CManifold ms[CAR_MANIFOLDS];
    carArenaContacts(A, x, ms, K, (LocalTris*)nullptr);
    if (x.worldContact) { c.worldContact = 1; c.worldContactNormal = x.worldNormal; }

    c.totalForce += K.gravityForce;
    const M3 Iw = invInertiaWorld(K, c.rot);
    const V3 extF = c.totalForce * K.invMass * dt;
    const V3 extT = vmulM(c.totalTorque, Iw) * dt;
    const V3 linE = c.vel + extF, angE = c.ang + extT;

    CRow rows[CAR_MAX_ROWS], fr[CAR_MAX_ROWS];
    int nr = 0;
    const float invDt = 1.f / dt;
    for (int mi = 0; mi < CAR_MANIFOLDS; mi++) {
        const CManifold& m = ms[mi];
        if (m.obj < 0) continue;
        for (int j = 0; j < m.n; j++) {
            const CPoint& cp = m.p[j];
            const V3 rel1 = cp.pA - c.pos;
            CRow& r = rows[nr];
            r.n = cp.n;
            r.rxn = cross(rel1, cp.n);
            r.angComp = mul(Iw, r.rxn);
            {
                const V3 vec = cross(r.angComp, rel1);
                const float denom0 = K.invMass + dot(cp.n, vec);
                r.jacInv = 1.f / (denom0 + 0.f + 0.f);
            }
            float rest;
            {
                const V3 vel1 = c.vel + cross(c.ang, rel1);
                const float relVel = dot(cp.n, vel1);
                rest = fabsf(relVel) < RESTITUTION_VEL_THRESH_BT ? 0.f : CARWORLD_RESTITUTION * -relVel;
                if (rest <= 0.f) rest = 0.f;
            }
            r.applied = 0.f; r.appliedPush = 0.f;
            {
                const float pen = cp.dist + 0.f;
                const float relVel = dot(cp.n, linE) + dot(r.rxn, angE);
                const float posErr = pen > 0.f ? 0.f : -pen * SOLVER_ERP2 * invDt;
                const float velErr = rest - relVel;
                r.rhs = velErr * r.jacInv;
                r.rhsPen = posErr * r.jacInv;
                r.lo = 0.f; r.hi = 1e10f;
            }
            r.friction = CARWORLD_FRICTION;
            // friction (one direction; velocity including external impulses, getVelocityInLocalPointNoDelta)
            CRow& f = fr[nr];
            {
                const V3 vel = linE + cross(angE, rel1);
                const float relVel = dot(cp.n, vel);
                V3 dir = vel - cp.n * relVel;
                const float latRel = dot(dir, dir);
                if (latRel > 1.1920929e-7f) dir = dir * (1.f / sqrtf(latRel));
                else { V3 q; planeSpaceBt(cp.n, dir, q); }
                f.n = dir;
                f.rxn = cross(rel1, dir);
                f.angComp = mul(Iw, f.rxn);
                const V3 vec = cross(f.angComp, rel1);
                const float denom0 = K.invMass + dot(dir, vec);
                f.jacInv = 1.f / (denom0 + 0.f);
                const float rv = dot(dir, linE) + dot(f.rxn, c.ang) + 0.f;
                f.rhs = 0.f + (0.f - rv) * f.jacInv;
                f.rhsPen = 0.f;
                f.applied = 0.f; f.appliedPush = 0.f;
                f.friction = CARWORLD_FRICTION;
                f.lo = -CARWORLD_FRICTION; f.hi = CARWORLD_FRICTION;
                f.contactIdx = nr;
            }
            nr++;
        }
    }
    V3 dLin = zero3(), dAng = zero3(), push = zero3(), turn = zero3();
    if (nr > 0) {
        for (int it = 0; it < SOLVER_ITERATIONS; it++) {
            bool any = false;
            for (int i = 0; i < nr; i++) any |= cRowSplit(rows[i], K.invMass, push, turn) != 0.f;
            if (!any) break;
        }
        for (int it = 0; it < SOLVER_ITERATIONS; it++) {
            for (int i = 0; i < nr; i++) cRowSolve(rows[i], false, K.invMass, dLin, dAng);
            for (int i = 0; i < nr; i++) {
                const float tot = rows[fr[i].contactIdx].applied;
                if (tot > 0.f) {
                    fr[i].lo = -(fr[i].friction * tot);
                    fr[i].hi = fr[i].friction * tot;
                    cRowSolve(fr[i], true, K.invMass, dLin, dAng);
                }
            }
        }
    }
    const V3 v = c.vel + dLin, w = c.ang + dAng;
    if (push.x != 0.f || push.y != 0.f || push.z != 0.f || turn.x != 0.f || turn.y != 0.f || turn.z != 0.f)
        integrateTransformBt(c.pos, c.rot, push, turn * SPLIT_TURN_ERP, dt, ANGULAR_MOTION_THRESHOLD);
    c.vel = v + extF;
    c.ang = w + extT;
    integrateTransformBt(c.pos, c.rot, c.vel, c.ang, dt, ANGULAR_MOTION_THRESHOLD);
}

} // namespace bsim
