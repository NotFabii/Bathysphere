// Bathysphere sim – shared Bullet step for the ball and cars of one sim (original code, written by Claude).
//
// Modelled on: btDiscreteDynamicsWorld::internalSingleStepSimulation in RocketSim's version (Bullet 3.24, zlib,
// (c) Erwin Coumans; RocketSim MIT, (c) Zealan):
//  1. damping (ball only), contact search with the pose at the start of the tick,
//  2. btSequentialImpulseConstraintSolver: contact rows in manifold order, ball–world points "special"
//     (split impulse only; replaced by one averaged row at the end), one friction row per contact,
//     split-impulse iterations (rows with m_rhsPenetration == 0 are skipped), 10 velocity
//     iterations (first all contact rows with lower limit, then friction with limits from the contact impulse),
//  3. write-back (writebackVelocityAndTransform) and integration.
// Rows of independent bodies do not affect each other in Gauss-Seidel; therefore one shared pass over all
// islands is equivalent to Bullet's per-island pass (the early exit at residual 0 changes nothing either).
// The manifolds are ordered by island with Bullet's unstable quicksort, as in Bullet (see step (5) below).
#pragma once
#include "car_contact.cuh"
#include "car_boxbox.cuh"
#if defined(BSIM_PARITY_DBG) && !defined(__CUDA_ARCH__)
#include <cstdio>
inline int g_bsimDbg = 0;
#endif

namespace bsim {

struct PBody {
    V3 v, w, extF, extT;
    V3 pos;
    M3 Iw;
    float invMass;
    V3 dLin, dAng, push, turn;
};

// Compact contact row (n2 = -n1 when b >= 0; lo = 0, hi = 1e10 always)
struct PRow {
    int8_t a, b;                    // body index, b = -1 static
    uint8_t special;
    uint8_t pad_;
    V3 n1, rxn1, angA, rxn2, angB;
    float jacInv, rhs, rhsPen, applied, appliedPush, friction;
};

// Compact friction row (cIdx == row index, n2 = -n1, rhsPen = 0, lo/hi computed from row[i].applied)
struct FRow {
    int8_t a, b;
    int16_t pad_;
    V3 n1, rxn1, angA, rxn2, angB;
    float jacInv, rhs, applied, friction;
};

constexpr int PHYS_MAX_BODIES = 1 + 6;
constexpr float CARBALL_FRICTION = 2.0f;      // RLConst::CARBALL_COLLISION_FRICTION
constexpr float CARBALL_RESTITUTION = 0.0f;   // RLConst::CARBALL_COLLISION_RESTITUTION
constexpr float CARCAR_FRICTION = 0.09f;      // RLConst::CARCAR_COLLISION_FRICTION
constexpr float CARCAR_RESTITUTION = 0.1f;    // RLConst::CARCAR_COLLISION_RESTITUTION

template <int NC>
struct PSolverT {
    static constexpr int MAX_BODIES = 1 + NC;
    static constexpr int MAX_ROWS = (NC <= 2) ? 32 : ((NC <= 4) ? 56 : 84);
    PBody body[MAX_BODIES];
    PRow row[MAX_ROWS];
    FRow fr[MAX_ROWS];
    int nRows;
};

BSIM_HD float restitutionCurve(float relVel, float rest)
{
    return rest * -relVel;
}

// btSequentialImpulseConstraintSolver::setupContactConstraint + convertContactInner (one friction direction)
template <int NC>
BSIM_HD void pAddContact(PSolverT<NC>& S, int a, int b, V3 n, V3 rel1, V3 rel2, float dist, float friction, float restitution, bool special)
{
    if (S.nRows >= PSolverT<NC>::MAX_ROWS) return;
    const float invDt = 1.f / TICK_DT;
    PRow& r = S.row[S.nRows];
    const PBody& A = S.body[a];
    r.a = (int8_t)a; r.b = (int8_t)b; r.special = special ? 1 : 0;
    const V3 ta0 = cross(rel1, n);
    r.angA = mul(A.Iw, ta0);
    const V3 ta1 = cross(rel2, n);
    float denom1 = 0.f;
    if (b >= 0) {
        const PBody& B = S.body[b];
        r.angB = mul(B.Iw, -ta1);
        const V3 vec = cross(-r.angB, rel2);
        denom1 = B.invMass + dot(n, vec);
        r.rxn2 = -ta1;
    } else {
        r.angB = zero3(); r.rxn2 = zero3();
    }
    {
        const V3 vec = cross(r.angA, rel1);
        const float denom0 = A.invMass + dot(n, vec);
        r.jacInv = 1.f / (denom0 + denom1);
    }
    r.n1 = n; r.rxn1 = ta0;
    float rest;
    {
        const V3 vel1 = A.v + cross(A.w, rel1);
        const V3 vel2 = b >= 0 ? S.body[b].v + cross(S.body[b].w, rel2) : zero3();
        const float relVel = dot(n, vel1 - vel2);
        rest = restitutionCurve(relVel, restitution);
        if (rest <= 0.f) rest = 0.f;
    }
    r.applied = 0.f; r.appliedPush = 0.f;
    {
        const float pen = dist;
        const float v1 = dot(r.n1, A.v + A.extF) + dot(r.rxn1, A.w + A.extT);
        float v2 = 0.f;
        if (b >= 0) { const PBody& B = S.body[b]; v2 = dot(-n, B.v + B.extF) + dot(r.rxn2, B.w + B.extT); }
        const float relVel = v1 + v2;
        const float posErr = pen > 0.f ? 0.f : -pen * SOLVER_ERP2 * invDt;
        const float velErr = rest - relVel;
        r.rhs = velErr * r.jacInv;
        r.rhsPen = posErr * r.jacInv;
    }
    r.friction = friction;
    // Friction
    FRow& f = S.fr[S.nRows];
    {
        V3 velA = (A.v + A.extF) + cross(A.w + A.extT, rel1);
        V3 velB = zero3();
        if (b >= 0) { const PBody& B = S.body[b]; velB = (B.v + B.extF) + cross(B.w + B.extT, rel2); }
        const V3 vel = velA - velB;
        const float relVel = dot(n, vel);
        V3 dir = vel - n * relVel;
        const float lat = dot(dir, dir);
        if (lat > 1.1920929e-7f) dir = dir * (1.f / sqrtf(lat));
        else { V3 q; planeSpaceBt(n, dir, q); }
        f.a = (int8_t)a; f.b = (int8_t)b;
        f.n1 = dir;
        f.rxn1 = cross(rel1, dir);
        f.angA = mul(A.Iw, f.rxn1);
        float d1 = 0.f;
        if (b >= 0) {
            const PBody& B = S.body[b];
            f.rxn2 = cross(rel2, -dir);
            f.angB = mul(B.Iw, f.rxn2);
            const V3 vec = cross(-f.angB, rel2);
            d1 = B.invMass + dot(dir, vec);
        } else { f.rxn2 = zero3(); f.angB = zero3(); }
        const V3 vec = cross(f.angA, rel1);
        const float d0 = A.invMass + dot(dir, vec);
        f.jacInv = 1.f / (d0 + d1);
        float rv = dot(f.n1, A.v + A.extF) + dot(f.rxn1, A.w);
        if (b >= 0) { const PBody& B = S.body[b]; rv += dot(-dir, B.v + B.extF) + dot(f.rxn2, B.w); }
        f.rhs = -rv * f.jacInv;
        f.applied = 0.f;
        f.friction = friction;
    }
    S.nRows++;
}

// gResolveSingleConstraintRowLowerLimit_sse2 and gResolveSplitPenetrationImpulse_sse2
template <int NC>
BSIM_HD void pSolveContact(PSolverT<NC>& S, PRow& c, bool split)
{
    PBody& A = S.body[c.a];
    V3& lA = split ? A.push : A.dLin;
    V3& aA = split ? A.turn : A.dAng;
    const float app0 = split ? c.appliedPush : c.applied;
    float delta = split ? c.rhsPen : c.rhs;
    const float dv1 = dotS(c.n1, lA) + dotS(c.rxn1, aA);
    float dv2 = 0.f;
    if (c.b >= 0) {
        PBody& B = S.body[c.b];
        dv2 = dotS(-c.n1, split ? B.push : B.dLin) + dotS(c.rxn2, split ? B.turn : B.dAng);
    }
    delta = delta - dv1 * c.jacInv;
    delta = delta - dv2 * c.jacInv;
    const float sum = app0 + delta;
    float app;
    if (sum < 0.f) { delta = -app0; app = 0.f; }
    else app = sum;
    if (split) c.appliedPush = app; else c.applied = app;
    lA = lA + c.n1 * (A.invMass * delta);
    aA = aA + c.angA * delta;
    if (c.b >= 0) {
        PBody& B = S.body[c.b];
        V3& lB = split ? B.push : B.dLin;
        V3& aB = split ? B.turn : B.dAng;
        lB = lB - c.n1 * (B.invMass * delta);
        aB = aB + c.angB * delta;
    }
}

template <int NC>
BSIM_HD void pSolveFriction(PSolverT<NC>& S, FRow& f, float lo, float hi)
{
    PBody& A = S.body[f.a];
    const float app0 = f.applied;
    float delta = f.rhs;
    const float dv1 = dotS(f.n1, A.dLin) + dotS(f.rxn1, A.dAng);
    float dv2 = 0.f;
    if (f.b >= 0) {
        PBody& B = S.body[f.b];
        dv2 = dotS(-f.n1, B.dLin) + dotS(f.rxn2, B.dAng);
    }
    delta = delta - dv1 * f.jacInv;
    delta = delta - dv2 * f.jacInv;
    const float sum = app0 + delta;
    float app;
    if (sum < lo) { delta = lo - app0; app = lo; }
    else if (sum > hi) { delta = hi - app0; app = hi; }
    else app = sum;
    f.applied = app;
    A.dLin = A.dLin + f.n1 * (A.invMass * delta);
    A.dAng = A.dAng + f.angA * delta;
    if (f.b >= 0) {
        PBody& B = S.body[f.b];
        B.dLin = B.dLin - f.n1 * (B.invMass * delta);
        B.dAng = B.dAng + f.angB * delta;
    }
}

template <int NC>
BSIM_HD void pSolve(PSolverT<NC>& S)
{
    const int n = S.nRows;
    if (n == 0) return;
    bool anyPen = false;
    for (int i = 0; i < n; i++) if (S.row[i].rhsPen != 0.f) { anyPen = true; break; }
    if (anyPen) {
        for (int it = 0; it < SOLVER_ITERATIONS; it++)
            for (int i = 0; i < n; i++)
                if (S.row[i].rhsPen != 0.f) pSolveContact(S, S.row[i], true);
    }
    for (int it = 0; it < SOLVER_ITERATIONS; it++) {
        for (int i = 0; i < n; i++)
            if (!S.row[i].special) pSolveContact(S, S.row[i], false);
        for (int i = 0; i < n; i++) {
            const float tot = S.row[i].applied;
            if (tot > 0.f) {
                FRow& f = S.fr[i];
                const float lim = f.friction * tot;
                pSolveFriction(S, f, -lim, lim);
            }
        }
    }
}

// Car AABB (btCompoundShape::getAabb) for the broadphase, expanded by gContactBreakingThreshold
BSIM_HD void carAabb(const CarConst& K, V3 pos, const M3& rot, V3& mn, V3& mx, float extra = 0.02f)
{
    const V3 mn0 = K.hitboxOfs - K.halfExt, mx0 = K.hitboxOfs + K.halfExt;
    const V3 he = (mx0 - mn0) * 0.5f, lc = (mx0 + mn0) * 0.5f;
    const M3 aR = {v3(fabsf(rot.r0.x), fabsf(rot.r0.y), fabsf(rot.r0.z)), v3(fabsf(rot.r1.x), fabsf(rot.r1.y), fabsf(rot.r1.z)),
                   v3(fabsf(rot.r2.x), fabsf(rot.r2.y), fabsf(rot.r2.z))};
    const V3 c = mul(rot, lc) + pos, e = mul(aR, he);
    const V3 t = v3(extra, extra, extra);
    mn = c - e - t; mx = c + e + t;
}

// btBoxShape::getAabb via btTransformAabb (child box in world pose R, o)
BSIM_HD void boxAabb(const CarConst& K, const M3& R, V3 o, V3& mn, V3& mx)
{
    const V3 he = K.halfImpl + v3(K.margin, K.margin, K.margin);
    const M3 aR = {v3(fabsf(R.r0.x), fabsf(R.r0.y), fabsf(R.r0.z)), v3(fabsf(R.r1.x), fabsf(R.r1.y), fabsf(R.r1.z)),
                   v3(fabsf(R.r2.x), fabsf(R.r2.y), fabsf(R.r2.z))};
    const V3 e = mul(aR, he);
    mn = o - e; mx = o + e;
}

BSIM_HD bool aabbOverlap(V3 a0, V3 a1, V3 b0, V3 b1)
{
    return !(a0.x > b1.x || a1.x < b0.x || a0.y > b1.y || a1.y < b0.y || a0.z > b1.z || a1.z < b0.z);
}

// btSphereBoxCollisionAlgorithm::getSphereDistance (box = child of the car, sphere = ball)
BSIM_HD bool sphereBox(const CarConst& K, V3 boxOrig, const M3& rot, const M3& rotT, V3 c, float r, float maxD,
                     V3& pOnBox, V3& nOut, float& depth)
{
    const V3 h = K.halfImpl;
    const V3 rel = mul(rotT, c - boxOrig);
    V3 cp = rel;
    cp.x = fmaxf(-h.x, fminf(h.x, cp.x));
    cp.y = fmaxf(-h.y, fminf(h.y, cp.y));
    cp.z = fmaxf(-h.z, fminf(h.z, cp.z));
    const float inter = r + K.margin;
    const float contactDist = inter + maxD;
    V3 n = rel - cp;
    const float d2 = dot(n, n);
    if (d2 > contactDist * contactDist) return false;
    float dist;
    if (d2 <= 1.1920929e-7f) {
        float fd = h.x - rel.x, md = fd;
        cp.x = h.x; n = v3(1, 0, 0);
        fd = h.x + rel.x; if (fd < md) { md = fd; cp = rel; cp.x = -h.x; n = v3(-1, 0, 0); }
        fd = h.y - rel.y; if (fd < md) { md = fd; cp = rel; cp.y = h.y; n = v3(0, 1, 0); }
        fd = h.y + rel.y; if (fd < md) { md = fd; cp = rel; cp.y = -h.y; n = v3(0, -1, 0); }
        fd = h.z - rel.z; if (fd < md) { md = fd; cp = rel; cp.z = h.z; n = v3(0, 0, 1); }
        fd = h.z + rel.z; if (fd < md) { md = fd; cp = rel; cp.z = -h.z; n = v3(0, 0, -1); }
        dist = -md;
    } else {
        dist = sqrtf(d2);
        n = n * (1.f / dist);
    }
    const V3 pb = cp + n * K.margin;
    depth = dist - inter;
    pOnBox = mul(rot, pb) + boxOrig;
    nOut = mul(rot, n);
    return true;
}

// RocketSim Ball::_OnHit: extra impulse (Psyonix) into the ball's velocity cache
BSIM_HD void ballOnHit(BallState& b, CarState& c, int tick)
{
    c.ballTouchTick = tick;
    if (!(tick > c.extraImpulseTick + 1 || c.extraImpulseTick > tick)) return;
    c.extraImpulseTick = tick;
    const V3 fwd = col0(c.rot);
    const V3 relPos = b.pos * BT_TO_UU - c.pos * BT_TO_UU;
    const V3 relVel = b.vel * BT_TO_UU - c.vel0 * BT_TO_UU;
    float rl = ((relVel.x * relVel.x + relVel.y * relVel.y) + relVel.z * relVel.z) + 0.f;
    rl = rl > 0.f ? sqrtf(rl) : 0.f;
    const float relSpeed = fminf(rl, 4600.f);
    if (relSpeed > 0.f) {
        auto vlen = [](V3 v) { const float l2 = ((v.x * v.x + v.y * v.y) + v.z * v.z) + 0.f; return l2 > 0.f ? sqrtf(l2) : 0.f; };
        auto vnorm = [&](V3 v) { const float l = vlen(v); return l > 1.1920929e-7f * 1.1920929e-7f ? divc(v, l) : v3(0, 0, 0); };
        V3 hitDir = vnorm(relPos);
        hitDir.z *= 0.35f;
        hitDir = vnorm(hitDir);
        const float hd = ((hitDir.x * fwd.x + hitDir.y * fwd.y) + hitDir.z * fwd.z) + 0.f;
        const V3 adj = fwd * hd * (1.f - 0.65f);
        hitDir = vnorm(hitDir - adj);
        const float xs[5] = {0.f, 500.f, 1400.f, 2300.f, 4600.f}, ys[5] = {0.65f, 0.65f, 0.60f, 0.55f, 0.30f};
        const float f = curveOut(xs, ys, 5, relSpeed);   // real RL BALL_CAR_EXTRA_IMPULSE_FACTOR_CURVE
        const V3 added = (hitDir * relSpeed) * f * 1.f;
        b.velCache = b.velCache + added * UU_TO_BT;
    }
}


// RocketSim Arena::_BtCallback_OnCarCarCollision (both directions).
// RocketSim defaults: DemoMode NORMAL (demo only when supersonic), no team demos, bumpForceScale 1, cooldown 0.25 s.
BSIM_HD void carCarCallback(CarState* cars, int a, int b)
{
    auto vdot = [](V3 p, V3 q) { return ((p.x * q.x + p.y * q.y) + p.z * q.z) + 0.f; };
    auto vnorm = [&](V3 v) { const float l2 = vdot(v, v); const float l = l2 > 0.f ? sqrtf(l2) : 0.f;
                             return l > 1.1920929e-7f * 1.1920929e-7f ? divc(v, l) : v3(0, 0, 0); };
    for (int i = 0; i < 2; i++) {
        const int c1 = i ? b : a, c2 = i ? a : b;
        CarState& s1 = cars[c1];
        CarState& s2 = cars[c2];
        if (s1.isDemoed || s2.isDemoed) return;
        if (s1.bumpOther == c2 && s1.bumpCooldown > 0.f) continue;
        const V3 p1 = s1.pos * BT_TO_UU, p2 = s2.pos * BT_TO_UU, v1 = s1.vel0 * BT_TO_UU, v2 = s2.vel0 * BT_TO_UU;
        const V3 dp = p2 - p1;
        if (!(vdot(v1, dp) > 0.f)) continue;
        const V3 velDir = vnorm(v1), dirTo = vnorm(dp);
        const float towards = vdot(v1, dirTo), away = vdot(v2, velDir);
        if (!(towards > away)) continue;
        // Measured in the game (about 160 contacts, docs/accuracy.md): the victim has to be ahead of the attacker, further when it is
        // above or below, and the attacker has to move forwards. Where the bodies touch does not matter.
        const float up = vdot(col2(s1.rot), dp);
        if (!(vdot(col0(s1.rot), v1) > 0.f) || !(vdot(col0(s1.rot), dp) - (up > 0.f ? 0.2f * up : -up) > 40.f)) continue;
        bool isDemo = s1.isSupersonic != 0;
        if (isDemo) isDemo = s1.team != s2.team;
        if (isDemo) {
            s2.isDemoed = 1;
            s2.demoRespawnTimer = 3.f;               // DEMO_RESPAWN_TIME
        } else {
            const float xs[3] = {0.f, 1400.f, 2200.f};
            // Real Rocket League bump velocity curves evaluated at hitter speed |v1|
            const float bumpSpeed = sqrtf(vdot(v1, v1));
            const float yg[3] = {0.75f / 0.9f, 1000.f / 0.9f, 1375.f / 0.9f};
            const float ya[3] = {0.75f / 0.9f, 1250.f / 0.9f, 1750.f / 0.9f};
            const float yu[3] = {0.25f / 0.9f, 250.f / 0.9f, 375.f / 0.9f};
            const float base = curveOut(xs, s2.onGround ? yg : ya, 3, bumpSpeed);
            const V3 up = col2(s2.rot);
            const V3 imp = s2.onGround ? (velDir * base + up * curveOut(xs, yu, 3, bumpSpeed)) : (velDir * base);
            s2.velCache = s2.velCache + imp * UU_TO_BT;
        }
        s1.bumpOther = c2;
        s1.bumpCooldown = 0.25f + 0.5f / 120.f;   // blocked for 30 ticks after this one
    }
}

// New kickoff without new objects (RocketSim SetState): broadphase state is preserved
struct BpSave { int cell[7], key[7], seq; };
BSIM_HD void bpSave(BpSave& b, const BallState& ball, const CarState* cars, int nCars)
{
    b.cell[0] = ball.bpCell; b.key[0] = ball.bpKey; b.seq = ball.bpSeq;
    for (int c = 0; c < nCars; c++) { b.cell[1 + c] = cars[c].bpCell; b.key[1 + c] = cars[c].bpKey; }
}
BSIM_HD void bpRestore(const BpSave& b, BallState& ball, CarState* cars, int nCars)
{
    ball.bpCell = b.cell[0]; ball.bpKey = b.key[0]; ball.bpSeq = b.seq;
    for (int c = 0; c < nCars; c++) { cars[c].bpCell = b.cell[1 + c]; cars[c].bpKey = b.key[1 + c]; }
}

// btRSBroadphase::createProxy when the objects are created (RocketSim: ball at (0,0,radius), cars at the origin,
// shape AABB without threshold; ball before the cars). Later SetState calls do not touch the broadphase.
BSIM_HD void bpInitProxies(BallState& b, CarState* cars, int nCars)
{
    const float bE = BALL_R_BT + 0.08f;
    b.bpCell = bpCellIdx(v3(0.f, 0.f, BALL_R_BT) - v3(bE, bE, bE));
    b.bpKey = 0;
    b.bpSeq = 1 + nCars;
    CarConst K;
    carConstInit(K);
    for (int c = 0; c < nCars; c++) {
        V3 mn, mx;
        carAabb(K, zero3(), identity3(), mn, mx, 0.f);
        cars[c].bpCell = bpCellIdx(mn);
        cars[c].bpKey = 1 + c;
    }
}

// Contact points the game keeps for the next tick. Each set carries the tick that wrote it and only counts in the tick after,
// so nothing has to be cleared while a car touches nothing.
constexpr int MAX_CAR_PAIRS = 15;
struct ContactMemory {
    int arenaTick[6]; KeptSet arena[6];
    int pairTick[MAX_CAR_PAIRS], pairN[MAX_CAR_PAIRS]; KeptPoint pair[MAX_CAR_PAIRS][MANIFOLD_POINTS];
};

// Contacts between car bodies and the arena, searched on the spot. The GPU kernels search them in a stage of their own and
// pass an object with the same functions that reads the results (StoredHits).
template <int NC>
struct LocalHits {
    ContactMemory& mem;
    int tick;
    CarHit hit[NC][CAR_MAX_ROWS];
    int n[NC];
    BSIM_HD void find(const ArenaView& A, CarState* cars, const bool* skip, int nCars, const CarConst& K)
    {
        for (int c = 0; c < nCars; c++) {
            n[c] = 0;
            if (skip[c] || !carNearArena(A, cars[c].pos, cars[c].rot, K)) continue;
            bool touches; V3 normal;
            if (mem.arenaTick[c] != tick - 1) mem.arena[c].n = 0;
            mem.arenaTick[c] = tick;
            n[c] = carArenaHits(A, cars[c].pos, cars[c].rot, K, hit[c], touches, normal, (LocalTris*)nullptr, &mem.arena[c]);
            if (touches) { cars[c].worldContact = 1; cars[c].worldContactNormal = normal; }
        }
    }
    BSIM_HD int count(int c) const { return n[c]; }
    BSIM_HD int obj(int c, int j) const { return hit[c][j].obj; }
    BSIM_HD CarHit get(int c, int j) const { return hit[c][j]; }
    // points between two cars: number of kept ones, one of them, and the ones to keep
    BSIM_HD int pairCount(int pair) const { return mem.pairTick[pair] == tick - 1 ? mem.pairN[pair] : 0; }
    BSIM_HD KeptPoint pairPoint(int pair, int j) const { return mem.pair[pair][j]; }
    BSIM_HD void keepPair(int pair, const CPoint* p, int count)
    {
        mem.pairTick[pair] = tick; mem.pairN[pair] = count;
        for (int j = 0; j < count; j++) mem.pair[pair][j] = {p[j].locA, p[j].locB, p[j].n, 0};
    }
};

// Full multi-body Bullet contact step (noinline so the hot tick loop never reserves PSolver/CManifold/CCm stack!).
template <int NC, class Hits>
BSIM_HD_NOINLINE void physicsStepFullT(const ArenaView& A, BallState& ball, CarState* cars, int nCars, const CarConst& K, int tick, Hits& hits)
{
    constexpr int MAX_PAIRS = NC > 1 ? (NC * (NC - 1)) / 2 : 1;
    auto pairIdx = [](int lo, int hi) { return (hi * (hi - 1)) / 2 + lo; };
    const float dt = TICK_DT;
    PSolverT<NC> S;
    S.nRows = 0;
    bool dz[NC];
    for (int c = 0; c < nCars; c++) { dz[c] = cars[c].isDemoed != 0 || cars[c].justRespawned != 0; cars[c].justRespawned = 0; }
    // --- Ball: sleep state (only sleeps when resting on ground/kickoff, never in mid-air)
    const bool ballSleepAtStart = isZero(ball.vel) && isZero(ball.ang) && (ball.pos.z <= (BALL_REST_Z + 1.f) * UU_TO_BT);
    bool ballActive = !ballSleepAtStart;
    if (!ballSleepAtStart) ball.vel *= powf(1.f - BALL_DRAG, dt);
    PBody& Bb = S.body[0];
    Bb.v = ball.vel; Bb.w = ball.ang; Bb.pos = ball.pos;
    Bb.extF = ballSleepAtStart ? zero3() : v3(0.f, 0.f, GRAVITY_Z * UU_TO_BT * dt);
    Bb.extT = zero3();
    Bb.invMass = BALL_INV_MASS;
    Bb.Iw = {v3(BALL_INV_I, 0, 0), v3(0, BALL_INV_I, 0), v3(0, 0, BALL_INV_I)};
    Bb.dLin = Bb.dAng = Bb.push = Bb.turn = zero3();
    // --- Cars: bodies
    for (int c = 0; c < nCars; c++) {
        CarState& k = cars[c];
        PBody& B = S.body[1 + c];
        B.dLin = B.dAng = B.push = B.turn = zero3();
        if (dz[c]) continue;
        k.totalForce += K.gravityForce;
        B.Iw = invInertiaWorld(K, k.rot);
        B.invMass = K.invMass;
        B.v = k.vel; B.w = k.ang; B.pos = k.pos;
        B.extF = k.totalForce * K.invMass * dt;
        B.extT = vmulM(k.totalTorque, B.Iw) * dt;
    }
    BSIM_PMARK(3);   // bodies
    // ===== Collision detection =====
    const int nObj = 1 + nCars;
    V3 oMin[1 + NC], oMax[1 + NC];
    const float bE = BALL_R_BT + 0.08f;
    const V3 bEv = v3(bE, bE, bE), tv = v3(0.02f, 0.02f, 0.02f);
    {
        oMin[0] = ball.pos - bEv - tv; oMax[0] = ball.pos + bEv + tv;
        const V3 pp = ball.pos + ball.vel * dt;
        const V3 m2 = pp - bEv - tv, x2 = pp + bEv + tv;
        oMin[0] = v3(fminf(oMin[0].x, m2.x), fminf(oMin[0].y, m2.y), fminf(oMin[0].z, m2.z));
        oMax[0] = v3(fmaxf(oMax[0].x, x2.x), fmaxf(oMax[0].y, x2.y), fmaxf(oMax[0].z, x2.z));
    }
    for (int c = 0; c < nCars; c++) {
        const CarState& k = cars[c];
        V3 mn, mx;
        carAabb(K, k.pos, k.rot, mn, mx);
        V3 pp = k.pos; M3 pr = k.rot;
        integrateTransformBt(pp, pr, k.vel, k.ang, dt, ANGULAR_MOTION_THRESHOLD);
        V3 m2, x2;
        carAabb(K, pp, pr, m2, x2);
        oMin[1 + c] = v3(fminf(mn.x, m2.x), fminf(mn.y, m2.y), fminf(mn.z, m2.z));
        oMax[1 + c] = v3(fmaxf(mx.x, x2.x), fmaxf(mx.y, x2.y), fmaxf(mx.z, x2.z));
    }
    int* cellOf[1 + NC];
    int* keyOf[1 + NC];
    cellOf[0] = &ball.bpCell; keyOf[0] = &ball.bpKey;
    for (int c = 0; c < nCars; c++) { cellOf[1 + c] = &cars[c].bpCell; keyOf[1 + c] = &cars[c].bpKey; }
    for (int o = 0; o < nObj; o++) {
        const int nc = bpCellIdx(oMin[o]);
        if (nc != *cellOf[o]) { *cellOf[o] = nc; *keyOf[o] = ball.bpSeq++; }
    }
    struct BPair { int8_t a, b; };
    BPair prs[64];
    int np = 0;
    for (int P = 0; P < nObj; P++) {
        const int cp = *cellOf[P];
        for (uint32_t i = ldro(A.bpCellStart + cp), e = ldro(A.bpCellStart + cp + 1); i < e; i++) {
            const int st = ldro(A.bpCellStatics + i);
            if (np < 64 && aabbOverlap(oMin[P], oMax[P], A.staticAabb[2 * st], A.staticAabb[2 * st + 1])) prs[np++] = {(int8_t)P, (int8_t)(-1 - st)};
        }
        if (nObj < 2) continue;
        const int pi = cp / (BP_NY * BP_NZ), pj = (cp / BP_NZ) % BP_NY, pk = cp % BP_NZ;
        int qs[1 + NC], nq = 0;
        for (int Q = 0; Q < nObj; Q++) {
            if (Q == P) continue;
            const int cq = *cellOf[Q];
            const int qi = cq / (BP_NY * BP_NZ), qj = (cq / BP_NZ) % BP_NY, qk = cq % BP_NZ;
            if (abs(qi - pi) > 1 || abs(qj - pj) > 1 || abs(qk - pk) > 1) continue;
            int at = nq++;
            while (at > 0 && *keyOf[qs[at - 1]] > *keyOf[Q]) { qs[at] = qs[at - 1]; at--; }
            qs[at] = Q;
        }
        for (int t = 0; t < nq; t++) {
            const int Q = qs[t];
            if (!aabbOverlap(oMin[P], oMax[P], oMin[Q], oMax[Q])) continue;
            const int lo = P < Q ? P : Q, hi = P < Q ? Q : P;
            bool dup = false;
            for (int u = 0; u < np; u++) dup |= (prs[u].a == lo && prs[u].b == hi);
            if (!dup && np < 64) prs[np++] = {(int8_t)lo, (int8_t)hi};
        }
    }
    BSIM_PMARK(4);
    auto merges = [&](int o) { return o == 0 || !dz[o - 1]; };
    int uf[1 + NC];
    for (int o = 0; o < nObj; o++) uf[o] = o;
    auto ufFind = [&](int x) { while (x != uf[x]) { uf[x] = uf[uf[x]]; x = uf[x]; } return x; };
    for (int u = 0; u < np; u++) {
        if (prs[u].b < 0 || !merges(prs[u].a) || !merges(prs[u].b)) continue;
        const int i = ufFind(prs[u].a), j = ufFind(prs[u].b);
        if (i != j) uf[i] = j;
    }
    int tag[1 + NC];
    for (int o = 0; o < nObj; o++) tag[o] = ufFind(o);
    for (int c = 0; c < nCars; c++) if (!dz[c] && tag[1 + c] == tag[0]) ballActive = true;
    Manifold bman[BALL_MANIFOLDS];
    if (!ballSleepAtStart) ballArenaContacts(A, bman, ball.pos, identity3(), BALL_R_BT, BALL_CONTACT_THR);
    else for (int m = 0; m < BALL_MANIFOLDS; m++) { bman[m].obj = -1; bman[m].n = 0; }
    BSIM_PMARK(19);
    hits.find(A, cars, dz, nCars, K);
    BSIM_PMARK(5);
    struct CB { int n; V3 nrm, pA, pB; float d; } cb[NC];
    struct CCm { int n; CPoint p[MANIFOLD_POINTS]; } ccm[MAX_PAIRS];
    struct MRec { int8_t kind, a, b; int8_t isl; } recs[64];
    int nr = 0;
    const float cbThr = fminf(BALL_CONTACT_THR, K.contactThr);
    for (int u = 0; u < np; u++) {
        const int P = prs[u].a, Q = prs[u].b;
        if (Q < 0) {
            const int st = -1 - Q;
            if (P == 0) { if (!ballSleepAtStart && nr < 64) recs[nr++] = {0, 0, (int8_t)st, (int8_t)tag[0]}; }
            else if (!dz[P - 1] && nr < 64) recs[nr++] = {1, (int8_t)(P - 1), (int8_t)st, (int8_t)tag[P]};
            continue;
        }
        if (P == 0) {
            const int c = Q - 1;
            cb[c].n = 0;
            if (dz[c]) continue;
            CarState& k = cars[c];
            const V3 cOrig = mul(k.rot, K.hitboxOfs) + k.pos;
            V3 m0, x0;
            boxAabb(K, k.rot, cOrig, m0, x0);
            if (!aabbOverlap(m0, x0, ball.pos - bEv, ball.pos + bEv)) continue;
            if (nr < 64) recs[nr++] = {2, (int8_t)c, 0, (int8_t)tag[Q]};
            V3 pB, n; float d;
            const float md = K.margin + BALL_R_BT + cbThr;
            if (!gjkPair(gjkBox(K.halfImpl, K.margin), k.rot, cOrig, gjkSphere(BALL_R_BT), identity3(), ball.pos, md * md, n, pB, d)) continue;
            if (d > cbThr) continue;
            ballOnHit(ball, k, tick);
            const M3 rotT = transpose(k.rot);
            const V3 pA = pB + n * d;
            const V3 locA = mul(rotT, pA - k.pos), locB = pB - ball.pos;
            const V3 pA2 = mul(k.rot, locA) + k.pos, pB2 = locB + ball.pos;
            const float d2 = dot(pA2 - pB2, n);
            if (d2 > cbThr) continue;
            const V3 proj = pA2 - n * d2, diff = pB2 - proj;
            if (dot(diff, diff) > cbThr * cbThr) continue;
            cb[c].n = 1; cb[c].nrm = n; cb[c].pA = pA2; cb[c].pB = pB2; cb[c].d = d2;
            continue;
        }
        const int ca = P - 1, cbI = Q - 1;
        CCm& mm = ccm[pairIdx(ca, cbI)];
        mm.n = 0;
        if (dz[ca] || dz[cbI]) continue;
        if (nr < 64) recs[nr++] = {3, (int8_t)ca, (int8_t)cbI, (int8_t)tag[Q]};
        CarState& ka = cars[ca];
        CarState& kb = cars[cbI];
        const V3 oa = mul(ka.rot, K.hitboxOfs) + ka.pos, ob = mul(kb.rot, K.hitboxOfs) + kb.pos;
        V3 a0, a1, b0, b1, cb0, cb1;
        boxAabb(K, ka.rot, oa, a0, a1);
        carAabb(K, kb.pos, kb.rot, cb0, cb1, 0.f);
        if (!aabbOverlap(a0, a1, cb0, cb1)) continue;
        boxAabb(K, kb.rot, ob, b0, b1);
        if (!aabbOverlap(b0, b1, a0, a1)) continue;
        V3 nOnB[4], pOnB[4];
        float dep[4];
        const int npt = boxBoxContacts(kb.rot, ob, K.halfExt, ka.rot, oa, K.halfExt, 3.4e38f, nOnB, pOnB, dep);
        const float thr = K.contactThr;
        const M3 rbT = transpose(kb.rot), raT = transpose(ka.rot);
        auto refresh = [&]() {
            for (int q = mm.n - 1; q >= 0; q--) {
                CPoint& r = mm.p[q];
                r.pA = mul(kb.rot, r.locA) + kb.pos;
                r.pB = mul(ka.rot, r.locB) + ka.pos;
                r.dist = dot(r.pA - r.pB, r.n);
            }
            for (int q = mm.n - 1; q >= 0; q--) {
                const CPoint& r = mm.p[q];
                bool rem = r.dist > thr;
                if (!rem) { const V3 proj = r.pA - r.n * r.dist, diff = r.pB - proj; rem = dot(diff, diff) > thr * thr; }
                if (rem) { mm.p[q] = mm.p[mm.n - 1]; mm.n--; }
            }
        };
        {
            for (int e = hits.pairCount(pairIdx(ca, cbI)); mm.n < e; mm.n++) {
                const KeptPoint q = hits.pairPoint(pairIdx(ca, cbI), mm.n);
                CPoint& p = mm.p[mm.n]; p.locA = q.locA; p.locB = q.locB; p.n = q.n;
            }
            refresh();
        }
        for (int q = 0; q < npt; q++) {
            if (dep[q] > thr) continue;
            CPoint pt;
            const V3 pA = pOnB[q] + nOnB[q] * dep[q];
            pt.locA = mul(rbT, pA - kb.pos);
            pt.locB = mul(raT, pOnB[q] - ka.pos);
            pt.pA = pA; pt.pB = pOnB[q]; pt.n = nOnB[q]; pt.dist = dep[q];
            CManifold tmp;
            int idx = mm.n;
            float best = thr * thr; int same = -1;
            for (int z = 0; z < mm.n; z++) { const float l = len2(mm.p[z].locA - pt.locA); if (l < best) { best = l; same = z; } }
            if (same >= 0) idx = same;
            else if (idx == MANIFOLD_POINTS) {
                tmp.n = mm.n;
                for (int z = 0; z < MANIFOLD_POINTS; z++) tmp.p[z] = mm.p[z];
                idx = sortCachedPointsC(tmp, pt);
                if (idx < 0) idx = 0;
            } else mm.n++;
            mm.p[idx] = pt;
            carCarCallback(cars, cbI, ca);
        }
        refresh();
        if (mm.n) hits.keepPair(pairIdx(ca, cbI), mm.p, mm.n);
    }
    BSIM_PMARK(6);
    {
        int stk[2 * 64], sp = 0;
        if (nr > 1) { stk[sp++] = 0; stk[sp++] = nr - 1; }
        while (sp > 0) {
            const int hi = stk[--sp], lo = stk[--sp];
            int i = lo, j = hi;
            const int x = recs[(lo + hi) / 2].isl;
            do {
                while (recs[i].isl < x) i++;
                while (x < recs[j].isl) j--;
                if (i <= j) { const MRec t = recs[i]; recs[i] = recs[j]; recs[j] = t; i++; j--; }
            } while (i <= j);
            if (lo < j) { stk[sp++] = lo; stk[sp++] = j; }
            if (i < hi) { stk[sp++] = i; stk[sp++] = hi; }
        }
    }
    BSIM_PMARK(7);
    int nSpecial = 0;
    V3 nSum = zero3();
    float dSum = 0.f;
    for (int r = 0; r < nr; r++) {
        const MRec& m = recs[r];
        if (m.kind == 0) {
            for (int bi = 0; bi < BALL_MANIFOLDS; bi++) {
                if (bman[bi].obj != m.b) continue;
                for (int i = 0; i < bman[bi].n; i++) {
                    const MPoint& q = bman[bi].p[i];
                    const V3 rel1 = q.locA;
                    pAddContact(S, 0, -1, q.n, rel1, zero3(), q.dist, BALL_FRICTION, BALL_RESTITUTION, true);
                    nSpecial++;
                    nSum += q.n;
                    dSum += len(rel1);
                }
            }
        } else if (m.kind == 1) {
            const int c = m.a;
            for (int j = 0, e = hits.count(c); j < e; j++) {
                if (hits.obj(c, j) != m.b) continue;
                const CarHit h = hits.get(c, j);
                pAddContact(S, 1 + c, -1, h.n, h.rel, zero3(), h.dist, CARWORLD_FRICTION, CARWORLD_RESTITUTION, false);
            }
        } else if (m.kind == 2) {
            const int c = m.a;
            if (cb[c].n) pAddContact(S, 1 + c, 0, cb[c].nrm, cb[c].pA - cars[c].pos, cb[c].pB - ball.pos, cb[c].d, CARBALL_FRICTION, CARBALL_RESTITUTION, false);
        } else {
            const int ca = m.a, cbI = m.b;
            const CCm& mm = ccm[pairIdx(ca, cbI)];
            for (int q = 0; q < mm.n; q++)
                pAddContact(S, 1 + cbI, 1 + ca, mm.p[q].n, mm.p[q].pA - cars[cbI].pos, mm.p[q].pB - cars[ca].pos, mm.p[q].dist,
                            CARCAR_FRICTION, CARCAR_RESTITUTION, false);
        }
    }
    if (nSpecial > 0) {
        const float cnt = (float)nSpecial;
        const float dist = dSum / cnt;
        const V3 n = nSum * (1.f / cnt);
        pAddContact(S, 0, -1, n, n * -dist, zero3(), dist, BALL_FRICTION, BALL_RESTITUTION, false);
    }
    BSIM_PMARK(8);
    pSolve(S);
    BSIM_PMARK(9);
    if (ballActive) {
        PBody& B = S.body[0];
        const V3 v = B.v + B.dLin, w = B.w + B.dAng;
        if (!isZero(B.push) || !isZero(B.turn)) ball.pos = ball.pos + B.push * dt;
        ball.vel = v + B.extF;
        ball.ang = w + B.extT;
        ball.pos = ball.pos + ball.vel * dt;
    }
    ball.sleeping = !ballActive;
    for (int c = 0; c < nCars; c++) {
        CarState& k = cars[c];
        if (dz[c]) continue;
        PBody& B = S.body[1 + c];
        const V3 v = B.v + B.dLin, w = B.w + B.dAng;
        if (!isZero(B.push) || !isZero(B.turn))
            integrateTransformBt(k.pos, k.rot, B.push, B.turn * SPLIT_TURN_ERP, dt, ANGULAR_MOTION_THRESHOLD);
        k.vel = v + B.extF;
        k.ang = w + B.extT;
        integrateTransformBt(k.pos, k.rot, k.vel, k.ang, dt, ANGULAR_MOTION_THRESHOLD);
    }
    BSIM_PMARK(10);
}

// Fast-path wrapper: checks in registers whether ANY car can touch the arena, ball, or another car.
// In ~80% of ticks (cars driving on wheels / flying, ball free or bouncing alone), skips PSolver/CManifold/CCm completely!
template <int NC>
BSIM_HD void physicsStepT(const ArenaView& A, BallState& ball, CarState* cars, int nCars, const CarConst& K, int tick, ContactMemory& mem)
{
    bool needFull = false;
    const float cbR = K.boundingR + BALL_R_BT + 0.12f;
    const float cbR2 = cbR * cbR;
    const float ccR = 2.f * K.boundingR + 0.12f;
    const float ccR2 = ccR * ccR;
    for (int c = 0; c < nCars; c++) {
        const CarState& k = cars[c];
        if (k.isDemoed || k.justRespawned) continue;
        const V3 cOrig = mul(k.rot, K.hitboxOfs) + k.pos;
        // 1. Can car body touch arena?
        const bool inSafe = inBallSafe(A, cOrig);
        if (!inSafe) { needFull = true; break; }
        const float floorZ = fabsf(k.rot.r2.x) * K.halfExt.x + fabsf(k.rot.r2.y) * K.halfExt.y + fabsf(k.rot.r2.z) * K.halfExt.z;
        if ((cOrig.z - floorZ) < K.contactThr) { needFull = true; break; }
        // 2. Can car body touch ball?
        const V3 db = k.pos - ball.pos;
        if (dot(db, db) <= cbR2) { needFull = true; break; }
        // 3. Can car touch another car?
        for (int c2 = c + 1; c2 < nCars; c2++) {
            if (cars[c2].isDemoed || cars[c2].justRespawned) continue;
            const V3 dc = k.pos - cars[c2].pos;
            if (dot(dc, dc) <= ccR2) { needFull = true; break; }
        }
        if (needFull) break;
    }
    if (needFull) {
        LocalHits<NC> hits{mem, tick, {}, {}};
        physicsStepFullT<NC>(A, ball, cars, nCars, K, tick, hits);
        return;
    }
    // Zero-stack fast path: ball evolves alone, every active car integrates freely in registers!
    ballTickAlone(A, ball);
    for (int c = 0; c < nCars; c++) {
        if (cars[c].justRespawned) { cars[c].justRespawned = 0; continue; }
        carIntegrateFree(cars[c], K);
    }
}


} // namespace bsim
