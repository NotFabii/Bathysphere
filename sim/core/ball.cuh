// Bathysphere sim – ball (original code, written by Claude).
// Reproduced behaviour: RocketSim v2.2.1 ball + Bullet 3.24 sequential impulse solver as shipped in RocketSim
// (ball–world contacts are averaged into one contact, "m_isSpecial"). RocketSim: MIT, (c) Zealan;
// Bullet: zlib, (c) Erwin Coumans. The solver formulas (restitution curve, row solve with clamping) follow Bullet.
#pragma once
#include "contact.cuh"

namespace bsim {

struct BallState {
    V3 pos, vel, ang;      // BT, BT/s, rad/s
    V3 velCache;           // extra velocity, added at the end of the tick (Psyonix impulse)
    int sleeping;          // 1 = ISLAND_SLEEPING
    int bpCell, bpKey;     // btRSBroadphase (see physics.cuh)
    int bpSeq;             // counter of insertions into the cell lists (per sim)
};

constexpr float BALL_R_BT = BALL_RADIUS * UU_TO_BT;
constexpr float BALL_INV_MASS = 1.f / BALL_MASS_BT;
constexpr float BALL_INV_I = 1.f / (0.4f * BALL_MASS_BT * BALL_R_BT * BALL_R_BT);  // solid sphere 2/5 m r^2
// Source: Bullet manifold threshold = 0.02 * getAngularMotionDisc(); RocketSim (btCollisionShape.cpp,
// getBoundingSphere) sets radius = r + 0.08 BT, center = 0 for spheres -> disc = r + 0.08 (measured: 1.905 uu).
constexpr float BALL_CONTACT_THR = CONTACT_BREAKING_FRAC * (BALL_R_BT + 0.08f);

// Bullet btPlaneSpace1: two tangents to n
BSIM_HD void planeSpace(V3 n, V3& p, V3& q)
{
    if (fabsf(n.z) > 0.70710678f) {
        const float a = n.y * n.y + n.z * n.z, k = 1.f / sqrtf(a);
        p = {0.f, -n.z * k, n.y * k};
        q = {a * k, -n.x * p.z, n.x * p.y};
    } else {
        const float a = n.x * n.x + n.y * n.y, k = 1.f / sqrtf(a);
        p = {-n.y * k, n.x * k, 0.f};
        q = {-n.z * p.y, n.z * p.x, a * k};
    }
}

// One solver row (contact or friction) for one body vs. the static world
struct Row1 {
    V3 n, rxn, angComp;   // direction, r x n, I^-1 (r x n)
    float jacInv, rhs, applied, lo, hi;
};

BSIM_HD void rowSetup(Row1& row, V3 n, V3 rel, float invMass, float invI)
{
    row.n = n;
    row.rxn = cross(rel, n);
    row.angComp = row.rxn * invI;
    const float denom = invMass + dot(n, cross(row.angComp, rel));
    row.jacInv = 1.f / denom;
    row.applied = 0.f;
}

// one Gauss-Seidel solve of a row; dLin/dAng = accumulated velocity change
BSIM_HD void rowSolve(Row1& row, float invMass, V3& dLin, V3& dAng)
{
    float d = row.rhs;
    d -= (dot(row.n, dLin) + dot(row.rxn, dAng)) * row.jacInv;
    const float sum = row.applied + d;
    if (sum < row.lo) { d = row.lo - row.applied; row.applied = row.lo; }
    else if (sum > row.hi) { d = row.hi - row.applied; row.applied = row.hi; }
    else row.applied = sum;
    dLin += row.n * (invMass * d);
    dAng += row.angComp * d;
}

constexpr int BALL_MAX_ROWS = BALL_MANIFOLDS * MANIFOLD_POINTS + 1;

// Ball–world contact (RocketSim "m_isSpecial"): all manifold points are averaged into one contact
// (normal = sum/count, not normalized; lever arm = normal * -mean center–point distance). vExt = v + gravity impulse.
// Returns false if there is no contact. nAvg/distAvg for the push row.
BSIM_HD bool ballWorldRows(const BallState& b, const Manifold* man, V3 v, V3 vExt, V3 w, Row1& nr, Row1& fr, V3& nAvg, float& distAvg)
{
    int count = 0;
    V3 nSum = zero3();
    float dSum = 0.f;
    for (int m = 0; m < BALL_MANIFOLDS; m++) {
        if (man[m].obj < 0) continue;
        for (int i = 0; i < man[m].n; i++) {
            nSum += man[m].p[i].n;
            dSum += len(man[m].p[i].locA);
            count++;
        }
    }
    if (count == 0) return false;
    const float cnt = (float)count;
    const V3 n = nSum * (1.f / cnt);   // btVector3 operator/ multiplies by the reciprocal
    const float dist = dSum / cnt;
    nAvg = n; distAvg = dist;
    const V3 rel = n * -dist;
    rowSetup(nr, n, rel, BALL_INV_MASS, BALL_INV_I);
    // restitution from the velocity without external impulse
    const float relVel = dot(n, v + cross(w, rel));
    float rest = fabsf(relVel) < RESTITUTION_VEL_THRESH_BT ? 0.f : BALL_RESTITUTION * -relVel;
    if (rest <= 0.f) rest = 0.f;
    const float relVel2 = dot(n, vExt) + dot(nr.rxn, w);
    nr.rhs = (rest - relVel2) * nr.jacInv;
    nr.lo = 0.f; nr.hi = 1e10f;
    // friction direction from the tangential velocity (one direction, Bullet default)
    const V3 vel = vExt + cross(w, rel);
    const float rv = dot(n, vel);
    V3 lat = vel - n * rv;
    const float l2 = dot(lat, lat);
    if (l2 > 1.1920929e-7f) lat = lat * (1.f / sqrtf(l2));
    else { V3 q; planeSpace(n, lat, q); }
    rowSetup(fr, lat, rel, BALL_INV_MASS, BALL_INV_I);
    const float rvf = dot(lat, vExt) + dot(fr.rxn, w);
    fr.rhs = -rvf * fr.jacInv;
    return true;
}

// Split impulse (Bullet resolveSplitPenetrationImpulse): all original contact points (penetration -> push,
// otherwise rhs 0) followed by the averaged row (rhs 0), 10 Gauss-Seidel iterations, lower limit 0.
// Result: push and turn velocity.
BSIM_HD void ballPush(const BallState& b, const Manifold* man, bool haveAvg, V3 nAvg, float distAvg, V3& push, V3& turn)
{
    push = zero3(); turn = zero3();
    Row1 rows[BALL_MAX_ROWS];
    int nr = 0;
    bool anyPen = false;
    for (int m = 0; m < BALL_MANIFOLDS; m++) {
        if (man[m].obj < 0) continue;
        for (int i = 0; i < man[m].n; i++) {
            const MPoint& q = man[m].p[i];
            Row1& r = rows[nr++];
            rowSetup(r, q.n, q.locA, BALL_INV_MASS, BALL_INV_I);
            r.rhs = q.dist < 0.f ? (-q.dist * SOLVER_ERP2 / TICK_DT) * r.jacInv : 0.f;
            r.lo = 0.f; r.hi = 1e10f;
            if (q.dist < 0.f) anyPen = true;
        }
    }
    if (!anyPen) return;   // all rhs 0 -> Bullet stops after the first iteration without effect
    if (haveAvg) {
        Row1& r = rows[nr++];
        rowSetup(r, nAvg, nAvg * -distAvg, BALL_INV_MASS, BALL_INV_I);
        r.rhs = 0.f; r.lo = 0.f; r.hi = 1e10f;
    }
    for (int it = 0; it < SOLVER_ITERATIONS; it++)
        for (int i = 0; i < nr; i++) rowSolve(rows[i], BALL_INV_MASS, push, turn);
}

// Ball-arena contact solve kept noinline so open-air ball ticks reserve zero manifold/row stack.
BSIM_HD_NOINLINE void ballTickArenaContact(const ArenaView& A, BallState& b, V3 ext)
{
    const V3 vExt = b.vel + ext;
    V3 dLin = zero3(), dAng = zero3();
    Manifold man[BALL_MANIFOLDS];
    if (ballArenaContacts(A, man, b.pos, identity3(), BALL_R_BT, BALL_CONTACT_THR)) {
        Row1 nr, fr;
        V3 nAvg = zero3();
        float distAvg = 0.f;
        const bool have = ballWorldRows(b, man, b.vel, vExt, b.ang, nr, fr, nAvg, distAvg);
        if (have) {
            for (int it = 0; it < SOLVER_ITERATIONS; it++) {
                rowSolve(nr, BALL_INV_MASS, dLin, dAng);
                if (nr.applied > 0.f) {
                    fr.lo = -BALL_FRICTION * nr.applied;
                    fr.hi = BALL_FRICTION * nr.applied;
                    rowSolve(fr, BALL_INV_MASS, dLin, dAng);
                }
            }
        }
        V3 push, turn;
        ballPush(b, man, have, nAvg, distAvg, push, turn);
        (void)turn;
        b.vel = b.vel + dLin + ext;
        b.ang = b.ang + dAng;
        b.pos += push * TICK_DT;
        b.pos += b.vel * TICK_DT;
        return;
    }
    b.vel = vExt;
    b.pos += b.vel * TICK_DT;
}

// Zero-stack exact ball tick when ball is guaranteed inside the mesh-free interior (open air OR flat floor z=0).
// Mathematically identical to Bullet's 10-iteration solver on a single z=0 plane (normal and tangential rows decouple!).
BSIM_HD void ballTickSafeInterior(BallState& b)
{
    b.sleeping = isZero(b.vel) && isZero(b.ang) && (b.pos.z <= (BALL_REST_Z + 1.f) * UU_TO_BT);
    if (b.sleeping) return;
    b.vel *= powf(1.f - BALL_DRAG, TICK_DT);
    const V3 ext = v3(0.f, 0.f, GRAVITY_Z * UU_TO_BT * TICK_DT);
    const float dist = b.pos.z - BALL_R_BT;
    if (dist >= BALL_CONTACT_THR) {
        b.vel += ext;
        b.pos += b.vel * TICK_DT;
        return;
    }
    const V3 vExt = b.vel + ext;
    V3 dLin = zero3(), dAng = zero3();
    // Single floor contact: n = (0,0,1), rel = (0,0,-r) -> rxn = 0 -> decoupled normal & friction!
    float rest = fabsf(b.vel.z) < RESTITUTION_VEL_THRESH_BT ? 0.f : BALL_RESTITUTION * -b.vel.z;
    if (rest < 0.f) rest = 0.f;
    const float nrApplied = fmaxf(0.f, (rest - vExt.z) * BALL_MASS_BT);
    dLin.z = BALL_INV_MASS * nrApplied;
    if (nrApplied > 0.f) {
        const float r = BALL_R_BT;
        const float vx = vExt.x - b.ang.y * r;
        const float vy = vExt.y + b.ang.x * r;
        const float l2 = vx * vx + vy * vy;
        if (l2 > 1.1920929e-7f) {
            const float invL = 1.f / sqrtf(l2);
            const float lx = vx * invL, ly = vy * invL;
            const float denom = BALL_INV_MASS + r * r * BALL_INV_I;
            const float fMax = BALL_FRICTION * nrApplied;
            const float rvf = l2 * invL;
            float fi = -rvf / denom;
            if (fi < -fMax) fi = -fMax;
            else if (fi > fMax) fi = fMax;
            dLin.x = lx * (BALL_INV_MASS * fi);
            dLin.y = ly * (BALL_INV_MASS * fi);
            dAng.x = (r * ly) * (BALL_INV_I * fi);
            dAng.y = (-r * lx) * (BALL_INV_I * fi);
        }
    }
    const float pushZ = dist < 0.f ? (-dist * SOLVER_ERP2 / TICK_DT) : 0.f;
    b.vel = b.vel + dLin + ext;
    b.ang = b.ang + dAng;
    b.pos.z += pushZ * TICK_DT;
    b.pos += b.vel * TICK_DT;
}

// One ball tick without cars: zero-stack fast path in open air / flat floor, noinline contact solve near walls/corners.
BSIM_HD void ballTickAlone(const ArenaView& A, BallState& b)
{
    if (inBallSafe(A, b.pos)) {
        ballTickSafeInterior(b);
        return;
    }
    b.sleeping = isZero(b.vel) && isZero(b.ang) && (b.pos.z <= (BALL_REST_Z + 1.f) * UU_TO_BT);
    if (b.sleeping) return;
    b.vel *= powf(1.f - BALL_DRAG, TICK_DT);
    const V3 ext = v3(0.f, 0.f, GRAVITY_Z * UU_TO_BT * TICK_DT);
    ballTickArenaContact(A, b, ext);
}

// end of tick: velocity cache, clamping (RocketSim Ball::_FinishPhysicsTick)
BSIM_HD void ballFinish(BallState& b)
{
    if (!isZero(b.velCache)) { b.vel += b.velCache; b.velCache = zero3(); }
    const float vmax = BALL_MAX_SPEED * UU_TO_BT;
    if (len2(b.vel) > vmax * vmax) b.vel = normalized(b.vel) * vmax;
    if (len2(b.ang) > BALL_MAX_ANG_SPEED * BALL_MAX_ANG_SPEED) b.ang = normalized(b.ang) * BALL_MAX_ANG_SPEED;
}

BSIM_HD bool ballScored(const BallState& b) { return fabsf(b.pos.y) * BT_TO_UU > GOAL_THRESHOLD_Y + BALL_RADIUS; }

} // namespace bsim
