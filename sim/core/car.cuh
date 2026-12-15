// Bathysphere sim – car: vehicle model, jump/flip/air control, boost, integration (phase 2).
//
// Origin: reproduction of the behaviour of RocketSim v2.2.1 (MIT, (c) Zealan) `Sim/Car/Car.cpp` and
// `Sim/btVehicleRL/btVehicleRL.cpp` as well as Bullet 3.24 (zlib, (c) Erwin Coumans) `btRigidBody`, `resolveSingleBilateral`,
// `resolveSingleCollision`, `btTriangleRaycastCallback`, `btStaticPlaneShape::processAllTriangles`. The formulas and
// their order of evaluation are followed closely (goal: bit-exact parity) -> the MIT/zlib licence notices apply to these
// parts. Original parts (Claude): data layout, arena query via the grid, split into functions for the kernel.
//
// Order of a tick as in RocketSim Arena::Step:
//   carPreTick (Car::_PreTickUpdate) -> Bullet step (gravity, contacts, solver, integration)
//   -> carPostTick (_PostTickUpdate) -> carFinish (_FinishPhysicsTick)
#pragma once
#include "arena.cuh"
#include "car_state.cuh"
#include "spawn.cuh"

namespace bsim {

// ---------------- Octane (RocketSim CarConfig.cpp, index 0) and RLConst ----------------
constexpr float OCT_HITBOX_X = 120.507f, OCT_HITBOX_Y = 86.6994f, OCT_HITBOX_Z = 38.6591f;
constexpr float OCT_HITBOX_OFS_X = 13.8757f, OCT_HITBOX_OFS_Z = 20.755f;
constexpr float OCT_FRONT_RAD = 12.50f, OCT_BACK_RAD = 15.00f;
constexpr float OCT_FRONT_SUS_REST = 38.755f, OCT_BACK_SUS_REST = 37.055f;
constexpr float OCT_FRONT_OFS_X = 51.25f, OCT_FRONT_OFS_Y = 25.90f, OCT_FRONT_OFS_Z = 20.755f;
constexpr float OCT_BACK_OFS_X = -33.75f, OCT_BACK_OFS_Y = 29.50f, OCT_BACK_OFS_Z = 20.755f;
constexpr float OCT_DODGE_DEADZONE = 0.5f;   // CarConfig::dodgeDeadzone (default)

constexpr float CAR_MAX_SPEED = 2300.f, CAR_MAX_ANG_SPEED = 5.5f;
constexpr float BOOST_MAX = 100.f, BOOST_USED_PER_SECOND = BOOST_MAX / 3, BOOST_MIN_TIME = 0.1f;
constexpr float BOOST_ACCEL_GROUND = 2975 / 3.f, BOOST_ACCEL_AIR = 3175 / 3.f;
constexpr float SUPERSONIC_START_SPEED = 2200.f, SUPERSONIC_MAINTAIN_MIN_SPEED = SUPERSONIC_START_SPEED - 100.f;
constexpr float SUPERSONIC_MAINTAIN_MAX_TIME = 1.f;
constexpr float POWERSLIDE_RISE_RATE = 5, POWERSLIDE_FALL_RATE = 2;
constexpr float THROTTLE_TORQUE_AMOUNT = CAR_MASS_BT * 400.f;
constexpr float BRAKE_TORQUE_AMOUNT = CAR_MASS_BT * (14.25f + (1.f / 3.f));
constexpr float STOPPING_FORWARD_VEL = 25.f, COASTING_BRAKE_FACTOR = 0.15f;
constexpr float BRAKING_NO_THROTTLE_SPEED_THRESH = 0.01f, THROTTLE_DEADZONE = 0.001f;
constexpr float THROTTLE_AIR_ACCEL = 200 / 3.f;
constexpr float JUMP_ACCEL = 4375.f / 3.f, JUMP_IMMEDIATE_FORCE = 875.f / 3.f;
constexpr float JUMP_MIN_TIME = 0.025f, JUMP_RESET_TIME_PAD = (1 / 40.f), JUMP_MAX_TIME = 0.2f;
constexpr float JUMP_PRE_MIN_ACCEL_SCALE = 0.62f;   // Car.cpp _UpdateJump
constexpr float DOUBLEJUMP_MAX_DELAY = 1.25f;
constexpr float FLIP_Z_DAMP_120 = 0.35f, FLIP_Z_DAMP_START = 0.15f, FLIP_Z_DAMP_END = 0.21f;
constexpr float FLIP_TORQUE_TIME = 0.65f, FLIP_PITCHLOCK_EXTRA_TIME = 0.3f;
constexpr float FLIP_INITIAL_VEL_SCALE = 500.f, FLIP_TORQUE_X = 260.f, FLIP_TORQUE_Y = 224.f;
constexpr float FLIP_FORWARD_IMPULSE_MAX_SPEED_SCALE = 1.f, FLIP_SIDE_IMPULSE_MAX_SPEED_SCALE = 1.9f;
constexpr float FLIP_BACKWARD_IMPULSE_MAX_SPEED_SCALE = 2.5f, FLIP_BACKWARD_IMPULSE_SCALE_X = 16.f / 15.f;
constexpr float CAR_TORQUE_SCALE = 2 * 3.14159265358979323846 / (1 << 16) * 1000;
constexpr float CAR_AUTOFLIP_IMPULSE = 200, CAR_AUTOFLIP_TORQUE = 50, CAR_AUTOFLIP_TIME = 0.4f;
constexpr float CAR_AUTOFLIP_NORMZ_THRESH = 0.70710678118654752440, CAR_AUTOFLIP_ROLL_THRESH = 2.8f;
constexpr float CAR_AUTOROLL_FORCE = 100, CAR_AUTOROLL_TORQUE = 80;
constexpr float AIR_TORQUE_X = 130, AIR_TORQUE_Y = 95, AIR_TORQUE_Z = 400;   // CAR_AIR_CONTROL_TORQUE
constexpr float AIR_DAMP_X = 30, AIR_DAMP_Y = 20, AIR_DAMP_Z = 50;           // CAR_AIR_CONTROL_DAMPING
// RLConst::BTVehicle
constexpr float SUSPENSION_FORCE_SCALE_FRONT = 36.f - (1.f / 4.f);
constexpr float SUSPENSION_FORCE_SCALE_BACK = 54.f + (1.f / 4.f) + (1.5f / 100.f);
constexpr float SUSPENSION_STIFFNESS = 500.f, WHEELS_DAMPING_COMPRESSION = 25.f, WHEELS_DAMPING_RELAXATION = 40.f;
constexpr float MAX_SUSPENSION_TRAVEL = 12.f, SUSPENSION_SUBTRACTION = 0.05f;
constexpr float ROLLING_FRICTION_SCALE_MAGIC = 113.73963f;   // btVehicleRL.cpp
constexpr float BT_ERP = 0.2f;                               // btContactSolverInfo::m_erp (default)

// ---------------- Curves (RLConst LinearPieceCurve, GetOutput as in Math.cpp) ----------------
BSIM_HD float curveOut(const float* xs, const float* ys, int n, float in)
{
    if (in <= xs[0]) return ys[0];
    for (int i = 1; i < n; i++)
        if (xs[i] > in) {
            const float range = xs[i] - xs[i - 1];
            const float diff = ys[i] - ys[i - 1];
            const float f = (in - xs[i - 1]) / range;
            return ys[i - 1] + diff * f;
        }
    return ys[n - 1];
}
BSIM_HD float steerAngleCurve(float v)
{
    const float xs[6] = {0, 500, 1000, 1500, 1750, 3000};
    const float ys[6] = {0.53356f, 0.31930f, 0.18203f, 0.10570f, 0.08507f, 0.03454f};
    return curveOut(xs, ys, 6, v);
}
BSIM_HD float powerslideSteerCurve(float v)
{
    const float xs[2] = {0, 2500}, ys[2] = {0.39235f, 0.12610f};
    return curveOut(xs, ys, 2, v);
}
BSIM_HD float driveTorqueCurve(float v)
{
    const float xs[3] = {0, 1400, 1410}, ys[3] = {1.0f, 0.1f, 0.0f};
    return curveOut(xs, ys, 3, v);
}
BSIM_HD float nonStickyCurve(float v)
{
    const float xs[3] = {0, 0.7075f, 1}, ys[3] = {0.1f, 0.5f, 1.0f};
    return curveOut(xs, ys, 3, v);
}
BSIM_HD float latFrictionCurve(float v)
{
    const float xs[2] = {0, 1}, ys[2] = {1.0f, 0.2f};
    return curveOut(xs, ys, 2, v);
}
BSIM_HD float handbrakeLongCurve(float v)
{
    const float xs[2] = {0, 1}, ys[2] = {0.5f, 0.9f};
    return curveOut(xs, ys, 2, v);
}
// LONG_FRICTION_CURVE is empty -> 1; HANDBRAKE_LAT_FRICTION_FACTOR_CURVE has one point -> 0.1

// ---------------- Derived constants (Bullet computation path, computed once per call) ----------------
struct CarConst {
    V3 halfExt;          // box half-extents incl. margin (BT)
    V3 halfImpl;         // m_implicitShapeDimensions (without margin, BT)
    float margin;        // btBoxShape::setSafeMargin -> 0.1 * smallest half-extent
    V3 hitboxOfs;        // BT
    V3 invInertiaLocal;
    float invMass, mass; // 1/180, 1/(1/180)
    V3 gravityForce;     // btRigidBody::m_gravity
    V3 wheelCS[4];       // ray start in the car frame (BT)
    float restLen[4], radius[4], forceScale[4];
    float travel;        // suspension travel (BT), (MAX_SUSPENSION_TRAVEL*UU_TO_BT*100)/100
    float contactThr;    // manifold threshold 0.02 * getAngularMotionDisc() of the compound shape
};

BSIM_HD void carConstInit(CarConst& k)
{
    // btBoxShape((hitboxSize * UU_TO_BT) / 2): inner half-extents = he - 0.04 (initial margin), then setSafeMargin sets
    // the margin to 0.1 * smallest half-extent WITHOUT updating the inner half-extents (in RocketSim's Bullet
    // btBoxShape::setMargin does not take effect here). Measured in RocketSim: margin 1.93296 uu, outer 60.18646/43.28265/19.26250 uu.
    const V3 he = divc(v3(OCT_HITBOX_X * UU_TO_BT, OCT_HITBOX_Y * UU_TO_BT, OCT_HITBOX_Z * UU_TO_BT), 2.f);
    const float m0 = 0.04f;
    const V3 impl = he - v3(m0, m0, m0);
    const float minDim = minf(minf(he.x, he.y), he.z);   // halfExtents[minAxis()]
    const float safe = 0.1f * minDim;
    k.margin = safe < m0 ? safe : m0;
    k.halfImpl = impl;
    k.halfExt = impl + v3(k.margin, k.margin, k.margin);
    k.hitboxOfs = v3(OCT_HITBOX_OFS_X * UU_TO_BT, 0.f * UU_TO_BT, OCT_HITBOX_OFS_Z * UU_TO_BT);
    {   // btCompoundShape(margin 0) with one child: local AABB = offset +- half-extents incl. margin (btTransformAabb);
        // getBoundingSphere: radius = half the AABB diagonal, centre = AABB centre; disc = radius + |centre|.
        const V3 mn = k.hitboxOfs - k.halfExt, mx = k.hitboxOfs + k.halfExt;
        const V3 he = (mx - mn) * 0.5f, ce = (mx + mn) * 0.5f;
        const V3 amin = ce - he, amax = ce + he;
        const float radius = len(amax - amin) * 0.5f;
        const V3 center = (amin + amax) * 0.5f;
        k.contactThr = (radius + len(center)) * CONTACT_BREAKING_FRAC;
    }
    // btBoxShape::calculateLocalInertia
    const float lx = 2.f * k.halfExt.x, ly = 2.f * k.halfExt.y, lz = 2.f * k.halfExt.z;
    const V3 inertia = v3(CAR_MASS_BT / 12.f * (ly * ly + lz * lz), CAR_MASS_BT / 12.f * (lx * lx + lz * lz),
                          CAR_MASS_BT / 12.f * (lx * lx + ly * ly));
    k.invInertiaLocal = v3(1.f / inertia.x, 1.f / inertia.y, 1.f / inertia.z);
    k.invMass = 1.f / CAR_MASS_BT;
    k.mass = 1.f / k.invMass;
    k.gravityForce = v3(0.f, 0.f, GRAVITY_Z * UU_TO_BT) * (1.f / k.invMass);   // setGravity: acc * (1/invMass)
    k.travel = ((MAX_SUSPENSION_TRAVEL * UU_TO_BT) * 100) / 100;
    for (int i = 0; i < 4; i++) {
        const bool front = i < 2, left = (i % 2) != 0;
        V3 o = front ? v3(OCT_FRONT_OFS_X, OCT_FRONT_OFS_Y, OCT_FRONT_OFS_Z) : v3(OCT_BACK_OFS_X, OCT_BACK_OFS_Y, OCT_BACK_OFS_Z);
        if (left) o.y *= -1;
        k.wheelCS[i] = o * UU_TO_BT;
        k.restLen[i] = ((front ? OCT_FRONT_SUS_REST : OCT_BACK_SUS_REST) - MAX_SUSPENSION_TRAVEL) * UU_TO_BT;
        k.radius[i] = (front ? OCT_FRONT_RAD : OCT_BACK_RAD) * UU_TO_BT;
        k.forceScale[i] = front ? SUSPENSION_FORCE_SCALE_FRONT : SUSPENSION_FORCE_SCALE_BACK;
    }
}

// btRigidBody::updateInertiaTensor: basis.scaled(invI) * basis^T
BSIM_HD M3 invInertiaWorld(const CarConst& k, const M3& rot) { return mm(scaledCols(rot, k.invInertiaLocal), transpose(rot)); }

// ---------------- btRigidBody helpers (Bullet, same order as there) ----------------
BSIM_HD void applyCentralImpulse(CarState& c, const CarConst& k, V3 imp) { c.vel += imp * k.invMass; }
BSIM_HD void applyImpulse(CarState& c, const CarConst& k, const M3& Iw, V3 imp, V3 rel)
{
    c.vel += imp * k.invMass;
    c.ang += mul(Iw, cross(rel, imp));
}
BSIM_HD V3 velAt(const CarState& c, V3 rel) { return c.vel + cross(c.ang, rel); }

// ---------------- Wheel ray against the arena ----------------
// btTriangleRaycastCallback::processTriangle (Bullet, followed closely; flags 0: back faces count, normal flipped)
BSIM_HD bool rayTri(V3 from, V3 to, V3 v0, V3 v1, V3 v2, float& hitFrac, V3& nOut)
{
    const V3 v10 = v1 - v0, v20 = v2 - v0;
    V3 tn = cross(v10, v20);
    const float dist = dot(v0, tn);
    float da = dot(tn, from); da -= dist;
    float db = dot(tn, to); db -= dist;
    if (da * db >= 0.f) return false;
    const float proj = da - db;
    const float distance = da / proj;
    if (!(distance < hitFrac)) return false;
    float tol = len2(tn);
    tol *= -0.0001f;
    const float s = 1.f - distance;
    const V3 point = v3(s * from.x + distance * to.x, s * from.y + distance * to.y, s * from.z + distance * to.z);
    const V3 v0p = v0 - point, v1p = v1 - point;
    if (dot(cross(v0p, v1p), tn) < tol) return false;
    const V3 v2p = v2 - point;
    if (dot(cross(v1p, v2p), tn) < tol) return false;
    if (dot(cross(v2p, v0p), tn) < tol) return false;
    tn = btNormalize(tn);
    nOut = da <= 0.f ? -tn : tn;
    hitFrac = distance;
    return true;
}

BSIM_HD void planeSpaceBt(V3 n, V3& p, V3& q)   // btPlaneSpace1
{
    if (fabsf(n.z) > 0.70710678f) {
        const float a = n.y * n.y + n.z * n.z, kk = 1.f / sqrtf(a);
        p = {0.f, -n.z * kk, n.y * kk};
        q = {a * kk, -n.x * p.z, n.x * p.y};
    } else {
        const float a = n.x * n.x + n.y * n.y, kk = 1.f / sqrtf(a);
        p = {-n.y * kk, n.x * kk, 0.f};
        q = {-n.z * p.y, n.z * p.x, a * kk};
    }
}

// Ray against a RocketSim plane (btStaticPlaneShape, constant 0, object origin org): Bullet generates two
// triangles around the ray AABB (processAllTriangles) and tests them like mesh triangles.
BSIM_HD bool rayPlane(V3 fromW, V3 toW, V3 n, V3 org, float& hitFrac, V3& nOut)
{
    const V3 from = fromW - org, to = toW - org;
    const V3 mn = v3(minf(from.x, to.x), minf(from.y, to.y), minf(from.z, to.z));
    const V3 mx = v3(maxf(from.x, to.x), maxf(from.y, to.y), maxf(from.z, to.z));
    const V3 he = (mx - mn) * 0.5f;
    const float r = sqrtf(len2(he));
    const V3 ctr = (mx + mn) * 0.5f;
    V3 t0, t1;
    planeSpaceBt(n, t0, t1);
    const V3 pc = ctr - (dot(n, ctr) - 0.f) * n;
    bool hit = false;
    {
        const V3 a = pc + t0 * r + t1 * r, b = pc + t0 * r - t1 * r, c = pc - t0 * r - t1 * r;
        hit |= rayTri(from, to, a, b, c, hitFrac, nOut);
    }
    {
        const V3 a = pc - t0 * r - t1 * r, b = pc - t0 * r + t1 * r, c = pc + t0 * r + t1 * r;
        hit |= rayTri(from, to, a, b, c, hitFrac, nOut);
    }
    return hit;
}

// btCollisionWorld::rayTest + ClosestRayResultCallback against the static world (meshes via the grid, 4 planes).
// Returns fraction, hit point (interpolation as in Bullet) and normal (castRay normalizes again).
BSIM_HD bool rayWorld(const ArenaView& A, V3 from, V3 to, float& frac, V3& point, V3& normal)
{
    float hf = 1.f;
    V3 n = zero3();
    bool hit = false;
    uint32_t b, e;
    // Wheel grid: all triangles within ray reach, ascending like the car grid -> same hits, same order
    cellRange(A.wheelGrid, from, b, e);
    for (uint32_t i = b; i < e; i++) {
        const TriData t = loadTri(A.tris + ldro(A.wheelGrid.cellTris + i));
        hit |= rayTri(from, to, t.a, t.b, t.c, hf, n);
    }
    const float H = ARENA_HEIGHT * UU_TO_BT, X = ARENA_EXTENT_X * UU_TO_BT;
    // Planes: Bullet's triangles lie exactly in the plane (normal component 0), so da*db < 0 holds exactly when the
    // endpoints (relative to the plane origin, as in rayPlane) lie strictly on different sides. Otherwise no hit
    // and no change to hf/n -> skipping is exact.
    auto crosses = [](float f, float t) { return (f < 0.f && t > 0.f) || (f > 0.f && t < 0.f); };
    if (crosses(from.z, to.z)) hit |= rayPlane(from, to, v3(0, 0, 1), v3(0, 0, 0), hf, n);
    if (crosses(from.z - H, to.z - H)) hit |= rayPlane(from, to, v3(0, 0, -1), v3(0, 0, H), hf, n);
    if (crosses(from.x - -X, to.x - -X)) hit |= rayPlane(from, to, v3(1, 0, 0), v3(-X, 0, H / 2), hf, n);
    if (crosses(from.x - X, to.x - X)) hit |= rayPlane(from, to, v3(-1, 0, 0), v3(X, 0, H / 2), hf, n);
    if (!hit) return false;
    frac = hf;
    const float s = 1.f - hf;
    point = v3(s * from.x + hf * to.x, s * from.y + hf * to.y, s * from.z + hf * to.z);
    normal = btNormalize(n);
    return true;
}

// ---------------- Wheel data of one tick (btWheelInfoRL, not persistent) ----------------
struct WheelTick {
    V3 hardPoint, contactPoint, contactNormal;
    M3 basis;              // wheel basis (steering of the previous tick)
    float suspLen, relVel, clippedInv;
    V3 impulse;
    int inContact;
};

// btVehicleRL::updateWheelTransform + rayCast for one wheel
// updateWheelTransform: wheel basis. Depends only on the car basis and steering angle -> computed once for the front
// wheels (steering angle) and once for the rear wheels (0); same inputs, same computation as per wheel.
BSIM_HD M3 wheelBasis(const M3& R, float steer)
{
    const V3 wdir = mul(R, v3(0, 0, -1)), axle = mul(R, v3(0, -1, 0));
    const V3 up = -wdir, right = axle;
    V3 fwd = cross(up, right);
    fwd = btNormalize(fwd);
    const M3 steerM = quatToMatBt(quatAxisAngleBt(up, steer));
    // basis2: column 1 (right) = -right, column 2 (up) = up, column 0 (forward) = fwd
    const M3 b2 = fromCols(fwd, -right, up);
    return mm(steerM, b2);
}

BSIM_HD void wheelRay(const ArenaView& A, const CarState& c, const CarConst& k, int i, float erpDt, WheelTick& w,
                    float& extraPushback, const M3& Iw, const M3& basis)
{
    const M3& R = c.rot;
    // updateWheelTransformsWS: basis * (0,0,-1), basis * (0,-1,0)
    const V3 wdir = mul(R, v3(0, 0, -1));
    w.hardPoint = mul(R, k.wheelCS[i]) + c.pos;
    w.basis = basis;
    const float rest = k.restLen[i], travel = k.travel, rad = k.radius[i];
    const float rayLen = rest + travel + rad - SUSPENSION_SUBTRACTION;
    const V3 source = w.hardPoint, target = source + wdir * rayLen;
    float frac;
    V3 hp, hn;
    w.inContact = 0;
    if (rayWorld(A, source, target, frac, hp, hn)) {
        w.contactPoint = hp;
        w.contactNormal = hn;
        w.inContact = 1;
        const V3 upV = col2(R);   // getUpVector
        const float trace = dot(w.hardPoint - w.contactPoint, upV);
        float sl = trace - rad;
        const float lo = rest - travel, hi = rest + travel;
        sl = sl < lo ? lo : (hi < sl ? hi : sl);   // std::clamp
        w.suspLen = sl;
        const float denom = dot(w.contactNormal, upV);
        const V3 relpos = w.contactPoint - c.pos;
        const V3 vAt = velAt(c, relpos);
        const float projVel = dot(w.contactNormal, vAt);
        if (denom > 0.1f) {
            const float inv = 1.f / denom;
            w.relVel = projVel * inv;
            w.clippedInv = inv;
        } else {
            w.relVel = 0.f;
            w.clippedInv = 10.f;
        }
        // Static object: m_extraPushback (resolveSingleCollision, without applying it)
        const float thresh = (rest + rad) - SUSPENSION_SUBTRACTION;
        if (trace < thresh) {
            const float distance = trace - thresh;
            const V3 rel1 = hp - c.pos;
            const V3 vel = velAt(c, rel1) - zero3();
            const float relv = dot(hn, vel);
            const float restitution = 0.f * -relv;
            const float posErr = BT_ERP * -distance / erpDt;
            const float velErr = -(1.0f + restitution) * relv;
            const V3 c0 = cross(rel1, hn);
            const V3 vec = cross(vmulM(c0, Iw), rel1);
            const float denom0 = k.invMass + dot(hn, vec);
            const float jacInv = 1.f / (denom0 + 0.f);
            const float penImp = posErr * jacInv, velImp = velErr * jacInv;
            float ni = penImp + velImp;
            ni = 0.f > ni ? 0.f : ni;
            extraPushback = ni / 4;
        }
    } else {
        w.suspLen = rest + travel;
        w.relVel = 0.f;
        w.contactNormal = -wdir;
        w.clippedInv = 1.f;
        extraPushback = 0.f;
        w.contactPoint = target;
    }
}

// btVehicleRL::calcFrictionImpulses for one wheel (uses latFriction/longFriction/engine/brake of the previous tick)
BSIM_HD void wheelFriction(const CarState& c, const CarConst& k, int i, WheelTick& w)
{
    w.impulse = zero3();
    if (!w.inContact) return;
    const float frictionScale = k.mass / 3;
    V3 axleDir = col1(w.basis);
    const V3 n = w.contactNormal;
    const float proj = dot(axleDir, n);
    axleDir -= n * proj;
    axleDir = safeNormalized(axleDir);
    const V3 fwdDir = safeNormalized(cross(n, axleDir));
    // resolveSingleBilateral (ground static)
    float sideImpulse = 0.f;
    if (!(len2(axleDir) > 1.1f)) {
        const V3 rel1 = w.contactPoint - c.pos;
        const V3 vel = velAt(c, rel1) - zero3();
        const V3 aJ = mulT(c.rot, cross(rel1, axleDir));   // world2A = basis^T
        const V3 m0 = k.invInertiaLocal * aJ;
        const float adiag = k.invMass + dot(m0, aJ) + 0.f + 0.f;
        const float jinv = 1.f / adiag;
        const float relv = dot(axleDir, vel);
        sideImpulse = -0.2f * relv * jinv;
    }
    float rolling;
    if (c.engineForce == 0.f) {
        if (c.brake != 0.f) {
            const V3 rel = w.contactPoint - c.pos;
            const V3 cv = velAt(c, rel) - zero3();
            const float relVel = dot(cv, fwdDir);
            const float v = -relVel * ROLLING_FRICTION_SCALE_MAGIC;
            const float t = v > -c.brake ? v : -c.brake;
            rolling = t < c.brake ? t : c.brake;
        } else {
            rolling = 0.f;
        }
    } else {
        rolling = -c.engineForce / frictionScale;
    }
    const V3 total = (fwdDir * rolling * c.longFriction[i]) + (axleDir * sideImpulse * c.latFriction[i]);
    w.impulse = total * frictionScale;
}

// ---------------- Car::_PreTickUpdate ----------------
// erpDt: btContactSolverInfo::m_timeStep as of the previous tick (RocketSim: 1/60 before the very first step
// of an arena, afterwards the tick time).
BSIM_HD void carPreTick(const ArenaView& A, CarState& c, const Controls& ctl, const CarConst& k, float erpDt)
{
    const float dt = TICK_DT;
    c.totalForce = zero3();
    c.totalTorque = zero3();
    if (c.isDemoed) {   // Car::_PreTickUpdate: respawn timer, after that PreTick continues normally in the same tick
        c.demoRespawnTimer = fmaxf(c.demoRespawnTimer - dt, 0.f);
        if (c.demoRespawnTimer == 0.f) carRespawn(c);
        if (c.isDemoed) return;
    }
    const M3 Iw = invInertiaWorld(k, c.rot);
    const V3 fwd = col0(c.rot), right = col1(c.rot), up = col2(c.rot);   // _internalState.rotMat == basis

    // updateVehicleFirst: wheel transforms, rays, friction impulses
    WheelTick w[4];
    BSIM_PMARK(14);   // carPreTick: preamble
    {
        const M3 bF = wheelBasis(c.rot, c.steerAngle), bR = wheelBasis(c.rot, 0.f);
        for (int i = 0; i < 4; i++) wheelRay(A, c, k, i, erpDt, w[i], c.extraPushback[i], Iw, i < 2 ? bF : bR);
    }
    BSIM_PMARK(15);   // wheel rays
    for (int i = 0; i < 4; i++) wheelFriction(c, k, i, w[i]);
    BSIM_PMARK(16);   // wheel friction

    const bool jumpPressed = ctl.jump && !c.lastJump;
    int nContact = 0;
    c.wheelContacts = 0;
    for (int i = 0; i < 4; i++) { nContact += w[i].inContact; c.wheelContacts |= w[i].inContact << i; }
    c.onGround = nContact >= 3;
    const float fwdSpeedUU = dot(c.vel, fwd) * BT_TO_UU;

    // ---- _UpdateWheels ----
    {
        const float absFwd = fabsf(fwdSpeedUU);
        const bool wheelsWorld = nContact > 0;   // all hits are static (phase 2)
        if (ctl.handbrake) c.handbrakeVal += POWERSLIDE_RISE_RATE * dt;
        else c.handbrakeVal -= POWERSLIDE_FALL_RATE * dt;
        { const float t = c.handbrakeVal > 0 ? c.handbrakeVal : 0; c.handbrakeVal = t < 1 ? t : 1; }

        float realThrottle = ctl.throttle, realBrake = 0.f;
        if (ctl.boost && c.boost > 0) realThrottle = 1;
        {
            float driveSpeedScale = driveTorqueCurve(absFwd);
            float engineThrottle = realThrottle;
            if (!ctl.handbrake) {
                const float absThrottle = fabsf(realThrottle);
                if (absThrottle >= THROTTLE_DEADZONE) {
                    const int sT = (realThrottle > 0) - (realThrottle < 0), sV = (fwdSpeedUU > 0) - (fwdSpeedUU < 0);
                    if (absFwd > STOPPING_FORWARD_VEL && sT != sV) {
                        realBrake = 1;
                        if (absFwd > BRAKING_NO_THROTTLE_SPEED_THRESH) engineThrottle = 0;
                    }
                } else {
                    engineThrottle = 0;
                    realBrake = (absFwd < STOPPING_FORWARD_VEL) ? 1 : COASTING_BRAKE_FACTOR;
                }
            }
            if (nContact < 3) driveSpeedScale /= 4;
            c.engineForce = engineThrottle * (THROTTLE_TORQUE_AMOUNT * UU_TO_BT) * driveSpeedScale;
            c.brake = realBrake * (BRAKE_TORQUE_AMOUNT * UU_TO_BT);
        }
        {
            float steerAngle = steerAngleCurve(absFwd);
            if (c.handbrakeVal != 0.f)
                steerAngle += (powerslideSteerCurve(absFwd) - steerAngle) * c.handbrakeVal;
            steerAngle *= ctl.steer;
            c.steerAngle = steerAngle;
        }
        for (int i = 0; i < 4; i++) {
            if (!w[i].inContact) continue;
            const V3 latDir = col1(w[i].basis);
            const V3 longDir = cross(latDir, w[i].contactNormal);
            float in = 0;
            const V3 wheelDelta = w[i].hardPoint - c.pos;
            const V3 cv = (cross(c.ang, wheelDelta) + c.vel) * BT_TO_UU;
            const float base = fabsf(dot(cv, latDir));
            if (base > 5) in = base / (fabsf(dot(cv, longDir)) + base);
            float lat = latFrictionCurve(in), lon = 1.f;   // LONG_FRICTION_CURVE empty -> 1
            if (c.handbrakeVal != 0.f) {
                const float h = c.handbrakeVal;
                lat *= (0.1f - 1) * h + 1;
                lon *= (handbrakeLongCurve(in) - 1) * h + 1;
            } else {
                lon = 1;
            }
            if (!(realThrottle != 0)) {
                const float ns = nonStickyCurve(w[i].contactNormal.z);
                lat *= ns;
                lon *= ns;
            }
            c.latFriction[i] = lat;
            c.longFriction[i] = lon;
        }
        if (wheelsWorld) {   // getUpwardsDirFromWheelContacts
            V3 sum = zero3();
            for (int i = 0; i < 4; i++) if (w[i].inContact) sum += w[i].contactNormal;
            const V3 upDir = isZero(sum) ? up : safeNormalized(sum);
            const bool fullStick = (realThrottle != 0) || (absFwd > STOPPING_FORWARD_VEL);
            float scale = 0.5f;
            if (fullStick) scale += 1 - fabsf(upDir.z);
            c.totalForce += upDir * scale * (GRAVITY_Z * UU_TO_BT) * CAR_MASS_BT;
        }
    }

    // ---- _UpdateAirTorque (fewer than 3 wheels) ----
    if (nContact < 3) {
        const bool updateAirControl = nContact == 0;
        const V3 dPitch = -right, dYaw = up, dRoll = -fwd;
        bool doAir = false;
        if (c.isFlipping) c.isFlipping = c.hasFlipped && c.flipTime < FLIP_TORQUE_TIME;
        if (c.isFlipping) {
            V3 rel = c.flipRelTorque;
            if (!isZero(c.flipRelTorque)) {
                float pitchScale = 1;
                if (rel.y != 0 && ctl.pitch != 0) {
                    const int s1 = (rel.y > 0) - (rel.y < 0), s2 = (ctl.pitch > 0) - (ctl.pitch < 0);
                    if (s1 == s2) {
                        pitchScale = 1 - minf(fabsf(ctl.pitch), 1);
                        doAir = true;
                    }
                }
                rel.y *= pitchScale;
                const V3 dodge = rel * v3(FLIP_TORQUE_X, FLIP_TORQUE_Y, 0);
                c.totalTorque += mul(mm(inverse(Iw), c.rot), dodge);
            } else {
                doAir = true;
            }
        } else {
            doAir = true;
        }
        doAir = doAir && !c.isAutoFlipping;
        doAir = doAir && updateAirControl;
        if (doAir) {
            float pts = 1;
            V3 torque;
            if (ctl.pitch != 0 || ctl.yaw != 0 || ctl.roll != 0) {
                if (c.isFlipping) pts = 0;
                else if (c.hasFlipped) { if (c.flipTime < FLIP_TORQUE_TIME + FLIP_PITCHLOCK_EXTRA_TIME) pts = 0; }
                torque = (dPitch * ctl.pitch * pts * AIR_TORQUE_X) + (dYaw * ctl.yaw * AIR_TORQUE_Y) + (dRoll * ctl.roll * AIR_TORQUE_Z);
            } else {
                torque = zero3();
            }
            const float dp = dot(dPitch, c.ang) * AIR_DAMP_X * (1 - fabsf(ctl.pitch * pts));
            const float dy = dot(dYaw, c.ang) * AIR_DAMP_Y * (1 - fabsf(ctl.yaw));
            const float dr = dot(dRoll, c.ang) * AIR_DAMP_Z;
            const V3 damping = (dYaw * dy) + (dPitch * dp) + (dRoll * dr);
            c.totalTorque += mul(inverse(Iw), torque - damping) * CAR_TORQUE_SCALE;
        }
        if (ctl.throttle != 0) c.totalForce += fwd * ctl.throttle * THROTTLE_AIR_ACCEL * UU_TO_BT * CAR_MASS_BT;
    } else {
        c.isFlipping = 0;
    }

    // ---- _UpdateJump ----
    if (c.onGround && !c.isJumping) {
        if (c.hasJumped && c.jumpTime < JUMP_MIN_TIME + JUMP_RESET_TIME_PAD) {
        } else {
            c.hasJumped = 0;
            c.jumpTime = 0;
        }
    }
    if (c.isJumping) {
        c.isJumping = (c.jumpTime < JUMP_MIN_TIME || (ctl.jump && c.jumpTime < JUMP_MAX_TIME)) ? 1 : 0;
    } else if (c.onGround && jumpPressed) {
        c.isJumping = 1;
        c.jumpTime = 0;
        applyCentralImpulse(c, k, up * JUMP_IMMEDIATE_FORCE * UU_TO_BT * CAR_MASS_BT);
    }
    if (c.isJumping) {
        c.hasJumped = 1;
        V3 f = up * JUMP_ACCEL;
        if (c.jumpTime < JUMP_MIN_TIME) f *= JUMP_PRE_MIN_ACCEL_SCALE;
        c.totalForce += f * UU_TO_BT * CAR_MASS_BT;
    }
    if (c.isJumping || c.hasJumped) c.jumpTime += dt;

    // ---- _UpdateAutoFlip ---- (world contact from the previous tick; box contacts follow)
    if (jumpPressed && c.worldContact && c.worldContactNormal.z > CAR_AUTOFLIP_NORMZ_THRESH) {
        // Angle::FromRotMat -> getEulerYPR: roll = atan2(m[2].y, m[2].z), sign flipped
        float roll = atan2f(c.rot.r2.y, c.rot.r2.z);
        const float pitch = asinf(-c.rot.r2.x);
        if (fabsf(pitch) == 1.5707963267948966f) roll += roll > 0 ? -3.14159265358979f : 3.14159265358979f;
        roll *= -1;
        const float absRoll = fabsf(roll);
        if (absRoll > CAR_AUTOFLIP_ROLL_THRESH) {
            c.autoFlipTimer = (float)(CAR_AUTOFLIP_TIME * ((double)absRoll / 3.14159265358979323846));   // M_PI double
            c.autoFlipTorqueScale = (roll > 0) ? 1.f : -1.f;
            c.isAutoFlipping = 1;
            applyCentralImpulse(c, k, -up * CAR_AUTOFLIP_IMPULSE * UU_TO_BT * CAR_MASS_BT);
        }
    }
    if (c.isAutoFlipping) {
        if (c.autoFlipTimer <= 0) { c.isAutoFlipping = 0; c.autoFlipTimer = 0; }
        else {
            c.ang += fwd * CAR_AUTOFLIP_TORQUE * c.autoFlipTorqueScale * dt;
            c.autoFlipTimer -= dt;
        }
    }

    // ---- _UpdateDoubleJumpOrFlip ----
    {
        const float tickTimeScale = dt / (1 / 120.f);
        if (c.onGround) {
            c.hasDoubleJumped = 0; c.hasFlipped = 0; c.airTime = 0; c.airTimeSinceJump = 0; c.flipTime = 0;
        } else {
            c.airTime += dt;
            if (c.hasJumped && !c.isJumping) c.airTimeSinceJump += dt;
            else c.airTimeSinceJump = 0;
            if (jumpPressed && c.airTimeSinceJump < DOUBLEJUMP_MAX_DELAY) {
                const float inMag = fabsf(ctl.yaw) + fabsf(ctl.pitch) + fabsf(ctl.roll);
                const bool isFlipInput = inMag >= OCT_DODGE_DEADZONE;
                bool canUse = !c.hasDoubleJumped && !c.hasFlipped;
                if (c.isAutoFlipping) canUse = false;
                if (canUse) {
                    if (isFlipInput) {
                        c.flipTime = 0; c.hasFlipped = 1; c.isFlipping = 1;
                        const float fwdRatio = fabsf(fwdSpeedUU) / CAR_MAX_SPEED;
                        V3 dd = v3(-ctl.pitch, ctl.yaw + ctl.roll, 0);
                        if (fabsf(ctl.yaw + ctl.roll) < 0.1f && fabsf(ctl.pitch) < 0.1f) dd = zero3();
                        else dd = safeNormalized(dd);
                        c.flipRelTorque = v3(-dd.y / tickTimeScale, dd.x / tickTimeScale, 0);
                        if (fabsf(dd.x) < 0.1f) dd.x = 0;
                        if (fabsf(dd.y) < 0.1f) dd.y = 0;
                        if (!(len2(dd) < 1.1920929e-7f * 1.1920929e-7f)) {
                            bool back;
                            if (fabsf(fwdSpeedUU) < 100.0f) back = dd.x < 0.0f;
                            else back = (dd.x >= 0.0f) != (fwdSpeedUU >= 0.0f);
                            V3 iv = dd * FLIP_INITIAL_VEL_SCALE;
                            const float msx = back ? FLIP_BACKWARD_IMPULSE_MAX_SPEED_SCALE : FLIP_FORWARD_IMPULSE_MAX_SPEED_SCALE;
                            iv.x *= ((msx - 1) * fwdRatio) + 1.f;
                            iv.y *= ((FLIP_SIDE_IMPULSE_MAX_SPEED_SCALE - 1) * fwdRatio) + 1.f;
                            if (back) iv.x *= FLIP_BACKWARD_IMPULSE_SCALE_X;
                            // Vec::To2D().Normalized(): length via x*x+y*y+0+0, component-wise division
                            const V3 f2 = v3(fwd.x, fwd.y, 0.f);
                            const float l2 = ((f2.x * f2.x + f2.y * f2.y) + 0.f) + 0.f;
                            const float l = l2 > 0 ? sqrtf(l2) : 0.f;
                            const V3 fd = l > 1.1920929e-7f * 1.1920929e-7f ? divc(f2, l) : zero3();
                            const V3 rd = v3(-fd.y, fd.x, 0.f);
                            const V3 dv = fd * iv.x + rd * iv.y;
                            applyCentralImpulse(c, k, dv * UU_TO_BT * CAR_MASS_BT);
                        }
                    } else {
                        applyCentralImpulse(c, k, up * JUMP_IMMEDIATE_FORCE * UU_TO_BT * CAR_MASS_BT);
                        c.hasDoubleJumped = 1;
                    }
                }
            }
        }
        if (c.isFlipping) {
            c.flipTime += dt;
            if (c.flipTime <= FLIP_TORQUE_TIME)
                if (c.flipTime >= FLIP_Z_DAMP_START && (c.vel.z < 0 || c.flipTime < FLIP_Z_DAMP_END))
                    c.vel.z *= powf(1 - FLIP_Z_DAMP_120, tickTimeScale);
        } else if (c.hasFlipped) {
            c.flipTime += dt;
        }
    }

    // ---- _UpdateAutoRoll ----
    if (ctl.throttle != 0 && ((nContact > 0 && nContact < 4) || c.worldContact)) {
        V3 gUp;
        if (nContact > 0) {
            V3 sum = zero3();
            for (int i = 0; i < 4; i++) if (w[i].inContact) sum += w[i].contactNormal;
            gUp = isZero(sum) ? up : safeNormalized(sum);
        } else {
            gUp = c.worldContactNormal;
        }
        const V3 gDown = -gUp;
        const V3 crossRight = cross(gUp, fwd), crossFwd = cross(gDown, crossRight);
        const float rtf = 1 - clampf(dot(right, crossRight), 0, 1);
        const float ftf = 1 - clampf(dot(fwd, crossFwd), 0, 1);
        const V3 tdr = fwd * (dot(right, gUp) >= 0 ? -1.f : 1.f);
        const V3 tdf = right * (dot(fwd, gUp) >= 0 ? 1.f : -1.f);
        const V3 tr = tdr * rtf, tf = tdf * ftf;
        c.totalForce += gDown * CAR_AUTOROLL_FORCE * UU_TO_BT * CAR_MASS_BT;
        c.totalTorque += mul(inverse(Iw), tf + tr) * CAR_AUTOROLL_TORQUE;
    }
    c.worldContact = 0;

    BSIM_PMARK(17);   // wheels/jump/flip/AutoRoll
    // ---- updateVehicleSecond: suspension, then friction impulses ----
    float suspForce[4];
    for (int i = 0; i < 4; i++) {
        if (w[i].inContact) {
            const float f = (k.restLen[i] - w[i].suspLen) * SUSPENSION_STIFFNESS * w[i].clippedInv;
            const float dv = (w[i].relVel < 0) ? WHEELS_DAMPING_COMPRESSION : WHEELS_DAMPING_RELAXATION;
            float sf = f - (dv * w[i].relVel);
            sf *= k.forceScale[i];
            if (sf < 0) sf = 0;
            suspForce[i] = sf;
        } else {
            suspForce[i] = 0;
        }
    }
    for (int i = 0; i < 4; i++) {
        if (suspForce[i] != 0) {
            const V3 off = w[i].contactPoint - c.pos;
            const float base = (suspForce[i] * dt) + c.extraPushback[i];
            applyImpulse(c, k, Iw, w[i].contactNormal * base, off);
        }
    }
    for (int i = 0; i < 4; i++) {
        if (!isZero(w[i].impulse)) {
            const V3 off = w[i].contactPoint - c.pos;
            const float cu = dot(up, off);
            const V3 rel = off - up * cu;
            applyImpulse(c, k, Iw, w[i].impulse * dt, rel);
        }
    }

    BSIM_PMARK(18);   // suspension + friction impulses
    // ---- _UpdateBoost ----
    {
        const bool hasBoost = c.boost > 0;
        if (hasBoost) {
            if (c.isBoosting) c.isBoosting = (ctl.boost || c.boostingTime < BOOST_MIN_TIME) ? 1 : 0;
            else if (ctl.boost) c.isBoosting = 1;
        } else {
            c.isBoosting = 0;
        }
        if (c.isBoosting) c.boostingTime += dt;
        else c.boostingTime = 0;
        if (c.isBoosting) {
            const float nb = c.boost - BOOST_USED_PER_SECOND * dt;
            c.boost = nb > 0 ? nb : 0;
            c.totalForce += (c.onGround ? BOOST_ACCEL_GROUND : BOOST_ACCEL_AIR) * UU_TO_BT * fwd * CAR_MASS_BT;
            c.timeSinceBoosted = 0;
        } else {
            c.timeSinceBoosted += dt;
        }
        c.boost = c.boost < BOOST_MAX ? c.boost : BOOST_MAX;
    }
}

// ---------------- Bullet step for one car without contacts (phase 2a) ----------------
// stepSimulation: applyGravity (force is added last), predictUnconstraintMotion (damping 0 -> exactly 1),
// solver: external impulses F*invM*dt or (T * Iw)*dt; writeBack v + ext; integrateTransforms.
BSIM_HD void carIntegrateFree(CarState& c, const CarConst& k)
{
    if (c.isDemoed) return;
    const float dt = TICK_DT;
    c.totalForce += k.gravityForce;
    const M3 Iw = invInertiaWorld(k, c.rot);
    const V3 extF = c.totalForce * k.invMass * dt;
    const V3 extT = vmulM(c.totalTorque, Iw) * dt;
    c.vel = c.vel + extF;
    c.ang = c.ang + extT;
    integrateTransformBt(c.pos, c.rot, c.vel, c.ang, dt, ANGULAR_MOTION_THRESHOLD);
}

// ---------------- Car::_PostTickUpdate + _FinishPhysicsTick ----------------
BSIM_HD void carPostTick(CarState& c, const Controls& ctl)
{
    if (c.isDemoed) return;
    const float dt = TICK_DT;
    const V3 vUU = c.vel * BT_TO_UU;
    const float s2 = len2(vUU);
    if (c.isSupersonic && c.supersonicTime < SUPERSONIC_MAINTAIN_MAX_TIME)
        c.isSupersonic = s2 >= SUPERSONIC_MAINTAIN_MIN_SPEED * SUPERSONIC_MAINTAIN_MIN_SPEED;
    else
        c.isSupersonic = s2 >= SUPERSONIC_START_SPEED * SUPERSONIC_START_SPEED;
    if (c.isSupersonic) c.supersonicTime += dt;
    else c.supersonicTime = 0;
    if (c.bumpCooldown > 0) { const float t = c.bumpCooldown - dt; c.bumpCooldown = t > 0 ? t : 0; }
    c.lastJump = ctl.jump;
}

BSIM_HD void carFinish(CarState& c)
{
    if (c.isDemoed) return;
    if (!isZero(c.velCache)) { c.vel += c.velCache; c.velCache = zero3(); }
    const float vmax = CAR_MAX_SPEED * UU_TO_BT;
    if (len2(c.vel) > vmax * vmax) c.vel = btNormalize(c.vel) * vmax;
    if (len2(c.ang) > CAR_MAX_ANG_SPEED * CAR_MAX_ANG_SPEED) c.ang = btNormalize(c.ang) * CAR_MAX_ANG_SPEED;
}

} // namespace bsim
