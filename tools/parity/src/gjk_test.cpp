// Bathysphere – parity test for car_gjk.cuh (gjkPair / gjkBoxTri) against Bullet's real btGjkPairDetector
// (RocketSim's Bullet 3.24, btVoronoiSimplexSolver + btGjkEpaPenetrationDepthSolver).
// Compares the return value (addContactPoint yes/no) and normalOnB, pointOnB, distance bit for bit.
// Additionally car_boxbox.cuh (boxBoxContacts) against btBoxBoxDetector (all addContactPoint calls in order).
// Usage: gjk_test.exe [cases per class] [seed]
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "../libsrc/bullet3-3.24/BulletCollision/CollisionDispatch/btBoxBoxDetector.h"
#include "../libsrc/bullet3-3.24/BulletCollision/CollisionShapes/btBoxShape.h"
#include "../libsrc/bullet3-3.24/BulletCollision/CollisionShapes/btCompoundShape.h"
#include "../libsrc/bullet3-3.24/BulletCollision/CollisionShapes/btSphereShape.h"
#include "../libsrc/bullet3-3.24/BulletCollision/CollisionShapes/btTriangleShape.h"
#include "../libsrc/bullet3-3.24/BulletCollision/NarrowPhaseCollision/btGjkEpaPenetrationDepthSolver.h"
#include "../libsrc/bullet3-3.24/BulletCollision/NarrowPhaseCollision/btGjkPairDetector.h"
#include "../libsrc/bullet3-3.24/BulletCollision/NarrowPhaseCollision/btVoronoiSimplexSolver.h"

#include "core/car_boxbox.cuh"
#include "core/car_gjk.cuh"

using bsim::M3;
using bsim::V3;

namespace {

// RocketSim CarConfig.cpp HITBOX_SIZES (uu)
const float HITBOX[6][3] = {
    {120.507f, 86.6994f, 38.6591f}, {130.427f, 85.7799f, 33.8f}, {131.32f, 87.1704f, 31.8944f},
    {133.992f, 83.021f, 32.8f},     {129.519f, 84.6879f, 36.6591f}, {123.22f, 79.2103f, 44.1591f},
};
const float UU_TO_BT = 0.02f;
const float BALL_R = 91.25f * UU_TO_BT;   // BALL_RADIUS_SOCCAR (uu) * UU_TO_BT

struct Rec : btDiscreteCollisionDetectorInterface::Result {
    int calls = 0;
    btVector3 n, p;
    float d = 0.f;
    void setShapeIdentifiersA(int, int) override {}
    void setShapeIdentifiersB(int, int) override {}
    void addContactPoint(const btVector3& nn, const btVector3& pp, btScalar dd) override
    {
        if (calls == 0) { n = nn; p = pp; d = dd; }
        calls++;
    }
};

struct RecAll : btDiscreteCollisionDetectorInterface::Result {
    int calls = 0;
    btVector3 n[16], p[16];
    float d[16];
    void setShapeIdentifiersA(int, int) override {}
    void setShapeIdentifiersB(int, int) override {}
    void addContactPoint(const btVector3& nn, const btVector3& pp, btScalar dd) override
    {
        if (calls < 16) { n[calls] = nn; p[calls] = pp; d[calls] = dd; }
        calls++;
    }
};

V3 toV(const btVector3& v) { return {v.x(), v.y(), v.z()}; }
btVector3 toB(V3 v) { return btVector3(v.x, v.y, v.z); }
M3 toM(const btMatrix3x3& m) { return {toV(m[0]), toV(m[1]), toV(m[2])}; }
uint32_t bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
bool same(float a, float b) { return bits(a) == bits(b); }
bool sameV(V3 a, btVector3 b) { return same(a.x, b.x()) && same(a.y, b.y()) && same(a.z, b.z()); }

struct Stats {
    std::string name;
    long n = 0, bothFalse = 0, bothTrue = 0, bitEq = 0, flagDiff = 0, valDiff = 0, epa = 0, multiCalls = 0;
    double maxDn = 0, maxDp = 0, maxDd = 0;
};

std::mt19937_64 rng;
float U(float a, float b) { return std::uniform_real_distribution<float>(a, b)(rng); }
int I(int n) { return std::uniform_int_distribution<int>(0, n - 1)(rng); }
float G() { return std::normal_distribution<float>(0.f, 1.f)(rng); }

btVector3 randUnit()
{
    btVector3 v;
    do { v = btVector3(G(), G(), G()); } while (v.length2() < 1e-6f);
    return v / v.length();
}
btMatrix3x3 randRot()
{
    btQuaternion q(G(), G(), G(), G());
    q.normalize();
    return btMatrix3x3(q);
}
btMatrix3x3 yawRot(float yaw) { return btMatrix3x3(btQuaternion(btVector3(0, 0, 1), yaw)); }
// two unit vectors perpendicular to n
void basisOf(const btVector3& n, btVector3& u, btVector3& v)
{
    btVector3 a = fabsf(n.x()) < 0.7f ? btVector3(1, 0, 0) : btVector3(0, 1, 0);
    u = n.cross(a).normalized();
    v = n.cross(u);
}

// Box as in RocketSim: btBoxShape((hitboxSize * UU_TO_BT) / 2), then setSafeMargin(he) (already done in the constructor)
struct Car {
    btVector3 he;
    btBoxShape* box;
    float thr;
};
std::vector<Car> cars;
void initCars()
{
    for (int i = 0; i < 6; i++) {
        Car c;
        c.he = btVector3(HITBOX[i][0] * UU_TO_BT / 2.f, HITBOX[i][1] * UU_TO_BT / 2.f, HITBOX[i][2] * UU_TO_BT / 2.f);
        c.box = new btBoxShape(c.he);
        c.box->setSafeMargin(c.he);
        btCompoundShape* cs = new btCompoundShape();
        btTransform ofs;
        ofs.setIdentity();
        ofs.setOrigin(btVector3(13.8757f, 0.f, 20.755f) * UU_TO_BT);
        cs->addChildShape(ofs, c.box);
        c.thr = cs->getContactBreakingThreshold(0.02f);   // gContactBreakingThreshold
        cars.push_back(c);
    }
}
bsim::gjk::GjkShape boxShapeOf(const Car& c) { return bsim::gjkBox(toV(c.box->getImplicitShapeDimensions()), c.box->getMargin()); }
btVector3 heM(const Car& c) { return c.box->getImplicitShapeDimensions() + btVector3(c.box->getMargin(), c.box->getMargin(), c.box->getMargin()); }

// Point on the box surface (incl. margin) in the local frame and normal (face, edge or corner)
void surfacePoint(const btVector3& h, btVector3& p, btVector3& n, int kind)
{
    const int k = I(3);
    const float sg = I(2) ? 1.f : -1.f;
    p = btVector3(U(-h.x(), h.x()), U(-h.y(), h.y()), U(-h.z(), h.z()));
    n = btVector3(0, 0, 0);
    p[k] = sg * h[k];
    n[k] = sg;
    if (kind >= 1) {   // edge
        const int k2 = (k + 1 + I(2)) % 3;
        const float s2 = I(2) ? 1.f : -1.f;
        p[k2] = s2 * h[k2];
        n[k2] = s2;
        if (kind >= 2) {   // corner
            const int k3 = 3 - k - k2;
            const float s3 = I(2) ? 1.f : -1.f;
            p[k3] = s3 * h[k3];
            n[k3] = s3;
        }
        n.normalize();
    }
}

struct Pair {
    bsim::gjk::GjkShape a, b;
    btConvexShape* sa;
    btConvexShape* sb;
    btTransform ta, tb;
    float maxDist2;
};

void runPair(Stats& st, Pair& pr)
{
    btVoronoiSimplexSolver vs;
    btGjkEpaPenetrationDepthSolver pd;
    btGjkPairDetector det(pr.sa, pr.sb, &vs, &pd);
    btGjkPairDetector::ClosestPointInput in;
    in.m_transformA = pr.ta;
    in.m_transformB = pr.tb;
    in.m_maximumDistanceSquared = pr.maxDist2;
    Rec rec;
    det.getClosestPoints(in, rec);

    V3 n, p;
    float d;
    const bool mine = bsim::gjkPair(pr.a, toM(pr.ta.getBasis()), toV(pr.ta.getOrigin()), pr.b, toM(pr.tb.getBasis()),
                                  toV(pr.tb.getOrigin()), pr.maxDist2, n, p, d);
    st.n++;
    if (rec.calls > 1) st.multiCalls++;
    const bool ref = rec.calls > 0;
    if (ref != mine) { st.flagDiff++; return; }
    if (!ref) { st.bothFalse++; st.bitEq++; return; }
    st.bothTrue++;
    if (rec.d < 0.f) st.epa++;
    const bool eq = sameV(n, rec.n) && sameV(p, rec.p) && same(d, rec.d);
    if (eq) st.bitEq++;
    else {
        st.valDiff++;
        auto md = [](V3 a, btVector3 b) {
            return std::fmax(std::fabs((double)a.x - b.x()), std::fmax(std::fabs((double)a.y - b.y()), std::fabs((double)a.z - b.z())));
        };
        st.maxDn = std::fmax(st.maxDn, md(n, rec.n));
        st.maxDp = std::fmax(st.maxDp, md(p, rec.p));
        st.maxDd = std::fmax(st.maxDd, std::fabs((double)d - rec.d));
        if (st.valDiff <= 3)
            printf("  [%s] mismatch: n (%a %a %a) vs (%a %a %a), d %a vs %a\n", st.name.c_str(), n.x, n.y, n.z,
                   rec.n.x(), rec.n.y(), rec.n.z(), d, rec.d);
    }
}

// btBoxBoxDetector against boxBoxContacts
void runBoxBox(Stats& st, const Car& c0, const Car& c1, const btTransform& ta, const btTransform& tb)
{
    btBoxBoxDetector det(c0.box, c1.box);
    btDiscreteCollisionDetectorInterface::ClosestPointInput in;
    in.m_maximumDistanceSquared = BT_LARGE_FLOAT;
    in.m_transformA = ta;
    in.m_transformB = tb;
    RecAll rec;
    det.getClosestPoints(in, rec);
    V3 n[4], p[4];
    float d[4];
    const int cnt = bsim::boxBoxContacts(toM(ta.getBasis()), toV(ta.getOrigin()), toV(c0.box->getHalfExtentsWithMargin()),
                                       toM(tb.getBasis()), toV(tb.getOrigin()), toV(c1.box->getHalfExtentsWithMargin()),
                                       BT_LARGE_FLOAT, n, p, d);
    st.n++;
    if (rec.calls > 4) st.multiCalls++;
    if (rec.calls != cnt) { st.flagDiff++; return; }
    if (cnt == 0) { st.bothFalse++; st.bitEq++; return; }
    st.bothTrue++;
    st.epa += cnt;   // here: sum of contact points
    bool eq = true;
    for (int k = 0; k < cnt; k++) {
        if (!(sameV(n[k], rec.n[k]) && sameV(p[k], rec.p[k]) && same(d[k], rec.d[k]))) {
            eq = false;
            auto md = [](V3 a, btVector3 b) {
                return std::fmax(std::fabs((double)a.x - b.x()), std::fmax(std::fabs((double)a.y - b.y()), std::fabs((double)a.z - b.z())));
            };
            st.maxDn = std::fmax(st.maxDn, md(n[k], rec.n[k]));
            st.maxDp = std::fmax(st.maxDp, md(p[k], rec.p[k]));
            st.maxDd = std::fmax(st.maxDd, std::fabs((double)d[k] - rec.d[k]));
        }
    }
    if (eq) st.bitEq++;
    else st.valDiff++;
}

// ---------------- Box against triangle ----------------
// mode: 0 separated, 1 near contact, 2 penetrating; size: 0 small, 1 medium, 2 large
void caseBoxTri(Stats& st, int mode, int sizeClass, int special)
{
    const Car& car = cars[I(6)];
    const btVector3 h = heM(car);
    btMatrix3x3 R = randRot();
    btVector3 o(U(-50, 50), U(-40, 40), U(0.5f, 18));
    btVector3 v[3];
    float d = mode == 0 ? U(0.04f, 2.f) : (mode == 1 ? U(-0.06f, 0.08f) : -U(0.03f, 1.2f));
    const float sz = sizeClass == 0 ? U(0.02f, 0.4f) : (sizeClass == 1 ? U(0.5f, 4.f) : U(5.f, 60.f));
    if (special == 1) {   // face-parallel: box only yawed, triangle exactly in plane z = const below the box
        R = I(4) == 0 ? btMatrix3x3::getIdentity() : yawRot(U(-3.14159f, 3.14159f));
        const float z = o.z() - h.z() - d;
        const float a0 = U(0, 6.2832f);
        const btVector3 c(o.x() + U(-1.5f, 1.5f), o.y() + U(-1.f, 1.f), z);
        for (int i = 0; i < 3; i++) {
            const float a = a0 + i * 2.0944f + U(-0.4f, 0.4f);
            v[i] = c + btVector3(cosf(a), sinf(a), 0) * (sz * U(0.6f, 1.f));
            v[i].setZ(z);
        }
    } else if (special == 2) {   // edge-parallel: one triangle edge parallel to a box edge
        btVector3 p, n;
        surfacePoint(h, p, n, 1);
        int k = 0;
        for (int i = 0; i < 3; i++) if (n[i] == 0.f) k = i;
        btVector3 e(0, 0, 0);
        e[k] = 1;
        const btVector3 m = n.normalized();
        btVector3 away = (m * U(0.2f, 1.f) + e.cross(m) * U(-1.f, 1.f)).normalized();
        if (away.dot(m) < 0.1f) away = m;
        const btVector3 base = p + m * d;
        btVector3 lv[3] = {base - e * (sz * 0.5f), base + e * (sz * 0.5f), base + e * U(-0.3f, 0.3f) * sz + away * sz};
        btTransform t(R, o);
        for (int i = 0; i < 3; i++) v[i] = t(lv[i]);
    } else if (special == 3) {   // completely random triangles around the box
        for (int i = 0; i < 3; i++) v[i] = o + randUnit() * U(0.f, 3.5f);
    } else {
        btVector3 p, n;
        surfacePoint(h, p, n, I(3));
        btVector3 nn = (n + randUnit() * U(0.f, 0.6f)).normalized();
        btVector3 u, w;
        basisOf(nn, u, w);
        const btVector3 c = p + n * d + (u * U(-0.5f, 0.5f) + w * U(-0.5f, 0.5f)) * sz * 0.5f;
        const float a0 = U(0, 6.2832f);
        btVector3 lv[3];
        for (int i = 0; i < 3; i++) {
            const float a = a0 + i * 2.0944f + U(-0.6f, 0.6f);
            lv[i] = c + (u * cosf(a) + w * sinf(a)) * (sz * U(0.3f, 1.f));
        }
        btTransform t(R, o);
        for (int i = 0; i < 3; i++) v[i] = t(lv[i]);
    }
    btTriangleShape tri(v[0], v[1], v[2]);
    tri.setMargin(0.f);
    Pair pr;
    pr.a = boxShapeOf(car);
    pr.b.type = bsim::gjk::SHAPE_TRIANGLE;
    pr.b.h = {0, 0, 0};
    pr.b.margin = 0.f;
    for (int i = 0; i < 3; i++) pr.b.t[i] = toV(v[i]);
    pr.sa = car.box;
    pr.sb = &tri;
    pr.ta = btTransform(R, o);
    pr.tb.setIdentity();
    const float md = car.box->getMargin() + 0.f + car.thr;
    pr.maxDist2 = md * md;
    runPair(st, pr);

    // wrapper gjkBoxTri must return the same as gjkPair
    V3 n1, p1, n2, p2;
    float d1 = 0, d2 = 0;
    const bool r1 = bsim::gjkPair(pr.a, toM(pr.ta.getBasis()), toV(o), pr.b, bsim::identity3(), V3{0, 0, 0}, pr.maxDist2, n1, p1, d1);
    const bool r2 = bsim::gjkBoxTri(toM(pr.ta.getBasis()), toV(o), pr.a.h, pr.a.margin, pr.b.t[0], pr.b.t[1], pr.b.t[2],
                                  pr.maxDist2, n2, p2, d2);
    if (r1 != r2 || (r1 && (bits(d1) != bits(d2) || memcmp(&n1, &n2, 12) || memcmp(&p1, &p2, 12)))) {
        printf("ERROR: gjkBoxTri != gjkPair\n");
        exit(2);
    }
}

// ---------------- Box against sphere (A = the car's child box, B = ball) ----------------
void caseBoxSphere(Stats& st, int mode)
{
    static btSphereShape sphere(BALL_R);
    const Car& car = cars[I(6)];
    const btVector3 h = heM(car);
    const btMatrix3x3 R = randRot();
    const btVector3 o(U(-50, 50), U(-40, 40), U(0.5f, 18));
    btVector3 c;
    if (mode == 3) {   // centre inside the box
        c = btVector3(U(-h.x(), h.x()), U(-h.y(), h.y()), U(-h.z(), h.z())) * 0.9f;
    } else {
        btVector3 p, n;
        surfacePoint(h, p, n, I(3));
        n = (n + randUnit() * U(0.f, 0.3f)).normalized();
        const float d = mode == 0 ? U(0.02f, 2.f) : (mode == 1 ? U(-0.05f, 0.06f) : -U(0.03f, 2.2f));
        c = p + n * (BALL_R + d);
    }
    const btTransform tA(R, o);
    Pair pr;
    pr.a = boxShapeOf(car);
    pr.b = bsim::gjkSphere(BALL_R);
    pr.sa = car.box;
    pr.sb = &sphere;
    pr.ta = tA;
    pr.tb = btTransform(randRot(), tA(c));
    const float thr = btMin(car.thr, sphere.getContactBreakingThreshold(0.02f));
    const float md = car.box->getMargin() + sphere.getMargin() + thr;
    pr.maxDist2 = md * md;
    runPair(st, pr);
}

// ---------------- Box against box (A = child of body0, B = child of body1) ----------------
void caseBoxBox(Stats& st, int mode, int special, bool detector = false)
{
    const Car& c0 = cars[I(6)];
    const Car& c1 = cars[I(6)];
    const btVector3 h0 = heM(c0), h1 = heM(c1);
    btMatrix3x3 R0 = randRot(), R1 = randRot();
    const btVector3 o0(U(-50, 50), U(-40, 40), U(0.5f, 18));
    btVector3 o1;
    const float d = mode == 0 ? U(0.02f, 1.5f) : (mode == 1 ? U(-0.05f, 0.06f) : -U(0.03f, 1.2f));
    if (special == 1) {   // face-parallel: same yaw, stacked or side by side
        const float yaw = U(-3.14159f, 3.14159f);
        R0 = I(4) == 0 ? btMatrix3x3::getIdentity() : yawRot(yaw);
        R1 = I(2) ? R0 : yawRot(yaw + U(-0.5f, 0.5f));
        const int k = I(3);
        btVector3 lo(U(-0.8f, 0.8f), U(-0.6f, 0.6f), U(-0.3f, 0.3f));
        lo[k] = (I(2) ? 1.f : -1.f) * (h0[k] + h1[k] + d);
        o1 = btTransform(R0, o0)(lo);
    } else if (special == 2) {   // edge-parallel: B rotated 45 degrees about an axis of A, edge on face
        R0 = I(2) ? btMatrix3x3::getIdentity() : yawRot(U(-3.14159f, 3.14159f));
        const int k = I(3);
        btVector3 ax(0, 0, 0);
        ax[k] = 1;
        const btMatrix3x3 Rl(btQuaternion(ax, 0.7853982f + U(-0.05f, 0.05f)));
        R1 = R0 * Rl;
        const int j = (k + 1 + I(2)) % 3;
        const int l = 3 - k - j;
        btVector3 lo(0, 0, 0);
        lo[k] = U(-0.5f, 0.5f);
        lo[l] = U(-0.3f, 0.3f);
        const float reach = 0.70710678f * (h1[j] + h1[l]);
        lo[j] = (I(2) ? 1.f : -1.f) * (h0[j] + reach + d);
        o1 = btTransform(R0, o0)(lo);
    } else {
        btVector3 p, n;
        surfacePoint(h0, p, n, I(3));
        // rough distance between centres: support distance of B along n
        const btVector3 nw = R0 * n;
        const btVector3 nl1 = R1.transpose() * nw;
        const float supB = fabsf(nl1.x()) * h1.x() + fabsf(nl1.y()) * h1.y() + fabsf(nl1.z()) * h1.z();
        o1 = btTransform(R0, o0)(p) + nw * (supB + d);
    }
    if (detector) {
        runBoxBox(st, c0, c1, btTransform(R0, o0), btTransform(R1, o1));
        return;
    }
    Pair pr;
    pr.a = boxShapeOf(c0);
    pr.b = boxShapeOf(c1);
    pr.sa = c0.box;
    pr.sb = c1.box;
    pr.ta = btTransform(R0, o0);
    pr.tb = btTransform(R1, o1);
    const float md = c0.box->getMargin() + c1.box->getMargin() + btMin(c0.thr, c1.thr);
    pr.maxDist2 = md * md;
    runPair(st, pr);
}

} // namespace

int main(int argc, char** argv)
{
    const long per = argc > 1 ? atol(argv[1]) : 15000;
    rng.seed(argc > 2 ? strtoull(argv[2], nullptr, 10) : 12345);
    initCars();
    printf("Box: impl (%.7g %.7g %.7g) margin %.7g, threshold %.7g\n", cars[0].box->getImplicitShapeDimensions().x(),
           cars[0].box->getImplicitShapeDimensions().y(), cars[0].box->getImplicitShapeDimensions().z(), cars[0].box->getMargin(),
           cars[0].thr);

    struct Cls {
        const char* name;
        int kind, mode, size, special;
    };
    const Cls classes[] = {
        {"tri separated medium", 0, 0, 1, 0},     {"tri separated large", 0, 0, 2, 0},     {"tri near small", 0, 1, 0, 0},
        {"tri near medium", 0, 1, 1, 0},        {"tri near large", 0, 1, 2, 0},        {"tri EPA small", 0, 2, 0, 0},
        {"tri EPA medium", 0, 2, 1, 0},          {"tri EPA large", 0, 2, 2, 0},          {"tri flat near", 0, 1, 1, 1},
        {"tri flat EPA", 0, 2, 2, 1},           {"tri flat separated", 0, 0, 2, 1},     {"tri edge near", 0, 1, 1, 2},
        {"tri edge EPA", 0, 2, 2, 2},           {"tri random", 0, 1, 1, 3},
        {"sphere separated", 1, 0, 0, 0},          {"sphere near", 1, 1, 0, 0},            {"sphere EPA", 1, 2, 0, 0},
        {"sphere centre inside", 1, 3, 0, 0},
        {"box separated", 2, 0, 0, 0},            {"box near", 2, 1, 0, 0},              {"box EPA", 2, 2, 0, 0},
        {"box flat near", 2, 1, 0, 1},         {"box flat EPA", 2, 2, 0, 1},          {"box edge near", 2, 1, 0, 2},
        {"box edge EPA", 2, 2, 0, 2},
        {"bbdet separated", 3, 0, 0, 0},          {"bbdet near", 3, 1, 0, 0},            {"bbdet deep", 3, 2, 0, 0},
        {"bbdet flat near", 3, 1, 0, 1},       {"bbdet flat deep", 3, 2, 0, 1},       {"bbdet edge near", 3, 1, 0, 2},
        {"bbdet edge deep", 3, 2, 0, 2},
    };
    std::vector<Stats> all;
    for (const Cls& c : classes) {
        Stats st;
        st.name = c.name;
        for (long i = 0; i < per; i++) {
            if (c.kind == 0) caseBoxTri(st, c.mode, c.size, c.special);
            else if (c.kind == 1) caseBoxSphere(st, c.mode);
            else if (c.kind == 2) caseBoxBox(st, c.mode, c.special);
            else caseBoxBox(st, c.mode, c.special, true);
        }
        all.push_back(st);
    }
    printf("\nbbdet rows: column EPA(d<0) = sum of contact points, Flag!= = different point count, multi = more than 4 calls\n");
    printf("\n%-22s %8s %8s %8s %8s %8s %8s %6s | %-10s %-10s %-10s\n", "Class", "n", "biteq", "Contact", "EPA(d<0)",
           "Flag!=", "Value!=", "multi", "max|dn|", "max|dp|", "max|dd|");
    Stats tot;
    for (const Stats& s : all) {
        printf("%-22s %8ld %8ld %8ld %8ld %8ld %8ld %6ld | %-10.3g %-10.3g %-10.3g\n", s.name.c_str(), s.n, s.bitEq, s.bothTrue,
               s.epa, s.flagDiff, s.valDiff, s.multiCalls, s.maxDn, s.maxDp, s.maxDd);
        tot.n += s.n; tot.bitEq += s.bitEq; tot.bothTrue += s.bothTrue; tot.epa += s.epa; tot.flagDiff += s.flagDiff;
        tot.valDiff += s.valDiff; tot.multiCalls += s.multiCalls;
        tot.maxDn = std::fmax(tot.maxDn, s.maxDn); tot.maxDp = std::fmax(tot.maxDp, s.maxDp); tot.maxDd = std::fmax(tot.maxDd, s.maxDd);
    }
    printf("%-22s %8ld %8ld %8ld %8ld %8ld %8ld %6ld | %-10.3g %-10.3g %-10.3g\n", "TOTAL", tot.n, tot.bitEq, tot.bothTrue,
           tot.epa, tot.flagDiff, tot.valDiff, tot.multiCalls, tot.maxDn, tot.maxDp, tot.maxDd);
    return tot.bitEq == tot.n ? 0 : 1;
}
