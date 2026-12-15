// Bathysphere sim – GJK/EPA (btGjkPairDetector + btGjkEpaPenetrationDepthSolver) for box, triangle and sphere:
// car child box against arena triangle, against the ball (sphere) and against the child box of another car.
//
// ORIGIN AND LICENCE
//  This file is a close port of Bullet Physics 3.24 (in RocketSim's version, third_party/RocketSim/
//  libsrc/bullet3-3.24). Altered version: restricted to the shapes box, triangle (margin 0) and sphere (shape description GjkShape),
//  no virtual calls, no recursion and no dynamic memory (GPU-capable), reproducing the order of operations of the
//  SSE paths (BT_USE_SSE, BT_USE_SSE_IN_API, BT_USE_SIMD_VECTOR3 under MSVC x64).
//
//  Bullet Continuous Collision Detection and Physics Library, Copyright (c) 2003-2006 Erwin Coumans,
//  https://bulletphysics.org – zlib licence:
//    This software is provided 'as-is', without any express or implied warranty. In no event will the authors
//    be held liable for any damages arising from the use of this software. Permission is granted to anyone to
//    use this software for any purpose, including commercial applications, and to alter it and redistribute it
//    freely, subject to the following restrictions:
//    1. The origin of this software must not be misrepresented; you must not claim that you wrote the original
//       software. If you use this software in a product, an acknowledgment in the product documentation would
//       be appreciated but is not required.
//    2. Altered source versions must be plainly marked as such, and must not be misrepresented as being the
//       original software.
//    3. This notice may not be removed or altered from any source distribution.
//
//  GJK-EPA part (btGjkEpa2.cpp, btGjkEpaPenetrationDepthSolver.cpp): Copyright (c) 2008 Nathanael Presson
//  (GJK-EPA collision solver by Nathanael Presson, 2008), same zlib licence as above.
//  btVoronoiSimplexSolver.cpp contains parts of "Real-Time Collision Detection" by Christer Ericson
//  (Morgan Kaufmann, (c) 2005 Elsevier Inc.), published in Bullet under zlib.
//
// CALLING CONVENTION (matches btConvexConvexAlgorithm::processCollision -> btGjkPairDetector::getClosestPoints,
// without perturbation iterations, without the polyhedral path, m_pdSolver = btGjkEpaPenetrationDepthSolver)
//  gjkPair(a, Ra, oa, b, Rb, ob, maxDist2, normalOnB, pointOnB, distance)
//    a, Ra, oa  shape A and input.m_transformA (rows of btMatrix3x3, origin)
//    b, Rb, ob  shape B and input.m_transformB
//    maxDist2   input.m_maximumDistanceSquared = (marginA + marginB + manifold threshold)^2
//  Returns true exactly when Bullet calls output.addContactPoint(normalOnB, pointOnB, distance);
//  normalOnB points from B to A. Bullet calls addContactPoint at most once here (no list variant needed).
//  Order of A/B as in RocketSim:
//    car–mesh:   A = child box (world transform), B = triangle, transformB = identity  -> wrapper gjkBoxTri(...)
//    ball–car:   btCompoundCollisionAlgorithm calls algo->processCollision(&compoundWrap, otherObjWrap),
//                so A = the car's child box, B = sphere (even if the ball is body0 of the pair; the swap
//                is done afterwards by btManifoldResult::addContactPoint).
//    car–car:    btCompoundCompoundCollisionAlgorithm: A = child box of body0, B = child box of body1.
//  Shapes: gjkBox(implicit half extents, margin), gjkSphere(radius), triangle via gjkBoxTri or GjkShape directly.
//
// ACCURACY
//  Host: bit-identical to Bullet (same operations in the same order, _mm_rsqrt_ss in btNormalize).
//  Device: rsqrtf instead of _mm_rsqrt_ss (btRsqrtNR); in addition, without --fmad=false nvcc contracts a*b+c into FMA.
//
// MEMORY (per call, stack or local memory on the GPU)
//  EPA faces 256 x 36 B = 9216 B, support points 132 x 24 B = 3168 B, expand stack 258 x 4 B = 1032 B,
//  rest < 1 KB  ->  about 14 KB.
#pragma once
#include "vmath.cuh"

namespace bsim {
namespace gjk {

// ---------------- Constants (btScalar.h, btGjkPairDetector.cpp, btGjkEpa2.cpp, btVoronoiSimplexSolver.h) ----------------
constexpr float SIMD_EPS = 1.192092896e-07f;    // SIMD_EPSILON = FLT_EPSILON
constexpr float LARGE_FLOAT = 1e18f;            // BT_LARGE_FLOAT
constexpr float FLT_MAXV = 3.402823466e+38f;    // FLT_MAX
constexpr float REL_ERROR2 = 1.0e-6f;           // btGjkPairDetector.cpp
constexpr float EQUAL_VERTEX_THRESHOLD = 0.0001f;  // VORONOI_DEFAULT_EQUAL_VERTEX_THRESHOLD (BT_USE_EQUAL_VERTEX_THRESHOLD on)
constexpr unsigned GJK_MAX_ITERATIONS = 128;
constexpr float GJK_ACCURACY = 0.0001f;
constexpr float GJK_MIN_DISTANCE = 0.0001f;
constexpr float GJK_DUPLICATED_EPS = 0.0001f;
constexpr int EPA_MAX_VERTICES = 48;
constexpr unsigned EPA_MAX_ITERATIONS = 128;
constexpr float EPA_ACCURACY = 0.0001f;
constexpr float EPA_PLANE_EPS = 0.00001f;
constexpr int EPA_MAX_FACES = EPA_MAX_VERTICES * 2;
constexpr unsigned short NIL = 0xFFFF;

// ---------------- Vector helpers with Bullet SSE semantics (LinearMath/btVector3.h, btMatrix3x3.h) ----------------
// Component-wise operations (+, -, *s, negation), dot ((x+y)+z), cross and mul/vmulM from vmath.cuh are already
// bit-identical to the SSE paths (dot3 = (x+y)+z per row, v*M = (c0+c1)+c2, cross: products commutative).
// btVector3 operator/(v, s) and operator/=(s): v * (1/s)
BSIM_HD V3 vdiv(V3 v, float s) { return v * (1.f / s); }
// btVector3::length2 / length
BSIM_HD float l2(V3 v) { return dot(v, v); }
BSIM_HD float ln(V3 v) { return sqrtf(dot(v, v)); }
// btVector3::operator== (SSE: all four lanes, w is always 0 here)
BSIM_HD bool veq(V3 a, V3 b) { return a.x == b.x && a.y == b.y && a.z == b.z; }
// btVector3::maxAxis
BSIM_HD int maxAxis(V3 v) { return v.x < v.y ? (v.y < v.z ? 2 : 1) : (v.x < v.z ? 2 : 0); }
// btVector3::safeNormalize
BSIM_HD V3 safeNormalize(V3 v)
{
    const float q = l2(v);
    if (q >= SIMD_EPS * SIMD_EPS) return v * (1.f / sqrtf(q));
    return {1.f, 0.f, 0.f};
}
// btMax (LinearMath/btMinMax.h)
BSIM_HD float bmax(float a, float b) { return a > b ? a : b; }
// btMatrix3x3::transposeTimes (SSE): row i = (B0*A[0][i] + B1*A[1][i]) + B2*A[2][i]
BSIM_HD M3 transposeTimes(const M3& a, const M3& b) { return {mulT(b, col0(a)), mulT(b, col1(a)), mulT(b, col2(a))}; }
// btTransform::operator()(v): v.dot3(rows) + origin
BSIM_HD V3 xform(const M3& m, V3 o, V3 v) { return mul(m, v) + o; }
BSIM_HD V3 vabs(V3 v) { return {fabsf(v.x), fabsf(v.y), fabsf(v.z)}; }
BSIM_HD float at(V3 v, int i) { return i == 0 ? v.x : (i == 1 ? v.y : v.z); }
BSIM_HD void setAt(V3& v, int i, float s) { if (i == 0) v.x = s; else if (i == 1) v.y = s; else v.z = s; }

// ---------------- Shape description (replaces the virtual btConvexShape calls) ----------------
enum { SHAPE_BOX = 0, SHAPE_TRIANGLE = 1, SHAPE_SPHERE = 2 };
struct GjkShape {
    int type;
    V3 h;        // Box: m_implicitShapeDimensions (without margin)
    float margin;// Box: getMargin(); triangle: 0; sphere: radius (btSphereShape::getMargin = getRadius)
    V3 t[3];     // Triangle: vertices (local coordinates)
};

// btConvexShape::localGetSupportVertexWithoutMarginNonVirtual, BOX_SHAPE_PROXYTYPE (btFsels: a >= 0 ? b : c)
BSIM_HD V3 boxSup(V3 h, V3 d) { return {d.x >= 0.f ? h.x : -h.x, d.y >= 0.f ? h.y : -h.y, d.z >= 0.f ? h.z : -h.z}; }
// btConvexShape::localGetSupportVertexWithoutMarginNonVirtual, TRIANGLE_SHAPE_PROXYTYPE (dot3 + maxAxis)
BSIM_HD V3 triSup(const V3* t, V3 d)
{
    const V3 dots = {dot(d, t[0]), dot(d, t[1]), dot(d, t[2])};
    return t[maxAxis(dots)];
}
// btConvexShape::localGetSupportVertexWithoutMarginNonVirtual (SPHERE_SHAPE_PROXYTYPE -> (0,0,0))
BSIM_HD V3 supNoMargin(const GjkShape& s, V3 d)
{
    if (s.type == SHAPE_BOX) return boxSup(s.h, d);
    if (s.type == SHAPE_TRIANGLE) return triSup(s.t, d);
    return {0.f, 0.f, 0.f};
}
// btConvexShape::localGetSupportVertexNonVirtual: normalise direction (SSE rsqrt), add margin (getMarginNonVirtual)
BSIM_HD V3 supMargin(const GjkShape& s, V3 d)
{
    V3 n = d;
    if (l2(n) < SIMD_EPS * SIMD_EPS) n = {-1.f, -1.f, -1.f};
    n = btNormalize(n);
    return supNoMargin(s, n) + n * s.margin;
}

// ---------------- btGjkEpa2.cpp: MinkowskiDiff ----------------
struct MDiff {
    const GjkShape* a;
    const GjkShape* b;
    M3 toshape1;   // wtrs1.basis.transposeTimes(wtrs0.basis)
    M3 b0;         // wtrs0.inverseTimes(wtrs1): basis
    V3 o0;         //                             origin
    bool margin;   // EnableMargin
};
BSIM_HD V3 support0(const MDiff& m, V3 d) { return m.margin ? supMargin(*m.a, d) : supNoMargin(*m.a, d); }
BSIM_HD V3 support1(const MDiff& m, V3 d)
{
    const V3 dl = mul(m.toshape1, d);
    const V3 sp = m.margin ? supMargin(*m.b, dl) : supNoMargin(*m.b, dl);
    return xform(m.b0, m.o0, sp);
}
BSIM_HD V3 support(const MDiff& m, V3 d) { return support0(m, d) - support1(m, -d); }
BSIM_HD V3 support(const MDiff& m, V3 d, unsigned index) { return index ? support1(m, d) : support0(m, d); }

// btGjkEpa2.cpp: Initialize (shape part)
BSIM_HD void mdInit(MDiff& m, const GjkShape* a, const GjkShape* b, const M3& r0, V3 o0, const M3& r1, V3 o1, bool withMargins)
{
    m.a = a;
    m.b = b;
    m.toshape1 = transposeTimes(r1, r0);
    // btTransform::inverseTimes: (basis0.transposeTimes(basis1), (o1 - o0) * basis0)
    m.b0 = transposeTimes(r0, r1);
    m.o0 = vmulM(o1 - o0, r0);
    m.margin = withMargins;
}

// ---------------- btGjkEpa2.cpp: GJK ----------------
struct SV {
    V3 d, w;
};
struct Simplex {
    unsigned char c[4];   // index into the SV pool
    float p[4];
    unsigned rank;
};
enum { GJK_VALID = 0, GJK_INSIDE = 1, GJK_FAILED = 2 };

// btGjkEpa2.cpp: GJK::det
BSIM_HD float det(V3 a, V3 b, V3 c)
{
    return (a.y * b.z * c.x + a.z * b.x * c.y -
            a.x * b.z * c.y - a.y * b.x * c.z +
            a.x * b.y * c.z - a.z * b.y * c.x);
}
// btGjkEpa2.cpp: GJK::projectorigin (segment)
BSIM_HD float projectorigin2(V3 a, V3 b, float* w, unsigned& m)
{
    const V3 d = b - a;
    const float l = l2(d);
    if (l > 0.f) {   // GJK_SIMPLEX2_EPS
        const float t(l > 0 ? -dot(a, d) / l : 0);
        if (t >= 1) {
            w[0] = 0;
            w[1] = 1;
            m = 2;
            return l2(b);
        } else if (t <= 0) {
            w[0] = 1;
            w[1] = 0;
            m = 1;
            return l2(a);
        } else {
            w[0] = 1 - (w[1] = t);
            m = 3;
            return l2(a + d * t);
        }
    }
    return -1;
}
// btGjkEpa2.cpp: GJK::projectorigin (triangle)
BSIM_HD float projectorigin3(V3 a, V3 b, V3 c, float* w, unsigned& m)
{
    const unsigned imd3[] = {1, 2, 0};
    const V3 vt[] = {a, b, c};
    const V3 dl[] = {a - b, b - c, c - a};
    const V3 n = cross(dl[0], dl[1]);
    const float l = l2(n);
    if (l > 0.f) {   // GJK_SIMPLEX3_EPS
        float mindist = -1;
        float subw[2] = {0.f, 0.f};
        unsigned subm(0);
        for (unsigned i = 0; i < 3; ++i) {
            if (dot(vt[i], cross(dl[i], n)) > 0) {
                const unsigned j = imd3[i];
                const float subd(projectorigin2(vt[i], vt[j], subw, subm));
                if ((mindist < 0) || (subd < mindist)) {
                    mindist = subd;
                    m = static_cast<unsigned>(((subm & 1) ? 1 << i : 0) + ((subm & 2) ? 1 << j : 0));
                    w[i] = subw[0];
                    w[j] = subw[1];
                    w[imd3[j]] = 0;
                }
            }
        }
        if (mindist < 0) {
            const float d = dot(a, n);
            const float s = sqrtf(l);
            const V3 p = n * (d / l);
            mindist = l2(p);
            m = 7;
            w[0] = ln(cross(dl[1], b - p)) / s;
            w[1] = ln(cross(dl[2], c - p)) / s;
            w[2] = 1 - (w[0] + w[1]);
        }
        return mindist;
    }
    return -1;
}
// btGjkEpa2.cpp: GJK::projectorigin (tetrahedron)
BSIM_HD float projectorigin4(V3 a, V3 b, V3 c, V3 d, float* w, unsigned& m)
{
    const unsigned imd3[] = {1, 2, 0};
    const V3 vt[] = {a, b, c, d};
    const V3 dl[] = {a - d, b - d, c - d};
    const float vl = det(dl[0], dl[1], dl[2]);
    const bool ng = (vl * dot(a, cross(b - c, a - b))) <= 0;
    if (ng && (fabsf(vl) > 0.f)) {   // GJK_SIMPLEX4_EPS
        float mindist = -1;
        float subw[3] = {0.f, 0.f, 0.f};
        unsigned subm(0);
        for (unsigned i = 0; i < 3; ++i) {
            const unsigned j = imd3[i];
            const float s = vl * dot(d, cross(dl[i], dl[j]));
            if (s > 0) {
                const float subd = projectorigin3(vt[i], vt[j], d, subw, subm);
                if ((mindist < 0) || (subd < mindist)) {
                    mindist = subd;
                    m = static_cast<unsigned>((subm & 1 ? 1 << i : 0) +
                                              (subm & 2 ? 1 << j : 0) +
                                              (subm & 4 ? 8 : 0));
                    w[i] = subw[0];
                    w[j] = subw[1];
                    w[imd3[j]] = 0;
                    w[3] = subw[2];
                }
            }
        }
        if (mindist < 0) {
            mindist = 0;
            m = 15;
            w[0] = det(c, b, d) / vl;
            w[1] = det(a, c, d) / vl;
            w[2] = det(b, a, d) / vl;
            w[3] = 1 - (w[0] + w[1] + w[2]);
        }
        return mindist;
    }
    return -1;
}

// btGjkEpa2.cpp: struct GJK. The four m_store entries live in sv[0..3] of the shared SV pool.
struct Gjk {
    MDiff shape;
    V3 ray;
    float distance;
    Simplex simplices[2];
    unsigned char freeIdx[4];
    unsigned nfree;
    unsigned current;
    unsigned simplexIdx;   // m_simplex = &m_simplices[simplexIdx]
    int status;
    SV* sv;

    BSIM_HD void initialize(SV* pool)
    {
        sv = pool;
        ray = {0.f, 0.f, 0.f};
        nfree = 0;
        status = GJK_FAILED;
        current = 0;
        distance = 0;
        simplexIdx = 0;
    }
    // GJK::getsupport
    BSIM_HD void getsupport(V3 d, SV& out) const
    {
        out.d = vdiv(d, ln(d));
        out.w = support(shape, out.d);
    }
    // GJK::removevertice / appendvertice
    BSIM_HD void removevertice(Simplex& s) { freeIdx[nfree++] = s.c[--s.rank]; }
    BSIM_HD void appendvertice(Simplex& s, V3 v)
    {
        s.p[s.rank] = 0;
        s.c[s.rank] = freeIdx[--nfree];
        getsupport(v, sv[s.c[s.rank++]]);
    }
    BSIM_HD V3 W(const Simplex& s, int i) const { return sv[s.c[i]].w; }

    // GJK::Evaluate
    BSIM_HD int evaluate(const MDiff& shapearg, V3 guess)
    {
        unsigned iterations = 0;
        float sqdist = 0;
        float alpha = 0;
        V3 lastw[4];
        unsigned clastw = 0;
        freeIdx[0] = 0;
        freeIdx[1] = 1;
        freeIdx[2] = 2;
        freeIdx[3] = 3;
        nfree = 4;
        current = 0;
        status = GJK_VALID;
        shape = shapearg;
        distance = 0;
        simplices[0].rank = 0;
        ray = guess;
        const float sqrl = l2(ray);
        appendvertice(simplices[0], sqrl > 0 ? -ray : V3{1.f, 0.f, 0.f});
        simplices[0].p[0] = 1;
        ray = sv[simplices[0].c[0]].w;
        sqdist = sqrl;
        lastw[0] = lastw[1] = lastw[2] = lastw[3] = ray;
        do {
            const unsigned next = 1 - current;
            Simplex& cs = simplices[current];
            Simplex& ns = simplices[next];
            const float rl = ln(ray);
            if (rl < GJK_MIN_DISTANCE) {
                status = GJK_INSIDE;
                break;
            }
            appendvertice(cs, -ray);
            const V3 w = sv[cs.c[cs.rank - 1]].w;
            bool found = false;
            for (unsigned i = 0; i < 4; ++i) {
                if (l2(w - lastw[i]) < GJK_DUPLICATED_EPS) {
                    found = true;
                    break;
                }
            }
            if (found) {
                removevertice(simplices[current]);
                break;
            } else {
                lastw[clastw = (clastw + 1) & 3] = w;
            }
            const float omega = dot(ray, w) / rl;
            alpha = bmax(omega, alpha);
            if (((rl - alpha) - (GJK_ACCURACY * rl)) <= 0) {
                removevertice(simplices[current]);
                break;
            }
            float weights[4];
            unsigned mask = 0;
            switch (cs.rank) {
                case 2: sqdist = projectorigin2(W(cs, 0), W(cs, 1), weights, mask); break;
                case 3: sqdist = projectorigin3(W(cs, 0), W(cs, 1), W(cs, 2), weights, mask); break;
                case 4: sqdist = projectorigin4(W(cs, 0), W(cs, 1), W(cs, 2), W(cs, 3), weights, mask); break;
            }
            if (sqdist >= 0) {
                ns.rank = 0;
                ray = {0.f, 0.f, 0.f};
                current = next;
                for (unsigned i = 0, ni = cs.rank; i < ni; ++i) {
                    if (mask & (1 << i)) {
                        ns.c[ns.rank] = cs.c[i];
                        ns.p[ns.rank++] = weights[i];
                        ray += sv[cs.c[i]].w * weights[i];
                    } else {
                        freeIdx[nfree++] = cs.c[i];
                    }
                }
                if (mask == 15) status = GJK_INSIDE;
            } else {
                removevertice(simplices[current]);
                break;
            }
            status = ((++iterations) < GJK_MAX_ITERATIONS) ? status : GJK_FAILED;
        } while (status == GJK_VALID);
        simplexIdx = current;
        switch (status) {
            case GJK_VALID: distance = ln(ray); break;
            case GJK_INSIDE: distance = 0; break;
            default: break;
        }
        return status;
    }

    // GJK::EncloseOrigin – recursion over the rank (1 -> 2 -> 3 -> 4) unrolled into four separate stages.
    BSIM_HD bool enclose4()
    {
        const Simplex& s = simplices[simplexIdx];
        return fabsf(det(W(s, 0) - W(s, 3), W(s, 1) - W(s, 3), W(s, 2) - W(s, 3))) > 0;
    }
    BSIM_HD bool enclose3()
    {
        Simplex& s = simplices[simplexIdx];
        const V3 n = cross(W(s, 1) - W(s, 0), W(s, 2) - W(s, 0));
        if (l2(n) > 0) {
            appendvertice(s, n);
            if (enclose4()) return true;
            removevertice(s);
            appendvertice(s, -n);
            if (enclose4()) return true;
            removevertice(s);
        }
        return false;
    }
    BSIM_HD bool enclose2()
    {
        Simplex& s = simplices[simplexIdx];
        const V3 d = W(s, 1) - W(s, 0);
        for (int i = 0; i < 3; ++i) {
            V3 axis = {0.f, 0.f, 0.f};
            setAt(axis, i, 1.f);
            const V3 p = cross(d, axis);
            if (l2(p) > 0) {
                appendvertice(s, p);
                if (enclose3()) return true;
                removevertice(s);
                appendvertice(s, -p);
                if (enclose3()) return true;
                removevertice(s);
            }
        }
        return false;
    }
    BSIM_HD bool enclose1()
    {
        Simplex& s = simplices[simplexIdx];
        for (int i = 0; i < 3; ++i) {
            V3 axis = {0.f, 0.f, 0.f};
            setAt(axis, i, 1.f);
            appendvertice(s, axis);
            if (enclose2()) return true;
            removevertice(s);
            appendvertice(s, -axis);
            if (enclose2()) return true;
            removevertice(s);
        }
        return false;
    }
    BSIM_HD bool encloseOrigin()
    {
        switch (simplices[simplexIdx].rank) {
            case 1: return enclose1();
            case 2: return enclose2();
            case 3: return enclose3();
            case 4: return enclose4();
        }
        return false;
    }
};

// ---------------- btGjkEpa2.cpp: EPA ----------------
struct Face {
    V3 n;
    float d;
    unsigned char c[3];   // SV index
    unsigned char e[3];
    unsigned char pass;
    unsigned char pad;
    unsigned short f[3];  // face index
    unsigned short l[2];
};
struct FList {
    unsigned short root;
    unsigned count;
};
struct Horizon {
    unsigned short cf, ff;
    unsigned nf;
};
struct ExpandFrame {
    unsigned short f;
    unsigned char e;
    unsigned char stage;
};
enum {
    EPA_VALID = 0, EPA_TOUCHING, EPA_DEGENERATED, EPA_NONCONVEX, EPA_INVALIDHULL, EPA_OUTOFFACES,
    EPA_OUTOFVERTICES, EPA_ACCURACYREACHED, EPA_FALLBACK, EPA_FAILED
};

// Shared work memory: sv[0..3] = GJK::m_store, sv[4..131] = EPA::m_sv_store; fc = EPA::m_fc_store
struct Work {
    SV sv[4 + EPA_MAX_VERTICES];
    Face fc[EPA_MAX_FACES];
    ExpandFrame stack[EPA_MAX_FACES + 2];
};

struct Epa {
    int status;
    Simplex result;
    V3 normal;
    float depth;
    unsigned nextsv;
    FList hull, stock;
    Work* wk;

    // EPA::bind / append / remove
    BSIM_HD void bind(unsigned short fa, unsigned ea, unsigned short fb, unsigned eb)
    {
        Face* fc = wk->fc;
        fc[fa].e[ea] = (unsigned char)eb;
        fc[fa].f[ea] = fb;
        fc[fb].e[eb] = (unsigned char)ea;
        fc[fb].f[eb] = fa;
    }
    BSIM_HD void append(FList& list, unsigned short face)
    {
        Face* fc = wk->fc;
        fc[face].l[0] = NIL;
        fc[face].l[1] = list.root;
        if (list.root != NIL) fc[list.root].l[0] = face;
        list.root = face;
        ++list.count;
    }
    BSIM_HD void remove(FList& list, unsigned short face)
    {
        Face* fc = wk->fc;
        if (fc[face].l[1] != NIL) fc[fc[face].l[1]].l[0] = fc[face].l[0];
        if (fc[face].l[0] != NIL) fc[fc[face].l[0]].l[1] = fc[face].l[1];
        if (face == list.root) list.root = fc[face].l[1];
        --list.count;
    }
    // EPA::Initialize (with sList constructors)
    BSIM_HD void initialize(Work* w)
    {
        wk = w;
        hull = {NIL, 0};
        stock = {NIL, 0};
        status = EPA_FAILED;
        normal = {0.f, 0.f, 0.f};
        depth = 0;
        nextsv = 0;
        for (int i = 0; i < EPA_MAX_FACES; ++i) append(stock, (unsigned short)(EPA_MAX_FACES - i - 1));
    }
    // EPA::getedgedist
    BSIM_HD bool getedgedist(unsigned short face, unsigned char a, unsigned char b, float& dist)
    {
        const SV* sv = wk->sv;
        const V3 ba = sv[b].w - sv[a].w;
        const V3 n_ab = cross(ba, wk->fc[face].n);
        const float a_dot_nab = dot(sv[a].w, n_ab);
        if (a_dot_nab < 0) {
            const float ba_l2 = l2(ba);
            const float a_dot_ba = dot(sv[a].w, ba);
            const float b_dot_ba = dot(sv[b].w, ba);
            if (a_dot_ba > 0) {
                dist = ln(sv[a].w);
            } else if (b_dot_ba < 0) {
                dist = ln(sv[b].w);
            } else {
                const float a_dot_b = dot(sv[a].w, sv[b].w);
                dist = sqrtf(bmax((l2(sv[a].w) * l2(sv[b].w) - a_dot_b * a_dot_b) / ba_l2, 0.f));
            }
            return true;
        }
        return false;
    }
    // EPA::newface
    BSIM_HD unsigned short newface(unsigned char a, unsigned char b, unsigned char c, bool forced)
    {
        if (stock.root != NIL) {
            const unsigned short face = stock.root;
            Face& F = wk->fc[face];
            const SV* sv = wk->sv;
            remove(stock, face);
            append(hull, face);
            F.pass = 0;
            F.c[0] = a;
            F.c[1] = b;
            F.c[2] = c;
            F.n = cross(sv[b].w - sv[a].w, sv[c].w - sv[a].w);
            const float l = ln(F.n);
            const bool v = l > EPA_ACCURACY;
            if (v) {
                if (!(getedgedist(face, a, b, F.d) ||
                      getedgedist(face, b, c, F.d) ||
                      getedgedist(face, c, a, F.d))) {
                    F.d = dot(sv[a].w, F.n) / l;
                }
                F.n = vdiv(F.n, l);
                if (forced || (F.d >= -EPA_PLANE_EPS)) return face;
                else status = EPA_NONCONVEX;
            } else
                status = EPA_DEGENERATED;
            remove(hull, face);
            append(stock, face);
            return NIL;
        }
        status = stock.root != NIL ? EPA_OUTOFVERTICES : EPA_OUTOFFACES;
        return NIL;
    }
    // EPA::findbest
    BSIM_HD unsigned short findbest()
    {
        const Face* fc = wk->fc;
        unsigned short minf = hull.root;
        float mind = fc[minf].d * fc[minf].d;
        for (unsigned short f = fc[minf].l[1]; f != NIL; f = fc[f].l[1]) {
            const float sqd = fc[f].d * fc[f].d;
            if (sqd < mind) {
                minf = f;
                mind = sqd;
            }
        }
        return minf;
    }
    // EPA::expand – recursive descent with an explicit stack (same visiting order, short-circuit of &&).
    // Depth <= number of faces + 1, since every inner stage marks one face with pass.
    BSIM_HD bool expand(unsigned pass, unsigned char w, unsigned short f0, unsigned e0, Horizon& horizon)
    {
        const unsigned i1m3[] = {1, 2, 0};
        const unsigned i2m3[] = {2, 0, 1};
        ExpandFrame* st = wk->stack;
        Face* fc = wk->fc;
        int sp = 0;
        st[sp++] = {f0, (unsigned char)e0, 0};
        bool ret = false;
        while (sp > 0) {
            ExpandFrame& fr = st[sp - 1];
            const unsigned short f = fr.f;
            const unsigned e = fr.e;
            if (fr.stage == 0) {
                if (fc[f].pass != pass) {
                    const unsigned e1 = i1m3[e];
                    if ((dot(fc[f].n, wk->sv[w].w) - fc[f].d) < -EPA_PLANE_EPS) {
                        const unsigned short nf = newface(fc[f].c[e1], fc[f].c[e], w, false);
                        if (nf != NIL) {
                            bind(nf, 0, f, e);
                            if (horizon.cf != NIL)
                                bind(horizon.cf, 1, nf, 2);
                            else
                                horizon.ff = nf;
                            horizon.cf = nf;
                            ++horizon.nf;
                            ret = true;
                            --sp;
                            continue;
                        }
                    } else {
                        fc[f].pass = (unsigned char)pass;
                        fr.stage = 1;
                        st[sp++] = {fc[f].f[e1], fc[f].e[e1], 0};
                        continue;
                    }
                }
                ret = false;
                --sp;
            } else if (fr.stage == 1) {
                if (!ret) {   // first branch false -> && short-circuits
                    --sp;
                    continue;
                }
                const unsigned e2 = i2m3[e];
                fr.stage = 2;
                st[sp++] = {fc[f].f[e2], fc[f].e[e2], 0};
            } else {
                if (ret) {
                    remove(hull, f);
                    append(stock, f);
                }
                --sp;
            }
        }
        return ret;
    }
    // EPA::Evaluate
    BSIM_HD int evaluate(Gjk& gjk, V3 guess)
    {
        Simplex& simplex = gjk.simplices[gjk.simplexIdx];
        SV* sv = wk->sv;
        Face* fc = wk->fc;
        if ((simplex.rank > 1) && gjk.encloseOrigin()) {
            while (hull.root != NIL) {
                const unsigned short f = hull.root;
                remove(hull, f);
                append(stock, f);
            }
            status = EPA_VALID;
            nextsv = 0;
            if (det(sv[simplex.c[0]].w - sv[simplex.c[3]].w,
                    sv[simplex.c[1]].w - sv[simplex.c[3]].w,
                    sv[simplex.c[2]].w - sv[simplex.c[3]].w) < 0) {
                const unsigned char tc = simplex.c[0]; simplex.c[0] = simplex.c[1]; simplex.c[1] = tc;
                const float tp = simplex.p[0]; simplex.p[0] = simplex.p[1]; simplex.p[1] = tp;
            }
            const unsigned short tetra[] = {newface(simplex.c[0], simplex.c[1], simplex.c[2], true),
                                            newface(simplex.c[1], simplex.c[0], simplex.c[3], true),
                                            newface(simplex.c[2], simplex.c[1], simplex.c[3], true),
                                            newface(simplex.c[0], simplex.c[2], simplex.c[3], true)};
            if (hull.count == 4) {
                unsigned short best = findbest();
                Face outer = fc[best];
                unsigned pass = 0;
                unsigned iterations = 0;
                bind(tetra[0], 0, tetra[1], 0);
                bind(tetra[0], 1, tetra[2], 0);
                bind(tetra[0], 2, tetra[3], 0);
                bind(tetra[1], 1, tetra[3], 2);
                bind(tetra[1], 2, tetra[2], 1);
                bind(tetra[2], 2, tetra[3], 1);
                status = EPA_VALID;
                for (; iterations < EPA_MAX_ITERATIONS; ++iterations) {
                    if (nextsv < (unsigned)EPA_MAX_VERTICES) {
                        Horizon horizon = {NIL, NIL, 0};
                        const unsigned char w = (unsigned char)(4 + nextsv++);
                        bool valid = true;
                        fc[best].pass = (unsigned char)(++pass);
                        gjk.getsupport(fc[best].n, sv[w]);
                        const float wdist = dot(fc[best].n, sv[w].w) - fc[best].d;
                        if (wdist > EPA_ACCURACY) {
                            for (unsigned j = 0; (j < 3) && valid; ++j) {
                                valid &= expand(pass, w, fc[best].f[j], fc[best].e[j], horizon);
                            }
                            if (valid && (horizon.nf >= 3)) {
                                bind(horizon.cf, 1, horizon.ff, 2);
                                remove(hull, best);
                                append(stock, best);
                                best = findbest();
                                outer = fc[best];
                            } else {
                                status = EPA_INVALIDHULL;
                                break;
                            }
                        } else {
                            status = EPA_ACCURACYREACHED;
                            break;
                        }
                    } else {
                        status = EPA_OUTOFVERTICES;
                        break;
                    }
                }
                const V3 projection = outer.n * outer.d;
                normal = outer.n;
                depth = outer.d;
                result.rank = 3;
                result.c[0] = outer.c[0];
                result.c[1] = outer.c[1];
                result.c[2] = outer.c[2];
                result.p[0] = ln(cross(sv[outer.c[1]].w - projection, sv[outer.c[2]].w - projection));
                result.p[1] = ln(cross(sv[outer.c[2]].w - projection, sv[outer.c[0]].w - projection));
                result.p[2] = ln(cross(sv[outer.c[0]].w - projection, sv[outer.c[1]].w - projection));
                const float sum = result.p[0] + result.p[1] + result.p[2];
                result.p[0] /= sum;
                result.p[1] /= sum;
                result.p[2] /= sum;
                return status;
            }
        }
        status = EPA_FALLBACK;
        normal = -guess;
        const float nl = ln(normal);
        if (nl > 0)
            normal = vdiv(normal, nl);
        else
            normal = {1.f, 0.f, 0.f};
        depth = 0;
        result.rank = 1;
        result.c[0] = simplex.c[0];
        result.p[0] = 1;
        return status;
    }
};

// ---------------- btGjkEpa2.cpp: btGjkEpaSolver2::Distance / Penetration ----------------
struct Results {
    V3 witnesses[2];
    V3 normal;
    float distance;
};

// btGjkEpaSolver2::Distance (without margin)
BSIM_HD bool epaDistance(Work& wk, const GjkShape& sa, const GjkShape& sb, const M3& r0, V3 o0, const M3& r1, V3 o1, V3 guess, Results& res)
{
    MDiff shape;
    res.witnesses[0] = res.witnesses[1] = V3{0.f, 0.f, 0.f};
    mdInit(shape, &sa, &sb, r0, o0, r1, o1, false);
    Gjk gjk;
    gjk.initialize(wk.sv);
    const int st = gjk.evaluate(shape, guess);
    if (st == GJK_VALID) {
        V3 w0 = {0.f, 0.f, 0.f};
        V3 w1 = {0.f, 0.f, 0.f};
        const Simplex& sx = gjk.simplices[gjk.simplexIdx];
        for (unsigned i = 0; i < sx.rank; ++i) {
            const float p = sx.p[i];
            w0 += support(shape, wk.sv[sx.c[i]].d, 0) * p;
            w1 += support(shape, -wk.sv[sx.c[i]].d, 1) * p;
        }
        res.witnesses[0] = xform(r0, o0, w0);
        res.witnesses[1] = xform(r0, o0, w1);
        res.normal = w0 - w1;
        res.distance = ln(res.normal);
        res.normal = vdiv(res.normal, res.distance > GJK_MIN_DISTANCE ? res.distance : 1);
        return true;
    }
    return false;
}

// btGjkEpaSolver2::Penetration (usemargins = true)
BSIM_HD bool epaPenetration(Work& wk, const GjkShape& sa, const GjkShape& sb, const M3& r0, V3 o0, const M3& r1, V3 o1, V3 guess, Results& res)
{
    MDiff shape;
    res.witnesses[0] = res.witnesses[1] = V3{0.f, 0.f, 0.f};
    mdInit(shape, &sa, &sb, r0, o0, r1, o1, true);
    Gjk gjk;
    gjk.initialize(wk.sv);
    const int st = gjk.evaluate(shape, -guess);
    if (st == GJK_INSIDE) {
        Epa epa;
        epa.initialize(&wk);
        const int es = epa.evaluate(gjk, -guess);
        if (es != EPA_FAILED) {
            V3 w0 = {0.f, 0.f, 0.f};
            for (unsigned i = 0; i < epa.result.rank; ++i) w0 += support(shape, wk.sv[epa.result.c[i]].d, 0) * epa.result.p[i];
            res.witnesses[0] = xform(r0, o0, w0);
            res.witnesses[1] = xform(r0, o0, w0 - epa.normal * epa.depth);
            res.normal = -epa.normal;
            res.distance = -epa.depth;
            return true;
        }
    }
    return false;
}

// btGjkEpaPenetrationDepthSolver::calcPenDepth
BSIM_HD bool calcPenDepth(Work& wk, const GjkShape& sa, const GjkShape& sb, const M3& rA, V3 oA, const M3& rB, V3 oB, V3& v, V3& wA, V3& wB)
{
    const V3 guessVectors[] = {
        safeNormalize(oB - oA),
        safeNormalize(oA - oB),
        V3{0, 0, 1}, V3{0, 1, 0}, V3{1, 0, 0}, V3{1, 1, 0}, V3{1, 1, 1}, V3{0, 1, 1}, V3{1, 0, 1},
    };
    for (int i = 0; i < 9; i++) {
        // simplexSolver.reset(): the Voronoi solver is not read again in the pair detector afterwards
        const V3 guessVector = guessVectors[i];
        Results results;
        if (epaPenetration(wk, sa, sb, rA, oA, rB, oB, guessVector, results)) {
            wA = results.witnesses[0];
            wB = results.witnesses[1];
            v = results.normal;
            return true;
        } else {
            if (epaDistance(wk, sa, sb, rA, oA, rB, oB, guessVector, results)) {
                wA = results.witnesses[0];
                wB = results.witnesses[1];
                v = results.normal;
                return false;
            }
        }
    }
    wA = {0.f, 0.f, 0.f};
    wB = {0.f, 0.f, 0.f};
    v = {0.f, 0.f, 0.f};
    return false;
}

// ---------------- btVoronoiSimplexSolver.cpp ----------------
enum { USED_A = 1, USED_B = 2, USED_C = 4, USED_D = 8 };
struct SubResult {   // btSubSimplexClosestResult
    V3 closest;
    unsigned used;
    float bc[4];
    bool degenerate;
    BSIM_HD void setBC(float a = 0.f, float b = 0.f, float c = 0.f, float d = 0.f) { bc[0] = a; bc[1] = b; bc[2] = c; bc[3] = d; }
    BSIM_HD void reset() { degenerate = false; setBC(); used = 0; }
    BSIM_HD bool isValid() const { return (bc[0] >= 0.f) && (bc[1] >= 0.f) && (bc[2] >= 0.f) && (bc[3] >= 0.f); }
};

// btVoronoiSimplexSolver::closestPtPointTriangle
BSIM_HD bool closestPtPointTriangle(V3 p, V3 a, V3 b, V3 c, SubResult& result)
{
    result.used = 0;
    const V3 ab = b - a;
    const V3 ac = c - a;
    const V3 ap = p - a;
    const float d1 = dot(ab, ap);
    const float d2 = dot(ac, ap);
    if (d1 <= 0.f && d2 <= 0.f) {
        result.closest = a;
        result.used = USED_A;
        result.setBC(1, 0, 0);
        return true;
    }
    const V3 bp = p - b;
    const float d3 = dot(ab, bp);
    const float d4 = dot(ac, bp);
    if (d3 >= 0.f && d4 <= d3) {
        result.closest = b;
        result.used = USED_B;
        result.setBC(0, 1, 0);
        return true;
    }
    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.f && d1 >= 0.f && d3 <= 0.f) {
        const float v = d1 / (d1 - d3);
        result.closest = a + ab * v;
        result.used = USED_A | USED_B;
        result.setBC(1 - v, v, 0);
        return true;
    }
    const V3 cp = p - c;
    const float d5 = dot(ab, cp);
    const float d6 = dot(ac, cp);
    if (d6 >= 0.f && d5 <= d6) {
        result.closest = c;
        result.used = USED_C;
        result.setBC(0, 0, 1);
        return true;
    }
    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.f && d2 >= 0.f && d6 <= 0.f) {
        const float w = d2 / (d2 - d6);
        result.closest = a + ac * w;
        result.used = USED_A | USED_C;
        result.setBC(1 - w, 0, w);
        return true;
    }
    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.f && (d4 - d3) >= 0.f && (d5 - d6) >= 0.f) {
        const float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        result.closest = b + (c - b) * w;
        result.used = USED_B | USED_C;
        result.setBC(0, 1 - w, w);
        return true;
    }
    const float denom = 1.f / (va + vb + vc);
    const float v = vb * denom;
    const float w = vc * denom;
    result.closest = a + ab * v + ac * w;
    result.used = USED_A | USED_B | USED_C;
    result.setBC(1 - v - w, v, w);
    return true;
}

// btVoronoiSimplexSolver::pointOutsideOfPlane (CATCH_DEGENERATE_TETRAHEDRON)
BSIM_HD int pointOutsideOfPlane(V3 p, V3 a, V3 b, V3 c, V3 d)
{
    const V3 normal = cross(b - a, c - a);
    const float signp = dot(p - a, normal);
    const float signd = dot(d - a, normal);
    if (signd * signd < (1e-4f * 1e-4f)) return -1;
    return signp * signd < 0.f;
}

// btVoronoiSimplexSolver::closestPtPointTetrahedron
BSIM_HD bool closestPtPointTetrahedron(V3 p, V3 a, V3 b, V3 c, V3 d, SubResult& finalResult)
{
    SubResult tempResult;
    tempResult.used = 0;
    finalResult.closest = p;
    finalResult.used = USED_A | USED_B | USED_C | USED_D;

    const int pointOutsideABC = pointOutsideOfPlane(p, a, b, c, d);
    const int pointOutsideACD = pointOutsideOfPlane(p, a, c, d, b);
    const int pointOutsideADB = pointOutsideOfPlane(p, a, d, b, c);
    const int pointOutsideBDC = pointOutsideOfPlane(p, b, d, c, a);

    if (pointOutsideABC < 0 || pointOutsideACD < 0 || pointOutsideADB < 0 || pointOutsideBDC < 0) {
        finalResult.degenerate = true;
        return false;
    }
    if (!pointOutsideABC && !pointOutsideACD && !pointOutsideADB && !pointOutsideBDC) return false;

    float bestSqDist = FLT_MAXV;
    if (pointOutsideABC) {
        closestPtPointTriangle(p, a, b, c, tempResult);
        const V3 q = tempResult.closest;
        const float sqDist = dot(q - p, q - p);
        if (sqDist < bestSqDist) {
            bestSqDist = sqDist;
            finalResult.closest = q;
            finalResult.used = (tempResult.used & USED_A) | (tempResult.used & USED_B) | (tempResult.used & USED_C);
            finalResult.setBC(tempResult.bc[0], tempResult.bc[1], tempResult.bc[2], 0);
        }
    }
    if (pointOutsideACD) {
        closestPtPointTriangle(p, a, c, d, tempResult);
        const V3 q = tempResult.closest;
        const float sqDist = dot(q - p, q - p);
        if (sqDist < bestSqDist) {
            bestSqDist = sqDist;
            finalResult.closest = q;
            finalResult.used = ((tempResult.used & USED_A) ? USED_A : 0) | ((tempResult.used & USED_B) ? USED_C : 0) |
                               ((tempResult.used & USED_C) ? USED_D : 0);
            finalResult.setBC(tempResult.bc[0], 0, tempResult.bc[1], tempResult.bc[2]);
        }
    }
    if (pointOutsideADB) {
        closestPtPointTriangle(p, a, d, b, tempResult);
        const V3 q = tempResult.closest;
        const float sqDist = dot(q - p, q - p);
        if (sqDist < bestSqDist) {
            bestSqDist = sqDist;
            finalResult.closest = q;
            finalResult.used = ((tempResult.used & USED_A) ? USED_A : 0) | ((tempResult.used & USED_C) ? USED_B : 0) |
                               ((tempResult.used & USED_B) ? USED_D : 0);
            finalResult.setBC(tempResult.bc[0], tempResult.bc[2], 0, tempResult.bc[1]);
        }
    }
    if (pointOutsideBDC) {
        closestPtPointTriangle(p, b, d, c, tempResult);
        const V3 q = tempResult.closest;
        const float sqDist = dot(q - p, q - p);
        if (sqDist < bestSqDist) {
            bestSqDist = sqDist;
            finalResult.closest = q;
            finalResult.used = ((tempResult.used & USED_A) ? USED_B : 0) | ((tempResult.used & USED_C) ? USED_C : 0) |
                               ((tempResult.used & USED_B) ? USED_D : 0);
            finalResult.setBC(0, tempResult.bc[0], tempResult.bc[2], tempResult.bc[1]);
        }
    }
    return true;
}

struct Voronoi {   // btVoronoiSimplexSolver
    int n;
    V3 W[5], P[5], Q[5];
    V3 cP1, cP2, cV, lastW;
    bool validClosest;
    SubResult bc;
    bool needsUpdate;

    BSIM_HD void removeVertex(int index)
    {
        n--;
        W[index] = W[n];
        P[index] = P[n];
        Q[index] = Q[n];
    }
    BSIM_HD void reduceVertices(unsigned used)
    {
        if ((n >= 4) && !(used & USED_D)) removeVertex(3);
        if ((n >= 3) && !(used & USED_C)) removeVertex(2);
        if ((n >= 2) && !(used & USED_B)) removeVertex(1);
        if ((n >= 1) && !(used & USED_A)) removeVertex(0);
    }
    BSIM_HD void reset()
    {
        validClosest = false;
        n = 0;
        needsUpdate = true;
        lastW = {LARGE_FLOAT, LARGE_FLOAT, LARGE_FLOAT};
        bc.reset();
    }
    BSIM_HD void addVertex(V3 w, V3 p, V3 q)
    {
        lastW = w;
        needsUpdate = true;
        W[n] = w;
        P[n] = p;
        Q[n] = q;
        n++;
    }
    BSIM_HD bool updateClosestVectorAndPoints()
    {
        if (needsUpdate) {
            bc.reset();
            needsUpdate = false;
            switch (n) {
                case 0: validClosest = false; break;
                case 1: {
                    cP1 = P[0];
                    cP2 = Q[0];
                    cV = cP1 - cP2;
                    bc.reset();
                    bc.setBC(1.f, 0.f, 0.f, 0.f);
                    validClosest = bc.isValid();
                    break;
                }
                case 2: {
                    const V3 from = W[0];
                    const V3 to = W[1];
                    const V3 p = {0.f, 0.f, 0.f};
                    V3 diff = p - from;
                    const V3 v = to - from;
                    float t = dot(v, diff);
                    if (t > 0) {
                        const float dotVV = dot(v, v);
                        if (t < dotVV) {
                            t /= dotVV;
                            diff -= v * t;
                            bc.used |= USED_A | USED_B;
                        } else {
                            t = 1;
                            diff -= v;
                            bc.used |= USED_B;
                        }
                    } else {
                        t = 0;
                        bc.used |= USED_A;
                    }
                    bc.setBC(1 - t, t);
                    cP1 = P[0] + (P[1] - P[0]) * t;
                    cP2 = Q[0] + (Q[1] - Q[0]) * t;
                    cV = cP1 - cP2;
                    reduceVertices(bc.used);
                    validClosest = bc.isValid();
                    break;
                }
                case 3: {
                    const V3 p = {0.f, 0.f, 0.f};
                    closestPtPointTriangle(p, W[0], W[1], W[2], bc);
                    cP1 = P[0] * bc.bc[0] + P[1] * bc.bc[1] + P[2] * bc.bc[2];
                    cP2 = Q[0] * bc.bc[0] + Q[1] * bc.bc[1] + Q[2] * bc.bc[2];
                    cV = cP1 - cP2;
                    reduceVertices(bc.used);
                    validClosest = bc.isValid();
                    break;
                }
                case 4: {
                    const V3 p = {0.f, 0.f, 0.f};
                    const bool hasSeparation = closestPtPointTetrahedron(p, W[0], W[1], W[2], W[3], bc);
                    if (hasSeparation) {
                        cP1 = P[0] * bc.bc[0] + P[1] * bc.bc[1] + P[2] * bc.bc[2] + P[3] * bc.bc[3];
                        cP2 = Q[0] * bc.bc[0] + Q[1] * bc.bc[1] + Q[2] * bc.bc[2] + Q[3] * bc.bc[3];
                        cV = cP1 - cP2;
                        reduceVertices(bc.used);
                    } else {
                        if (bc.degenerate) {
                            validClosest = false;
                        } else {
                            validClosest = true;
                            cV = {0.f, 0.f, 0.f};
                        }
                        break;
                    }
                    validClosest = bc.isValid();
                    break;
                }
                default: validClosest = false;
            }
        }
        return validClosest;
    }
    BSIM_HD bool closest(V3& v)
    {
        const bool succes = updateClosestVectorAndPoints();
        v = cV;
        return succes;
    }
    BSIM_HD bool fullSimplex() const { return n == 4; }
    BSIM_HD bool inSimplex(V3 w)
    {
        bool found = false;
        for (int i = 0; i < n; i++) {
            if (l2(w - W[i]) <= EQUAL_VERTEX_THRESHOLD) {   // m_simplexVectorW[i].distance2(w)
                found = true;
                break;
            }
        }
        if (veq(w, lastW)) return true;
        return found;
    }
    BSIM_HD void compute_points(V3& p1, V3& p2)
    {
        updateClosestVectorAndPoints();
        p1 = cP1;
        p2 = cP2;
    }
};

// getAabb of the shapes (virtual in Bullet):
//  Box:      btBoxShape::getAabb -> btTransformAabb(halfExtentsWithoutMargin, margin, t)
//  Triangle: btTriangleShape::getAabb -> btConvexInternalShape::getAabbSlow (localGetSupportingVertex, margin 0)
//  Sphere:   btSphereShape::getAabb, ROCKETSIM CHANGE: margin + 0.08
BSIM_HD void shapeAabb(const GjkShape& s, const M3& r, V3 o, V3& mn, V3& mx)
{
    if (s.type == SHAPE_BOX) {
        const V3 hm = s.h + V3{s.margin, s.margin, s.margin};
        const M3 absb = {vabs(r.r0), vabs(r.r1), vabs(r.r2)};
        const V3 extent = mul(absb, hm);
        mn = o - extent;
        mx = o + extent;
    } else if (s.type == SHAPE_TRIANGLE) {
        const float margin = s.margin;
        for (int i = 0; i < 3; i++) {
            V3 vec = {0.f, 0.f, 0.f};
            setAt(vec, i, 1.f);
            // btConvexInternalShape::localGetSupportingVertex: with margin 0 == without margin
            const V3 sv = triSup(s.t, vmulM(vec, r));
            V3 tmp = xform(r, o, sv);
            setAt(mx, i, at(tmp, i) + margin);
            setAt(vec, i, -1.f);
            tmp = xform(r, o, triSup(s.t, vmulM(vec, r)));
            setAt(mn, i, at(tmp, i) - margin);
        }
    } else {
        const float margin = s.margin + 0.08f;
        const V3 extent = {margin, margin, margin};
        mn = o - extent;
        mx = o + extent;
    }
}

} // namespace gjk

BSIM_HD_NOINLINE bool calcPenDepthNoInline(const gjk::GjkShape& sa, const gjk::GjkShape& sb, const M3& R, V3 oA_l,
                                           const M3& RB, V3 oB_l, V3& axis, V3& tmpPointOnA, V3& tmpPointOnB)
{
    gjk::Work wk;
    return gjk::calcPenDepth(wk, sa, sb, R, oA_l, RB, oB_l, axis, tmpPointOnA, tmpPointOnB);
}

// ---------------- btGjkPairDetector::getClosestPointsNonVirtual ----------------
// A = input.m_transformA (Ra, o), B = input.m_transformB (RB, oB). See the file header for the calling convention.
BSIM_HD_NOINLINE bool gjkPair(const gjk::GjkShape& sa, const M3& R, V3 o, const gjk::GjkShape& sb, const M3& RB, V3 oB,
                              float maxDist2, V3& normalOnB, V3& pointOnB, float& distanceOut)
{
    using namespace gjk;

    float distance = 0.f;
    V3 normalInB = {0.f, 0.f, 0.f};
    V3 pointOnA = {0.f, 0.f, 0.f}, pOnB = {0.f, 0.f, 0.f};
    const V3 positionOffset = (o + oB) * 0.5f;
    const V3 oA_l = o - positionOffset;
    const V3 oB_l = oB - positionOffset;
    const float mA = sa.margin;   // m_marginA = objectA->getMargin()
    const float mB = sb.margin;

    int curIter = 0;
    const int gGjkMaxIter = 1000;
    V3 axis = {0.f, 1.f, 0.f};   // m_cachedSeparatingAxis
    bool isValid = false;
    bool checkSimplex = false;
    const bool checkPenetration = true;
    int degenerateSimplex = 0;

    {
        float squaredDistance = LARGE_FLOAT;
        float delta = 0.f;
        const float margin = mA + mB;
        Voronoi simplex;
        simplex.cP1 = simplex.cP2 = simplex.cV = V3{0.f, 0.f, 0.f};
        simplex.reset();

        while (true) {
            const V3 sepA = vmulM(-axis, R);
            const V3 sepB = vmulM(axis, RB);
            const V3 pInA = supNoMargin(sa, sepA);
            const V3 qInB = supNoMargin(sb, sepB);
            const V3 pWorld = xform(R, oA_l, pInA);
            const V3 qWorld = xform(RB, oB_l, qInB);
            const V3 w = pWorld - qWorld;
            delta = dot(axis, w);

            if ((delta > 0.f) && (delta * delta > squaredDistance * maxDist2)) {
                degenerateSimplex = 10;
                checkSimplex = true;
                break;
            }
            if (simplex.inSimplex(w)) {
                degenerateSimplex = 1;
                checkSimplex = true;
                break;
            }
            const float f0 = squaredDistance - delta;
            const float f1 = squaredDistance * REL_ERROR2;
            if (f0 <= f1) {
                degenerateSimplex = (f0 <= 0.f) ? 2 : 11;
                checkSimplex = true;
                break;
            }
            simplex.addVertex(w, pWorld, qWorld);
            V3 newAxis;
            if (!simplex.closest(newAxis)) {
                degenerateSimplex = 3;
                checkSimplex = true;
                break;
            }
            if (l2(newAxis) < REL_ERROR2) {
                axis = newAxis;
                degenerateSimplex = 6;
                checkSimplex = true;
                break;
            }
            const float previousSquaredDistance = squaredDistance;
            squaredDistance = l2(newAxis);
            if (previousSquaredDistance - squaredDistance <= SIMD_EPS * previousSquaredDistance) {
                checkSimplex = true;
                degenerateSimplex = 12;
                break;
            }
            axis = newAxis;
            if (curIter++ > gGjkMaxIter) break;
            if (simplex.fullSimplex()) {
                degenerateSimplex = 13;
                break;
            }
        }

        if (checkSimplex) {
            simplex.compute_points(pointOnA, pOnB);
            normalInB = axis;
            const float lenSqr = l2(axis);
            if ((double)lenSqr < 0.0001) degenerateSimplex = 5;   // comparison in double as in Bullet
            if (lenSqr > SIMD_EPS * SIMD_EPS) {
                const float rlen = 1.f / sqrtf(lenSqr);
                normalInB *= rlen;
                const float s = sqrtf(squaredDistance);
                pointOnA -= axis * (mA / s);
                pOnB += axis * (mB / s);
                distance = ((1.f / rlen) - margin);
                isValid = true;
            }
        }

        const bool catchDegeneratePenetrationCase =
            (degenerateSimplex != 0 && ((double)(distance + margin) < 0.01));

        if (checkPenetration && (!isValid || catchDegeneratePenetrationCase)) {
            V3 tmpPointOnA, tmpPointOnB;
            axis = {0.f, 0.f, 0.f};
            const bool isValid2 = calcPenDepthNoInline(sa, sb, R, oA_l, RB, oB_l, axis, tmpPointOnA, tmpPointOnB);
            if (isValid2) {
                V3 tmpNormalInB = tmpPointOnB - tmpPointOnA;
                float lenSqr = l2(tmpNormalInB);
                if (lenSqr <= (SIMD_EPS * SIMD_EPS)) {
                    tmpNormalInB = axis;
                    lenSqr = l2(axis);
                }
                if (lenSqr > (SIMD_EPS * SIMD_EPS)) {
                    tmpNormalInB = vdiv(tmpNormalInB, sqrtf(lenSqr));
                    const float distance2 = -ln(tmpPointOnA - tmpPointOnB);
                    if (!isValid || (distance2 < distance)) {
                        distance = distance2;
                        pointOnA = tmpPointOnA;
                        pOnB = tmpPointOnB;
                        normalInB = tmpNormalInB;
                        isValid = true;
                    }
                }
            } else {
                if (l2(axis) > 0.f) {
                    const float distance2 = ln(tmpPointOnA - tmpPointOnB) - margin;
                    if (!isValid || (distance2 < distance)) {
                        distance = distance2;
                        pointOnA = tmpPointOnA;
                        pOnB = tmpPointOnB;
                        pointOnA -= axis * mA;
                        pOnB += axis * mB;
                        normalInB = btNormalize(axis);
                        isValid = true;
                    }
                }
            }
        }
    }

    if (isValid && ((distance < 0) || (distance * distance < maxDist2))) {
        // m_fixContactNormalDirection: AABB centres (btBoxShape::getAabb -> btTransformAabb, triangle: getAabbSlow)
        V3 aabbMin, aabbMax;
        shapeAabb(sa, R, oA_l, aabbMin, aabbMax);
        const V3 posA = (aabbMax + aabbMin) * 0.5f;
        shapeAabb(sb, RB, oB_l, aabbMin, aabbMax);
        const V3 posB = (aabbMin + aabbMax) * 0.5f;
        const V3 diff = posA - posB;
        if (dot(diff, normalInB) < 0.f) normalInB *= -1.f;

        normalOnB = normalInB;
        pointOnB = pOnB + positionOffset;
        distanceOut = distance;
        return true;
    }
    return false;
}

// Thin wrapper: box (A, world transform R/o) against triangle (B, margin 0, transformB = identity)
BSIM_HD bool gjkBoxTri(const M3& R, V3 o, V3 hImpl, float marginA, V3 t0, V3 t1, V3 t2, float maxDist2,
                     V3& normalOnB, V3& pointOnB, float& distance)
{
    gjk::GjkShape a, b;
    a.type = gjk::SHAPE_BOX;
    a.h = hImpl;
    a.margin = marginA;
    b.type = gjk::SHAPE_TRIANGLE;
    b.h = {0.f, 0.f, 0.f};
    b.margin = 0.f;
    b.t[0] = t0;
    b.t[1] = t1;
    b.t[2] = t2;
    return gjkPair(a, R, o, b, identity3(), V3{0.f, 0.f, 0.f}, maxDist2, normalOnB, pointOnB, distance);
}

// Helpers for building the shapes
BSIM_HD gjk::GjkShape gjkBox(V3 hImpl, float margin)
{
    gjk::GjkShape s;
    s.type = gjk::SHAPE_BOX;
    s.h = hImpl;
    s.margin = margin;
    s.t[0] = s.t[1] = s.t[2] = V3{0.f, 0.f, 0.f};
    return s;
}
// btSphereShape(radius): implicit dimension x = radius, margin = radius
BSIM_HD gjk::GjkShape gjkSphere(float radius)
{
    gjk::GjkShape s;
    s.type = gjk::SHAPE_SPHERE;
    s.h = {radius, 0.f, 0.f};
    s.margin = radius;
    s.t[0] = s.t[1] = s.t[2] = V3{0.f, 0.f, 0.f};
    return s;
}

} // namespace bsim
