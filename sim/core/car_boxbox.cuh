// Bathysphere sim – box against box (car against car): port of btBoxBoxDetector (dBoxBox2) from Bullet 3.24.
//
// ORIGIN AND LICENCE
//  Close port of BulletCollision/CollisionDispatch/btBoxBoxDetector.cpp in RocketSim's Bullet 3.24
//  (third_party/RocketSim/libsrc/bullet3-3.24). Altered version: no virtual calls, contacts go into fixed
//  arrays instead of btDiscreteCollisionDetectorInterface::Result, GPU-capable (no dynamic memory, no recursion).
//
//  Box-Box collision detection re-distributed under the ZLib license with permission from Russell L. Smith.
//  Original version is from Open Dynamics Engine, Copyright (C) 2001,2002 Russell L. Smith. All rights reserved.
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
// CALLING CONVENTION (btBoxBoxCollisionAlgorithm::processCollision -> btBoxBoxDetector::getClosestPoints)
//  boxBoxContacts(R0, o0, he0, R1, o1, he1, maxDist2, normalOnB[4], pointOnB[4], depth[4])
//    R0, o0, he0  box of the algorithm's body0 (input.m_transformA, rows of the btMatrix3x3), he = getHalfExtentsWithMargin()
//    R1, o1, he1  box of body1 (input.m_transformB)
//    maxDist2     not evaluated, as in Bullet (the algorithm sets BT_LARGE_FLOAT, dBoxBox2 does not read it)
//  Returns: number of addContactPoint calls (0..4) in Bullet order; normalOnB/pointOnB/depth exactly as
//  Bullet passes them to addContactPoint (normalOnB = -normal, depth negative on penetration).
//
// ACCURACY
//  Host: bit-identical (same scalar operations in the same order, atan2f of the MSVC CRT as in Bullet).
//  Device: atan2f of the CUDA math library may differ in the last bit (only selection in cullPoints2 with > 4 points);
//  without --fmad=false nvcc contracts a*b+c into FMA.
#pragma once
#include "vmath.cuh"

namespace bsim {
namespace bb {

constexpr float BB_EPS = 1.192092896e-07f;     // SIMD_EPSILON
constexpr float BB_LARGE = 1e18f;              // BT_LARGE_FLOAT
constexpr float BB_INF = 3.402823466e+38f;     // dInfinity = FLT_MAX
constexpr float M__PI = 3.14159265f;

// btBoxBoxDetector.cpp: dDOTpq and variants
BSIM_HD float dDOTpq(const float* a, const float* b, int p, int q) { return a[0] * b[0] + a[p] * b[q] + a[2 * p] * b[2 * q]; }
BSIM_HD float dDOT(const float* a, const float* b) { return dDOTpq(a, b, 1, 1); }
BSIM_HD float dDOT44(const float* a, const float* b) { return dDOTpq(a, b, 4, 4); }
BSIM_HD float dDOT41(const float* a, const float* b) { return dDOTpq(a, b, 4, 1); }
BSIM_HD float dDOT14(const float* a, const float* b) { return dDOTpq(a, b, 1, 4); }

// btBoxBoxDetector.cpp: dLineClosestApproach
BSIM_HD void dLineClosestApproach(const float* pa, const float* ua, const float* pb, const float* ub, float* alpha, float* beta)
{
    float p[3];
    p[0] = pb[0] - pa[0];
    p[1] = pb[1] - pa[1];
    p[2] = pb[2] - pa[2];
    const float uaub = dDOT(ua, ub);
    const float q1 = dDOT(ua, p);
    const float q2 = -dDOT(ub, p);
    float d = 1 - uaub * uaub;
    if (d <= 0.0001f) {
        *alpha = 0;
        *beta = 0;
    } else {
        d = 1.f / d;
        *alpha = (q1 + uaub * q2) * d;
        *beta = (uaub * q1 + q2) * d;
    }
}

// btBoxBoxDetector.cpp: intersectRectQuad2
BSIM_HD int intersectRectQuad2(float h[2], float p[8], float ret[16])
{
    int nq = 4, nr = 0;
    float buffer[16];
    float* q = p;
    float* r = ret;
    for (int dir = 0; dir <= 1; dir++) {
        for (int sign = -1; sign <= 1; sign += 2) {
            float* pq = q;
            float* pr = r;
            nr = 0;
            for (int i = nq; i > 0; i--) {
                if (sign * pq[dir] < h[dir]) {
                    pr[0] = pq[0];
                    pr[1] = pq[1];
                    pr += 2;
                    nr++;
                    if (nr & 8) {
                        q = r;
                        goto done;
                    }
                }
                float* nextq = (i > 1) ? pq + 2 : q;
                if ((sign * pq[dir] < h[dir]) ^ (sign * nextq[dir] < h[dir])) {
                    pr[1 - dir] = pq[1 - dir] + (nextq[1 - dir] - pq[1 - dir]) /
                                                    (nextq[dir] - pq[dir]) * (sign * h[dir] - pq[dir]);
                    pr[dir] = sign * h[dir];
                    pr += 2;
                    nr++;
                    if (nr & 8) {
                        q = r;
                        goto done;
                    }
                }
                pq += 2;
            }
            q = r;
            r = (q == ret) ? buffer : ret;
            nq = nr;
        }
    }
done:
    if (q != ret)
        for (int k = 0; k < nr * 2; k++) ret[k] = q[k];   // memcpy
    return nr;
}

// btBoxBoxDetector.cpp: cullPoints2
BSIM_HD void cullPoints2(int n, float p[], int m, int i0, int iret[])
{
    int i, j;
    float a, cx, cy, q;
    if (n == 1) {
        cx = p[0];
        cy = p[1];
    } else if (n == 2) {
        cx = 0.5f * (p[0] + p[2]);
        cy = 0.5f * (p[1] + p[3]);
    } else {
        a = 0;
        cx = 0;
        cy = 0;
        for (i = 0; i < (n - 1); i++) {
            q = p[i * 2] * p[i * 2 + 3] - p[i * 2 + 2] * p[i * 2 + 1];
            a += q;
            cx += q * (p[i * 2] + p[i * 2 + 2]);
            cy += q * (p[i * 2 + 1] + p[i * 2 + 3]);
        }
        q = p[n * 2 - 2] * p[1] - p[0] * p[n * 2 - 1];
        if (fabsf(a + q) > BB_EPS)
            a = 1.f / (3.0f * (a + q));
        else
            a = BB_LARGE;
        cx = a * (cx + q * (p[n * 2 - 2] + p[0]));
        cy = a * (cy + q * (p[n * 2 - 1] + p[1]));
    }
    float A[8];
    for (i = 0; i < n; i++) A[i] = atan2f(p[i * 2 + 1] - cy, p[i * 2] - cx);
    int avail[8];
    for (i = 0; i < n; i++) avail[i] = 1;
    avail[i0] = 0;
    iret[0] = i0;
    iret++;
    for (j = 1; j < m; j++) {
        a = float(j) * (2 * M__PI / m) + A[i0];
        if (a > M__PI) a -= 2 * M__PI;
        float maxdiff = 1e9f, diff;
        *iret = i0;
        for (i = 0; i < n; i++) {
            if (avail[i]) {
                diff = fabsf(A[i] - a);
                if (diff > M__PI) diff = 2 * M__PI - diff;
                if (diff < maxdiff) {
                    maxdiff = diff;
                    *iret = i;
                }
            }
        }
        avail[*iret] = 0;
        iret++;
    }
}

// Output instead of Result::addContactPoint
struct Out {
    V3* n;
    V3* p;
    float* d;
    int count;
    BSIM_HD void add(const float* normal, const float* pt, float depth)
    {
        if (count < 4) {
            n[count] = {-normal[0], -normal[1], -normal[2]};
            p[count] = {pt[0], pt[1], pt[2]};
            d[count] = depth;
        }
        count++;
    }
};

// btBoxBoxDetector.cpp: dBoxBox2 (maxc = 4)
BSIM_HD int dBoxBox2(const float* p1, const float* R1, const float* side1, const float* p2, const float* R2,
                   const float* side2, float* normal, float* depth, int maxc, Out& output)
{
    const float fudge_factor = 1.05f;
    float p[3], pp[3], normalC[3] = {0.f, 0.f, 0.f};
    const float* normalR = 0;
    float A[3], B[3], R11, R12, R13, R21, R22, R23, R31, R32, R33, Q11, Q12, Q13, Q21, Q22, Q23, Q31, Q32, Q33, s, s2, l;
    int i, j, invert_normal, code;

    p[0] = p2[0] - p1[0];
    p[1] = p2[1] - p1[1];
    p[2] = p2[2] - p1[2];
    pp[0] = dDOT41(R1 + 0, p);   // dMULTIPLY1_331
    pp[1] = dDOT41(R1 + 1, p);
    pp[2] = dDOT41(R1 + 2, p);

    A[0] = side1[0] * 0.5f;
    A[1] = side1[1] * 0.5f;
    A[2] = side1[2] * 0.5f;
    B[0] = side2[0] * 0.5f;
    B[1] = side2[1] * 0.5f;
    B[2] = side2[2] * 0.5f;

    R11 = dDOT44(R1 + 0, R2 + 0);
    R12 = dDOT44(R1 + 0, R2 + 1);
    R13 = dDOT44(R1 + 0, R2 + 2);
    R21 = dDOT44(R1 + 1, R2 + 0);
    R22 = dDOT44(R1 + 1, R2 + 1);
    R23 = dDOT44(R1 + 1, R2 + 2);
    R31 = dDOT44(R1 + 2, R2 + 0);
    R32 = dDOT44(R1 + 2, R2 + 1);
    R33 = dDOT44(R1 + 2, R2 + 2);

    Q11 = fabsf(R11);
    Q12 = fabsf(R12);
    Q13 = fabsf(R13);
    Q21 = fabsf(R21);
    Q22 = fabsf(R22);
    Q23 = fabsf(R23);
    Q31 = fabsf(R31);
    Q32 = fabsf(R32);
    Q33 = fabsf(R33);

#define BSIM_BB_TST(expr1, expr2, norm, cc) \
    s2 = fabsf(expr1) - (expr2);           \
    if (s2 > 0) return 0;                  \
    if (s2 > s) {                          \
        s = s2;                            \
        normalR = norm;                    \
        invert_normal = ((expr1) < 0);     \
        code = (cc);                       \
    }

    s = -BB_INF;
    invert_normal = 0;
    code = 0;

    BSIM_BB_TST(pp[0], (A[0] + B[0] * Q11 + B[1] * Q12 + B[2] * Q13), R1 + 0, 1);
    BSIM_BB_TST(pp[1], (A[1] + B[0] * Q21 + B[1] * Q22 + B[2] * Q23), R1 + 1, 2);
    BSIM_BB_TST(pp[2], (A[2] + B[0] * Q31 + B[1] * Q32 + B[2] * Q33), R1 + 2, 3);

    BSIM_BB_TST(dDOT41(R2 + 0, p), (A[0] * Q11 + A[1] * Q21 + A[2] * Q31 + B[0]), R2 + 0, 4);
    BSIM_BB_TST(dDOT41(R2 + 1, p), (A[0] * Q12 + A[1] * Q22 + A[2] * Q32 + B[1]), R2 + 1, 5);
    BSIM_BB_TST(dDOT41(R2 + 2, p), (A[0] * Q13 + A[1] * Q23 + A[2] * Q33 + B[2]), R2 + 2, 6);
#undef BSIM_BB_TST

#define BSIM_BB_TST(expr1, expr2, n1, n2, n3, cc)          \
    s2 = fabsf(expr1) - (expr2);                         \
    if (s2 > BB_EPS) return 0;                           \
    l = sqrtf((n1) * (n1) + (n2) * (n2) + (n3) * (n3));  \
    if (l > BB_EPS) {                                    \
        s2 /= l;                                         \
        if (s2 * fudge_factor > s) {                     \
            s = s2;                                      \
            normalR = 0;                                 \
            normalC[0] = (n1) / l;                       \
            normalC[1] = (n2) / l;                       \
            normalC[2] = (n3) / l;                       \
            invert_normal = ((expr1) < 0);               \
            code = (cc);                                 \
        }                                                \
    }

    const float fudge2(1.0e-5f);
    Q11 += fudge2;
    Q12 += fudge2;
    Q13 += fudge2;
    Q21 += fudge2;
    Q22 += fudge2;
    Q23 += fudge2;
    Q31 += fudge2;
    Q32 += fudge2;
    Q33 += fudge2;

    BSIM_BB_TST(pp[2] * R21 - pp[1] * R31, (A[1] * Q31 + A[2] * Q21 + B[1] * Q13 + B[2] * Q12), 0, -R31, R21, 7);
    BSIM_BB_TST(pp[2] * R22 - pp[1] * R32, (A[1] * Q32 + A[2] * Q22 + B[0] * Q13 + B[2] * Q11), 0, -R32, R22, 8);
    BSIM_BB_TST(pp[2] * R23 - pp[1] * R33, (A[1] * Q33 + A[2] * Q23 + B[0] * Q12 + B[1] * Q11), 0, -R33, R23, 9);

    BSIM_BB_TST(pp[0] * R31 - pp[2] * R11, (A[0] * Q31 + A[2] * Q11 + B[1] * Q23 + B[2] * Q22), R31, 0, -R11, 10);
    BSIM_BB_TST(pp[0] * R32 - pp[2] * R12, (A[0] * Q32 + A[2] * Q12 + B[0] * Q23 + B[2] * Q21), R32, 0, -R12, 11);
    BSIM_BB_TST(pp[0] * R33 - pp[2] * R13, (A[0] * Q33 + A[2] * Q13 + B[0] * Q22 + B[1] * Q21), R33, 0, -R13, 12);

    BSIM_BB_TST(pp[1] * R11 - pp[0] * R21, (A[0] * Q21 + A[1] * Q11 + B[1] * Q33 + B[2] * Q32), -R21, R11, 0, 13);
    BSIM_BB_TST(pp[1] * R12 - pp[0] * R22, (A[0] * Q22 + A[1] * Q12 + B[0] * Q33 + B[2] * Q31), -R22, R12, 0, 14);
    BSIM_BB_TST(pp[1] * R13 - pp[0] * R23, (A[0] * Q23 + A[1] * Q13 + B[0] * Q32 + B[1] * Q31), -R23, R13, 0, 15);
#undef BSIM_BB_TST

    if (!code) return 0;

    if (normalR) {
        normal[0] = normalR[0];
        normal[1] = normalR[4];
        normal[2] = normalR[8];
    } else {
        normal[0] = dDOT(R1 + 0, normalC);   // dMULTIPLY0_331
        normal[1] = dDOT(R1 + 4, normalC);
        normal[2] = dDOT(R1 + 8, normalC);
    }
    if (invert_normal) {
        normal[0] = -normal[0];
        normal[1] = -normal[1];
        normal[2] = -normal[2];
    }
    *depth = -s;

    if (code > 6) {
        // edge against edge
        float pa[3];
        float sign;
        for (i = 0; i < 3; i++) pa[i] = p1[i];
        for (j = 0; j < 3; j++) {
            sign = (dDOT14(normal, R1 + j) > 0) ? 1.0f : -1.0f;
            for (i = 0; i < 3; i++) pa[i] += sign * A[j] * R1[i * 4 + j];
        }
        float pb[3];
        for (i = 0; i < 3; i++) pb[i] = p2[i];
        for (j = 0; j < 3; j++) {
            sign = (dDOT14(normal, R2 + j) > 0) ? -1.0f : 1.0f;
            for (i = 0; i < 3; i++) pb[i] += sign * B[j] * R2[i * 4 + j];
        }
        float alpha, beta;
        float ua[3], ub[3];
        for (i = 0; i < 3; i++) ua[i] = R1[((code)-7) / 3 + i * 4];
        for (i = 0; i < 3; i++) ub[i] = R2[((code)-7) % 3 + i * 4];
        dLineClosestApproach(pa, ua, pb, ub, &alpha, &beta);
        for (i = 0; i < 3; i++) pa[i] += ua[i] * alpha;
        for (i = 0; i < 3; i++) pb[i] += ub[i] * beta;
        output.add(normal, pb, -*depth);   // USE_CENTER_POINT not defined
        return 1;
    }

    // face against something
    const float *Ra, *Rb, *pa, *pb, *Sa, *Sb;
    if (code <= 3) {
        Ra = R1; Rb = R2; pa = p1; pb = p2; Sa = A; Sb = B;
    } else {
        Ra = R2; Rb = R1; pa = p2; pb = p1; Sa = B; Sb = A;
    }
    float normal2[3], nr[3], anr[3];
    if (code <= 3) {
        normal2[0] = normal[0];
        normal2[1] = normal[1];
        normal2[2] = normal[2];
    } else {
        normal2[0] = -normal[0];
        normal2[1] = -normal[1];
        normal2[2] = -normal[2];
    }
    nr[0] = dDOT41(Rb + 0, normal2);   // dMULTIPLY1_331
    nr[1] = dDOT41(Rb + 1, normal2);
    nr[2] = dDOT41(Rb + 2, normal2);
    anr[0] = fabsf(nr[0]);
    anr[1] = fabsf(nr[1]);
    anr[2] = fabsf(nr[2]);

    int lanr, a1, a2;
    if (anr[1] > anr[0]) {
        if (anr[1] > anr[2]) { a1 = 0; lanr = 1; a2 = 2; }
        else { a1 = 0; a2 = 1; lanr = 2; }
    } else {
        if (anr[0] > anr[2]) { lanr = 0; a1 = 1; a2 = 2; }
        else { a1 = 0; a2 = 1; lanr = 2; }
    }

    float center[3];
    if (nr[lanr] < 0) {
        for (i = 0; i < 3; i++) center[i] = pb[i] - pa[i] + Sb[lanr] * Rb[i * 4 + lanr];
    } else {
        for (i = 0; i < 3; i++) center[i] = pb[i] - pa[i] - Sb[lanr] * Rb[i * 4 + lanr];
    }

    int codeN, code1, code2;
    if (code <= 3) codeN = code - 1;
    else codeN = code - 4;
    if (codeN == 0) { code1 = 1; code2 = 2; }
    else if (codeN == 1) { code1 = 0; code2 = 2; }
    else { code1 = 0; code2 = 1; }

    float quad[8];
    float c1, c2, m11, m12, m21, m22;
    c1 = dDOT14(center, Ra + code1);
    c2 = dDOT14(center, Ra + code2);
    m11 = dDOT44(Ra + code1, Rb + a1);
    m12 = dDOT44(Ra + code1, Rb + a2);
    m21 = dDOT44(Ra + code2, Rb + a1);
    m22 = dDOT44(Ra + code2, Rb + a2);
    {
        const float k1 = m11 * Sb[a1];
        const float k2 = m21 * Sb[a1];
        const float k3 = m12 * Sb[a2];
        const float k4 = m22 * Sb[a2];
        quad[0] = c1 - k1 - k3;
        quad[1] = c2 - k2 - k4;
        quad[2] = c1 - k1 + k3;
        quad[3] = c2 - k2 + k4;
        quad[4] = c1 + k1 + k3;
        quad[5] = c2 + k2 + k4;
        quad[6] = c1 + k1 - k3;
        quad[7] = c2 + k2 - k4;
    }
    float rect[2];
    rect[0] = Sa[code1];
    rect[1] = Sa[code2];

    float ret[16];
    const int n = intersectRectQuad2(rect, quad, ret);
    if (n < 1) return 0;

    float point[3 * 8];
    float dep[8];
    const float det1 = 1.f / (m11 * m22 - m12 * m21);
    m11 *= det1;
    m12 *= det1;
    m21 *= det1;
    m22 *= det1;
    int cnum = 0;
    for (j = 0; j < n; j++) {
        const float k1 = m22 * (ret[j * 2] - c1) - m12 * (ret[j * 2 + 1] - c2);
        const float k2 = -m21 * (ret[j * 2] - c1) + m11 * (ret[j * 2 + 1] - c2);
        for (i = 0; i < 3; i++) point[cnum * 3 + i] = center[i] + k1 * Rb[i * 4 + a1] + k2 * Rb[i * 4 + a2];
        dep[cnum] = Sa[codeN] - dDOT(normal2, point + cnum * 3);
        if (dep[cnum] >= 0) {
            ret[cnum * 2] = ret[j * 2];
            ret[cnum * 2 + 1] = ret[j * 2 + 1];
            cnum++;
        }
    }
    if (cnum < 1) return 0;

    if (maxc > cnum) maxc = cnum;
    if (maxc < 1) maxc = 1;

    if (cnum <= maxc) {
        if (code < 4) {
            for (j = 0; j < cnum; j++) {
                float piw[3];
                for (i = 0; i < 3; i++) piw[i] = point[j * 3 + i] + pa[i];
                output.add(normal, piw, -dep[j]);
            }
        } else {
            for (j = 0; j < cnum; j++) {
                float piw[3];
                for (i = 0; i < 3; i++) piw[i] = point[j * 3 + i] + pa[i] - normal[i] * dep[j];
                output.add(normal, piw, -dep[j]);
            }
        }
    } else {
        int i1 = 0;
        float maxdepth = dep[0];
        for (i = 1; i < cnum; i++) {
            if (dep[i] > maxdepth) {
                maxdepth = dep[i];
                i1 = i;
            }
        }
        int iret[8];
        cullPoints2(cnum, ret, maxc, i1, iret);
        for (j = 0; j < maxc; j++) {
            float piw[3];
            for (i = 0; i < 3; i++) piw[i] = point[iret[j] * 3 + i] + pa[i];
            if (code < 4) {
                output.add(normal, piw, -dep[iret[j]]);
            } else {
                // btVector3: posInWorld - normal * dep
                float q[3];
                for (i = 0; i < 3; i++) q[i] = piw[i] - normal[i] * dep[iret[j]];
                output.add(normal, q, -dep[iret[j]]);
            }
        }
        cnum = maxc;
    }
    return cnum;
}

} // namespace bb

// btBoxBoxDetector::getClosestPoints. he = getHalfExtentsWithMargin(). See the file header.
BSIM_HD_NOINLINE int boxBoxContacts(const M3& R0, V3 o0, V3 he0, const M3& R1, V3 o1, V3 he1, float maxDist2,
                                    V3 normalOnB[4], V3 pointOnB[4], float depth[4])
{
    (void)maxDist2;
    // dMatrix3: R[row*4 + column] = basis[row][column]
    const float Ra[12] = {R0.r0.x, R0.r0.y, R0.r0.z, 0.f, R0.r1.x, R0.r1.y, R0.r1.z, 0.f, R0.r2.x, R0.r2.y, R0.r2.z, 0.f};
    const float Rb[12] = {R1.r0.x, R1.r0.y, R1.r0.z, 0.f, R1.r1.x, R1.r1.y, R1.r1.z, 0.f, R1.r2.x, R1.r2.y, R1.r2.z, 0.f};
    const float p1[3] = {o0.x, o0.y, o0.z};
    const float p2[3] = {o1.x, o1.y, o1.z};
    const float s1[3] = {2.f * he0.x, 2.f * he0.y, 2.f * he0.z};   // 2.f * getHalfExtentsWithMargin()
    const float s2[3] = {2.f * he1.x, 2.f * he1.y, 2.f * he1.z};
    float normal[3];
    float dpt;
    bb::Out out;
    out.n = normalOnB;
    out.p = pointOnB;
    out.d = depth;
    out.count = 0;
    bb::dBoxBox2(p1, Ra, s1, p2, Rb, s2, normal, &dpt, 4, out);
    return out.count;
}

} // namespace bsim
