// Bathysphere sim – vector math (original code).
// Convention: right-handed, X forward at yaw 0, Y right... as in RocketSim: X/Y floor, Z up.
// Rotations as a 3x3 matrix with columns forward/right/up (like RocketSim RotMat) or as a quaternion (x,y,z,w).
#pragma once
#include <cmath>
#if !defined(__CUDA_ARCH__)
#include <xmmintrin.h>
#endif

// per-phase timing (only in the BSIM_PROF profiling build on the GPU; otherwise empty and without effect on the results)
#if defined(BSIM_PROF) && defined(__CUDACC__)
__device__ unsigned long long g_bsimProf[24];
__device__ long long g_bsimLast[1 << 16];
#endif
#if defined(BSIM_PROF) && defined(__CUDA_ARCH__)
__device__ __forceinline__ void bsimPMark(int id)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const long long now = clock64();
    if (id >= 0) atomicAdd(&g_bsimProf[id], (unsigned long long)(now - g_bsimLast[t & 0xffff]));
    g_bsimLast[t & 0xffff] = now;
}
#define BSIM_PMARK(id) bsimPMark(id)
#else
#define BSIM_PMARK(id) ((void)0)
#endif

#if defined(__CUDACC__) && defined(__CUDA_ARCH__)
#define BSIM_HD __host__ __device__ __forceinline__
#define BSIM_HD_NOINLINE __host__ __device__ __noinline__
#elif defined(__CUDACC__)
// nvcc host pass: no __forceinline__, otherwise MSVC inlines the whole physics tree (>11 GB, hours)
#define BSIM_HD __host__ __device__ inline
#define BSIM_HD_NOINLINE __host__ __device__ __noinline__
#else
#define BSIM_HD inline
#define BSIM_HD_NOINLINE inline
#endif

namespace bsim {

struct V3 {
    float x, y, z;
};

BSIM_HD V3 v3(float x, float y, float z) { return {x, y, z}; }
BSIM_HD V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
BSIM_HD V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
BSIM_HD V3 operator-(V3 a) { return {-a.x, -a.y, -a.z}; }
BSIM_HD V3 operator*(V3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
BSIM_HD V3 operator*(float s, V3 a) { return {a.x * s, a.y * s, a.z * s}; }
BSIM_HD V3 operator*(V3 a, V3 b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
BSIM_HD V3 operator/(V3 a, float s) { return {a.x / s, a.y / s, a.z / s}; }
BSIM_HD V3& operator+=(V3& a, V3 b) { a.x += b.x; a.y += b.y; a.z += b.z; return a; }
BSIM_HD V3& operator-=(V3& a, V3 b) { a.x -= b.x; a.y -= b.y; a.z -= b.z; return a; }
BSIM_HD V3& operator*=(V3& a, float s) { a.x *= s; a.y *= s; a.z *= s; return a; }
BSIM_HD float dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
BSIM_HD V3 cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
BSIM_HD float len2(V3 a) { return dot(a, a); }
BSIM_HD float len(V3 a) { return sqrtf(dot(a, a)); }
BSIM_HD V3 zero3() { return {0.f, 0.f, 0.f}; }
BSIM_HD bool isZero(V3 a) { return a.x == 0.f && a.y == 0.f && a.z == 0.f; }
BSIM_HD V3 normalized(V3 a) { return a * (1.f / len(a)); }
// like btVector3::safeNormalize: length 0 -> (1,0,0); division done as in Bullet, by multiplying with the reciprocal
BSIM_HD V3 safeNormalized(V3 a)
{
    const float l2 = len2(a);
    if (l2 >= 1.1920929e-7f * 1.1920929e-7f) return a * (1.f / sqrtf(l2));
    return {1.f, 0.f, 0.f};
}
// component-wise division (RocketSim Vec::operator/(float), not Bullet)
BSIM_HD V3 divc(V3 a, float s) { return {a.x / s, a.y / s, a.z / s}; }

// btVector3::normalize() on the SSE path (RocketSim/Bullet under MSVC x64: BT_USE_SSE_IN_API): reciprocal sqrt estimate
// _mm_rsqrt_ss plus one Newton step. The estimate is CPU-dependent (differs between Intel/AMD) -> on the host
// the same instruction (bit-identical to RocketSim on the same CPU), on the GPU rsqrtf (differs in the last bit).
BSIM_HD float btRsqrtNR(float x)
{
#if defined(__CUDA_ARCH__)
    const float y = rsqrtf(x);
#else
    const float y = _mm_cvtss_f32(_mm_rsqrt_ss(_mm_set_ss(x)));
#endif
    float vd = x * 0.5f;
    vd = vd * y;
    vd = vd * y;
    return y * (1.5f - vd);
}
BSIM_HD V3 btNormalize(V3 a)
{
    const float l2 = (a.x * a.x + a.y * a.y) + a.z * a.z;
    return a * btRsqrtNR(l2);
}

// 3x3 matrix, rows r0..r2 (m[i][j] = row i, column j)
struct M3 {
    V3 r0, r1, r2;
};
BSIM_HD V3 col0(const M3& m) { return {m.r0.x, m.r1.x, m.r2.x}; }
BSIM_HD V3 col1(const M3& m) { return {m.r0.y, m.r1.y, m.r2.y}; }
BSIM_HD V3 col2(const M3& m) { return {m.r0.z, m.r1.z, m.r2.z}; }
BSIM_HD V3 mul(const M3& m, V3 v) { return {dot(m.r0, v), dot(m.r1, v), dot(m.r2, v)}; }
// m^T * v
BSIM_HD V3 mulT(const M3& m, V3 v) { return m.r0 * v.x + m.r1 * v.y + m.r2 * v.z; }
BSIM_HD M3 fromCols(V3 c0, V3 c1, V3 c2) { return {{c0.x, c1.x, c2.x}, {c0.y, c1.y, c2.y}, {c0.z, c1.z, c2.z}}; }

struct Quat {
    float x, y, z, w;
};

BSIM_HD Quat qmul(Quat a, Quat b)
{
    return {a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
            a.w * b.y + a.y * b.w + a.z * b.x - a.x * b.z,
            a.w * b.z + a.z * b.w + a.x * b.y - a.y * b.x,
            a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z};
}

// btQuaternion(axis, angle) and quatRotate (Bullet)
BSIM_HD Quat quatAxisAngle(V3 axis, float angle)
{
    const float d = sqrtf(dot(axis, axis));
    const float s = sinf(angle * 0.5f) / d;
    return {axis.x * s, axis.y * s, axis.z * s, cosf(angle * 0.5f)};
}
BSIM_HD V3 quatRotate(Quat q, V3 v)
{
    Quat r = qmul(q, Quat{v.x, v.y, v.z, 0.f});
    r = qmul(r, Quat{-q.x, -q.y, -q.z, q.w});
    return {r.x, r.y, r.z};
}

BSIM_HD M3 quatToMat(Quat q)
{
    const float d = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
    const float s = 2.f / d;
    const float xs = q.x * s, ys = q.y * s, zs = q.z * s;
    const float wx = q.w * xs, wy = q.w * ys, wz = q.w * zs;
    const float xx = q.x * xs, xy = q.x * ys, xz = q.x * zs;
    const float yy = q.y * ys, yz = q.y * zs, zz = q.z * zs;
    return {{1.f - (yy + zz), xy - wz, xz + wy}, {xy + wz, 1.f - (xx + zz), yz - wx}, {xz - wy, yz + wx, 1.f - (xx + yy)}};
}

// matrix -> quaternion (Shepperd's method; same case split as common implementations)
BSIM_HD Quat matToQuat(const M3& m)
{
    const float tr = m.r0.x + m.r1.y + m.r2.z;
    Quat q;
    if (tr > 0.f) {
        float s = sqrtf(tr + 1.f);
        q.w = s * 0.5f;
        s = 0.5f / s;
        q.x = (m.r2.y - m.r1.z) * s;
        q.y = (m.r0.z - m.r2.x) * s;
        q.z = (m.r1.x - m.r0.y) * s;
    } else {
        const float a[3][3] = {{m.r0.x, m.r0.y, m.r0.z}, {m.r1.x, m.r1.y, m.r1.z}, {m.r2.x, m.r2.y, m.r2.z}};
        int i = a[0][0] < a[1][1] ? (a[1][1] < a[2][2] ? 2 : 1) : (a[0][0] < a[2][2] ? 2 : 0);
        int j = (i + 1) % 3, k = (i + 2) % 3;
        float s = sqrtf(a[i][i] - a[j][j] - a[k][k] + 1.f);
        float t[4];
        t[i] = s * 0.5f;
        s = 0.5f / s;
        t[3] = (a[k][j] - a[j][k]) * s;
        t[j] = (a[j][i] + a[i][j]) * s;
        t[k] = (a[k][i] + a[i][k]) * s;
        q = {t[0], t[1], t[2], t[3]};
    }
    return q;
}

BSIM_HD Quat qnormalize(Quat q)
{
    const float l = sqrtf(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    return {q.x / l, q.y / l, q.z / l, q.w / l};
}

// Bullet btTransformUtil::integrateTransform (exponential map, angle clamped), rotation as a matrix like
// btTransform (matrix -> quaternion -> matrix per step). Bullet: zlib, (c) Erwin Coumans – formula closely ported.
BSIM_HD void integrateTransform(V3& pos, M3& rot, V3 lin, V3 ang, float dt, float angThreshold)
{
    pos = pos + lin * dt;
    const float a2 = dot(ang, ang);
    float a = 0.f;
    if (a2 > 1.1920929e-7f) a = sqrtf(a2);
    if (a * dt > angThreshold) a = angThreshold / dt;
    V3 axis;
    if (a < 0.001f) axis = ang * (0.5f * dt - (dt * dt * dt) * 0.020833333333f * a * a);
    else axis = ang * (sinf(0.5f * a * dt) / a);
    const Quat dorn = {axis.x, axis.y, axis.z, cosf(a * dt * 0.5f)};
    Quat q = qmul(dorn, matToQuat(rot));
    const float l2 = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
    if (l2 > 1.1920929e-7f) {
        const float inv = 1.f / sqrtf(l2);
        q = {q.x * inv, q.y * inv, q.z * inv, q.w * inv};
    }
    rot = quatToMat(q);
}

// ---- Bullet SSE variants (order of operations of the SSE paths of Bullet 3.24, zlib, (c) Erwin Coumans) ----
// operator*(btQuaternion, btQuaternion) and operator*= (SSE)
BSIM_HD Quat qmulBt(Quat a, Quat b)
{
    return {(a.w * b.x - a.z * b.y) + (a.x * b.w + a.y * b.z),
            (a.w * b.y - a.x * b.z) + (a.y * b.w + a.z * b.x),
            (a.w * b.z - a.y * b.x) + (a.z * b.w + a.x * b.y),
            (a.w * b.w - a.z * b.z) + (-(a.x * b.x + a.y * b.y))};
}
// operator*(btQuaternion, btVector3) (SSE), w of the vector = 0
BSIM_HD Quat qmulVecBt(Quat q, V3 v)
{
    return {(q.w * v.x + q.y * v.z) - q.z * v.y,
            (q.w * v.y + q.z * v.x) - q.x * v.z,
            (q.w * v.z + q.x * v.y) - q.y * v.x,
            -(q.x * v.x + q.y * v.y) - q.z * v.z};
}
// quatRotate (SSE)
BSIM_HD V3 quatRotateBt(Quat q, V3 v)
{
    const Quat r = qmulBt(qmulVecBt(q, v), Quat{-q.x, -q.y, -q.z, q.w});
    return {r.x, r.y, r.z};
}
BSIM_HD float qlen2Bt(Quat q) { return (q.x * q.x + q.z * q.z) + (q.y * q.y + q.w * q.w); }
// btMatrix3x3::setRotation (SSE)
BSIM_HD M3 quatToMatBt(Quat q)
{
    const float d = qlen2Bt(q);
    const float s = 2.f / d;
    const float x = q.x, y = q.y, z = q.z, w = q.w;
    return {{(-(y * y) + -(z * z)) * s + 1.f, (x * y + -(w * z)) * s, (z * x + y * w) * s},
            {(x * y + z * w) * s, (-(x * x) + -(z * z)) * s + 1.f, (y * z + -(w * x)) * s},
            {(z * x + -(w * y)) * s, (y * z + w * x) * s, (-(x * x) + -(y * y)) * s + 1.f}};
}
// btMatrix3x3::getRotation (SSE)
BSIM_HD Quat matToQuatBt(const M3& m)
{
    const float a[3][3] = {{m.r0.x, m.r0.y, m.r0.z}, {m.r1.x, m.r1.y, m.r1.z}, {m.r2.x, m.r2.y, m.r2.z}};
    const float trace = a[0][0] + a[1][1] + a[2][2];
    float t[4], x;
    if (trace > 0.f) {
        x = trace + 1.f;
        t[0] = a[2][1] - a[1][2];
        t[1] = a[0][2] - a[2][0];
        t[2] = a[1][0] - a[0][1];
        t[3] = x;
    } else {
        // Bullet's indices (i, j, k) written out as three fixed cases (same expressions, same order),
        // so that a and t stay in registers instead of being dynamically indexed in local memory.
        int i;
        if (a[0][0] < a[1][1]) i = a[1][1] < a[2][2] ? 2 : 1;
        else i = a[0][0] < a[2][2] ? 2 : 0;
        if (i == 0) {          // j = 1, k = 2
            x = a[0][0] - a[1][1] - a[2][2] + 1.f;
            t[3] = a[2][1] - a[1][2];
            t[1] = a[1][0] + a[0][1];
            t[2] = a[2][0] + a[0][2];
            t[0] = x;
        } else if (i == 1) {   // j = 2, k = 0
            x = a[1][1] - a[2][2] - a[0][0] + 1.f;
            t[3] = a[0][2] - a[2][0];
            t[2] = a[2][1] + a[1][2];
            t[0] = a[0][1] + a[1][0];
            t[1] = x;
        } else {               // j = 0, k = 1
            x = a[2][2] - a[0][0] - a[1][1] + 1.f;
            t[3] = a[1][0] - a[0][1];
            t[0] = a[0][2] + a[2][0];
            t[1] = a[1][2] + a[2][1];
            t[2] = x;
        }
    }
    float s = sqrtf(x);
    s = 0.5f / s;
    return {t[0] * s, t[1] * s, t[2] * s, t[3] * s};
}
// btQuaternion::normalize (SSE)
BSIM_HD Quat qnormalizeBt(Quat q)
{
    const float l2 = qlen2Bt(q);
    const float inv = 1.f / sqrtf(l2);
    return {q.x * inv, q.y * inv, q.z * inv, q.w * inv};
}
// btQuaternion(axis, angle)
BSIM_HD Quat quatAxisAngleBt(V3 axis, float angle)
{
    const float d = len(axis);
    const float s = sinf(angle * 0.5f) / d;
    return {axis.x * s, axis.y * s, axis.z * s, cosf(angle * 0.5f)};
}
BSIM_HD M3 mm(const M3& a, const M3& b)   // a*b, elements (a_i0*b_0j + a_i1*b_1j) + a_i2*b_2j as in Bullet SSE
{
    return {b.r0 * a.r0.x + b.r1 * a.r0.y + b.r2 * a.r0.z,
            b.r0 * a.r1.x + b.r1 * a.r1.y + b.r2 * a.r1.z,
            b.r0 * a.r2.x + b.r1 * a.r2.y + b.r2 * a.r2.z};
}
BSIM_HD M3 transpose(const M3& m) { return fromCols(m.r0, m.r1, m.r2); }
BSIM_HD M3 scaledCols(const M3& m, V3 s) { return {m.r0 * s, m.r1 * s, m.r2 * s}; }
BSIM_HD float cofac(const float a[3][3], int r1, int c1, int r2, int c2) { return a[r1][c1] * a[r2][c2] - a[r1][c2] * a[r2][c1]; }
// btMatrix3x3::inverse
BSIM_HD M3 inverse(const M3& m)
{
    const float a[3][3] = {{m.r0.x, m.r0.y, m.r0.z}, {m.r1.x, m.r1.y, m.r1.z}, {m.r2.x, m.r2.y, m.r2.z}};
    const V3 co = {cofac(a, 1, 1, 2, 2), cofac(a, 1, 2, 2, 0), cofac(a, 1, 0, 2, 1)};
    const float det = dot(m.r0, co);
    const float s = 1.f / det;
    return {{co.x * s, cofac(a, 0, 2, 2, 1) * s, cofac(a, 0, 1, 1, 2) * s},
            {co.y * s, cofac(a, 0, 0, 2, 2) * s, cofac(a, 0, 2, 1, 0) * s},
            {co.z * s, cofac(a, 0, 1, 2, 0) * s, cofac(a, 0, 0, 1, 1) * s}};
}
// v * M (Bullet operator*(btVector3, btMatrix3x3)) = M^T v
BSIM_HD V3 vmulM(V3 v, const M3& m) { return mulT(m, v); }

// btTransformUtil::integrateTransform with the SSE variants (rotation via quaternion)
BSIM_HD void integrateTransformBt(V3& pos, M3& rot, V3 lin, V3 ang, float dt, float angThreshold)
{
    pos = pos + lin * dt;
    const float a2 = dot(ang, ang);
    float a = 0.f;
    if (a2 > 1.1920929e-7f) a = sqrtf(a2);
    if (a * dt > angThreshold) a = angThreshold / dt;
    V3 axis;
    if (a < 0.001f) axis = ang * (0.5f * dt - (dt * dt * dt) * 0.020833333333f * a * a);
    else axis = ang * (sinf(0.5f * a * dt) / a);
    const Quat dorn = {axis.x, axis.y, axis.z, cosf(a * dt * 0.5f)};
    Quat q = qmulBt(dorn, matToQuatBt(rot));
    if (qlen2Bt(q) > 1.1920929e-7f) q = qnormalizeBt(q);
    rot = quatToMatBt(q);
}

BSIM_HD M3 identity3() { return {{1.f, 0.f, 0.f}, {0.f, 1.f, 0.f}, {0.f, 0.f, 1.f}}; }

BSIM_HD float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
BSIM_HD float sgnf(float v) { return v > 0.f ? 1.f : (v < 0.f ? -1.f : 0.f); }
BSIM_HD float minf(float a, float b) { return a < b ? a : b; }
BSIM_HD float maxf(float a, float b) { return a > b ? a : b; }

} // namespace bsim
