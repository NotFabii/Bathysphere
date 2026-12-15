// Bathysphere – C interface of the GPU simulator.
// High-throughput 3-stage split CUDA engine captured into a single CUDA Graph per step:
//   1. kCarPreTickT<NC> : 1 thread per CAR (coalesced by sim), zero Bullet solver, hoisted dynamic wheel reject.
//   2. kFastStepT<NC>   : 1 thread per SIM, zero-stack closed-form interior fast path + warp-aggregated compaction.
//   3. kSlowStepT<NC>   : 1 thread per compacted slow SIM (100% full warps, zero fast/slow warp divergence).
// Compact bit-packed SoA state fits entirely in L2 cache (16,384 arenas: 7.6 MB 1v1, 13.1 MB 2v2, 18.6 MB 3v3).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <cstddef>
#include <cuda_runtime.h>
#include "../core/sim.cuh"
#include "../host/arena_host.h"
#include "bathysphere_sim.h"

using namespace bsim;

static thread_local std::string g_err;
#define CKR(x, ret) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { g_err = std::string(#x) + ": " + cudaGetErrorString(e_); return ret; } } while (0)

BSIM_API const char* bsim_last_error() { return g_err.c_str(); }
BSIM_API int bsim_version() { return 3; }

__constant__ CarConst cBodies[N_BODIES];

// ---------------------------------------------------------------- compact L2-resident SoA layout
// Word w of sim i lives at g[(size_t)w * nSims + i] -> 100% coalesced 128-byte transactions across warps.
constexpr int BALL_WN = 13;          // pos(3), vel(3), ang(3), sleeping, bpCell, bpKey, bpSeq
constexpr int CAR_W0  = BALL_WN;     // 13
constexpr int CAR_WN  = 42;          // 168 bytes/car (bit-packed flags, no non-persistent wheel/force fields)

template <int NC> constexpr int PAD_W0_T()  { return CAR_W0 + NC * CAR_WN; }
template <int NC> constexpr int PAD_WN_T()  { return 19 + 2 * NC; } // 17 packed u16 cooldowns + 2 inactiveMask + 2*NC prevLocked
template <int NC> constexpr int TICK_W_T()  { return PAD_W0_T<NC>() + PAD_WN_T<NC>(); }
template <int NC> constexpr int TOTAL_W_T() { return TICK_W_T<NC>() + 1; }

__device__ __forceinline__ float ldF(const uint32_t* __restrict__ g, int w, int i, int n) { return __uint_as_float(g[(size_t)w * n + i]); }
__device__ __forceinline__ int   ldI(const uint32_t* __restrict__ g, int w, int i, int n) { return (int)g[(size_t)w * n + i]; }
__device__ __forceinline__ uint32_t ldU(const uint32_t* __restrict__ g, int w, int i, int n) { return g[(size_t)w * n + i]; }
__device__ __forceinline__ void stF(uint32_t* __restrict__ g, int w, int i, int n, float v) { g[(size_t)w * n + i] = __float_as_uint(v); }
__device__ __forceinline__ void stI(uint32_t* __restrict__ g, int w, int i, int n, int v) { g[(size_t)w * n + i] = (uint32_t)v; }
__device__ __forceinline__ void stU(uint32_t* __restrict__ g, int w, int i, int n, uint32_t v) { g[(size_t)w * n + i] = v; }

__device__ __forceinline__ V3 ldV3(const uint32_t* __restrict__ g, int w, int i, int n) {
    return v3(ldF(g, w, i, n), ldF(g, w + 1, i, n), ldF(g, w + 2, i, n));
}
__device__ __forceinline__ void stV3(uint32_t* __restrict__ g, int w, int i, int n, V3 v) {
    stF(g, w, i, n, v.x); stF(g, w + 1, i, n, v.y); stF(g, w + 2, i, n, v.z);
}

__device__ __forceinline__ void ldBall(BallState& b, const uint32_t* __restrict__ g, int i, int n) {
    b.pos = ldV3(g, 0, i, n);
    b.vel = ldV3(g, 3, i, n);
    b.ang = ldV3(g, 6, i, n);
    b.velCache = zero3();
    b.sleeping = ldI(g, 9, i, n);
    b.bpCell   = ldI(g, 10, i, n);
    b.bpKey    = ldI(g, 11, i, n);
    b.bpSeq    = ldI(g, 12, i, n);
}
__device__ __forceinline__ void stBall(const BallState& b, uint32_t* __restrict__ g, int i, int n) {
    stV3(g, 0, i, n, b.pos);
    stV3(g, 3, i, n, b.vel);
    stV3(g, 6, i, n, b.ang);
    stI(g, 9, i, n, b.sleeping);
    stI(g, 10, i, n, b.bpCell);
    stI(g, 11, i, n, b.bpKey);
    stI(g, 12, i, n, b.bpSeq);
}

__device__ __forceinline__ uint32_t packCarFlags(const CarState& k) {
    uint32_t f = 0;
    f |= (uint32_t)(k.team != 0)            << 0;
    f |= (uint32_t)(k.onGround != 0)        << 1;
    f |= (uint32_t)(k.hasJumped != 0)       << 2;
    f |= (uint32_t)(k.hasDoubleJumped != 0) << 3;
    f |= (uint32_t)(k.hasFlipped != 0)      << 4;
    f |= (uint32_t)(k.isFlipping != 0)      << 5;
    f |= (uint32_t)(k.isJumping != 0)       << 6;
    f |= (uint32_t)(k.isBoosting != 0)      << 7;
    f |= (uint32_t)(k.isSupersonic != 0)    << 8;
    f |= (uint32_t)(k.isAutoFlipping != 0)  << 9;
    f |= (uint32_t)(k.isDemoed != 0)        << 10;
    f |= (uint32_t)(k.worldContact != 0)    << 11;
    f |= (uint32_t)(k.lastJump != 0)        << 12;
    f |= (uint32_t)(k.justRespawned != 0)   << 13;
    f |= ((uint32_t)(k.wheelContacts & 0xF))        << 14;
    f |= ((uint32_t)((k.bumpOther + 1) & 0xF))      << 18;
    return f;
}

__device__ __forceinline__ void unpackCarFlags(CarState& k, uint32_t f) {
    k.team            = (f >> 0) & 1u;
    k.onGround        = (f >> 1) & 1u;
    k.hasJumped       = (f >> 2) & 1u;
    k.hasDoubleJumped = (f >> 3) & 1u;
    k.hasFlipped      = (f >> 4) & 1u;
    k.isFlipping      = (f >> 5) & 1u;
    k.isJumping       = (f >> 6) & 1u;
    k.isBoosting      = (f >> 7) & 1u;
    k.isSupersonic    = (f >> 8) & 1u;
    k.isAutoFlipping  = (f >> 9) & 1u;
    k.isDemoed        = (f >> 10) & 1u;
    k.worldContact    = (f >> 11) & 1u;
    k.lastJump        = (f >> 12) & 1u;
    k.justRespawned   = (f >> 13) & 1u;
    k.wheelContacts   = (int)((f >> 14) & 0xFu);
    k.bumpOther       = (int)((f >> 18) & 0xFu) - 1;
}

__device__ __forceinline__ void ldCar(CarState& k, const uint32_t* __restrict__ g, int c, int i, int n) {
    const int b = CAR_W0 + c * CAR_WN;
    k.pos = ldV3(g, b + 0, i, n);
    k.vel = ldV3(g, b + 3, i, n);
    k.ang = ldV3(g, b + 6, i, n);
    k.rot.r0 = ldV3(g, b + 9, i, n);
    k.rot.r1 = ldV3(g, b + 12, i, n);
    k.rot.r2 = ldV3(g, b + 15, i, n);
    k.velCache = zero3();
    k.flipRelTorque = v3(ldF(g, b + 18, i, n), ldF(g, b + 19, i, n), 0.f);
    k.worldContactNormal = ldV3(g, b + 20, i, n);
    k.boost               = ldF(g, b + 23, i, n);
    k.jumpTime            = ldF(g, b + 24, i, n);
    k.flipTime            = ldF(g, b + 25, i, n);
    k.airTime             = ldF(g, b + 26, i, n);
    k.airTimeSinceJump    = ldF(g, b + 27, i, n);
    k.handbrakeVal        = ldF(g, b + 28, i, n);
    k.boostingTime        = ldF(g, b + 29, i, n);
    k.timeSinceBoosted    = ldF(g, b + 30, i, n);
    k.supersonicTime      = ldF(g, b + 31, i, n);
    k.autoFlipTimer       = ldF(g, b + 32, i, n);
    k.autoFlipTorqueScale = ldF(g, b + 33, i, n);
    k.bumpCooldown        = ldF(g, b + 34, i, n);
    k.demoRespawnTimer    = ldF(g, b + 35, i, n);
    unpackCarFlags(k, ldU(g, b + 36, i, n));
    k.ballTouchTick    = ldI(g, b + 37, i, n);
    k.extraImpulseTick = ldI(g, b + 38, i, n);
    k.rngState         = ldI(g, b + 39, i, n);
    k.bpCell           = ldI(g, b + 40, i, n);
    k.bpKey            = ldI(g, b + 41, i, n);
    k.totalForce = zero3();
    k.totalTorque = zero3();
}

__device__ __forceinline__ void stCar(const CarState& k, uint32_t* __restrict__ g, int c, int i, int n) {
    const int b = CAR_W0 + c * CAR_WN;
    stV3(g, b + 0, i, n, k.pos);
    stV3(g, b + 3, i, n, k.vel);
    stV3(g, b + 6, i, n, k.ang);
    stV3(g, b + 9, i, n, k.rot.r0);
    stV3(g, b + 12, i, n, k.rot.r1);
    stV3(g, b + 15, i, n, k.rot.r2);
    stF(g, b + 18, i, n, k.flipRelTorque.x);
    stF(g, b + 19, i, n, k.flipRelTorque.y);
    stV3(g, b + 20, i, n, k.worldContactNormal);
    stF(g, b + 23, i, n, k.boost);
    stF(g, b + 24, i, n, k.jumpTime);
    stF(g, b + 25, i, n, k.flipTime);
    stF(g, b + 26, i, n, k.airTime);
    stF(g, b + 27, i, n, k.airTimeSinceJump);
    stF(g, b + 28, i, n, k.handbrakeVal);
    stF(g, b + 29, i, n, k.boostingTime);
    stF(g, b + 30, i, n, k.timeSinceBoosted);
    stF(g, b + 31, i, n, k.supersonicTime);
    stF(g, b + 32, i, n, k.autoFlipTimer);
    stF(g, b + 33, i, n, k.autoFlipTorqueScale);
    stF(g, b + 34, i, n, k.bumpCooldown);
    stF(g, b + 35, i, n, k.demoRespawnTimer);
    stU(g, b + 36, i, n, packCarFlags(k));
    stI(g, b + 37, i, n, k.ballTouchTick);
    stI(g, b + 38, i, n, k.extraImpulseTick);
    stI(g, b + 39, i, n, k.rngState);
    stI(g, b + 40, i, n, k.bpCell);
    stI(g, b + 41, i, n, k.bpKey);
}

// Fast pad load/store: skips all 17 cooldown words when inactiveMask == 0!
template <int NC>
__device__ __forceinline__ void ldPadsT(PadState& p, const uint32_t* __restrict__ g, int i, int n) {
    const int b = PAD_W0_T<NC>();
    const uint64_t mask = (uint64_t)ldU(g, b + 17, i, n) | ((uint64_t)ldU(g, b + 18, i, n) << 32);
    if (mask == 0ull) {
#pragma unroll
        for (int k = 0; k < N_PADS; k++) p.cooldown[k] = 0.f;
    } else {
        for (int w = 0; w < 17; w++) {
            const uint32_t pk = ldU(g, b + w, i, n);
            p.cooldown[2 * w]     = (float)(pk & 0xFFFFu) * TICK_DT;
            p.cooldown[2 * w + 1] = (float)(pk >> 16) * TICK_DT;
        }
    }
#pragma unroll
    for (int c = 0; c < NC; c++) {
        const uint32_t lo = ldU(g, b + 19 + 2 * c, i, n);
        const uint32_t hi = ldU(g, b + 20 + 2 * c, i, n);
        p.prevLocked[c] = (uint64_t)lo | ((uint64_t)hi << 32);
    }
    for (int c = NC; c < 6; c++) p.prevLocked[c] = 0ull;
}

template <int NC>
__device__ __forceinline__ void stPadsT(const PadState& p, uint32_t* __restrict__ g, int i, int n) {
    const int b = PAD_W0_T<NC>();
    uint64_t mask = 0ull;
    for (int w = 0; w < 17; w++) {
        const uint32_t t0 = (uint32_t)rintf(p.cooldown[2 * w] * 120.f);
        const uint32_t t1 = (uint32_t)rintf(p.cooldown[2 * w + 1] * 120.f);
        if (t0) mask |= 1ull << (2 * w);
        if (t1) mask |= 1ull << (2 * w + 1);
        stU(g, b + w, i, n, (t0 & 0xFFFFu) | ((t1 & 0xFFFFu) << 16));
    }
    stU(g, b + 17, i, n, (uint32_t)(mask & 0xFFFFFFFFull));
    stU(g, b + 18, i, n, (uint32_t)(mask >> 32));
#pragma unroll
    for (int c = 0; c < NC; c++) {
        stU(g, b + 19 + 2 * c, i, n, (uint32_t)(p.prevLocked[c] & 0xFFFFFFFFull));
        stU(g, b + 20 + 2 * c, i, n, (uint32_t)(p.prevLocked[c] >> 32));
    }
}

__device__ __forceinline__ void stFT(float* __restrict__ ft, int c, int i, int n, V3 f, V3 t) {
    const size_t base = (size_t)(c * 6) * n + i;
    ft[base + (size_t)0 * n] = f.x; ft[base + (size_t)1 * n] = f.y; ft[base + (size_t)2 * n] = f.z;
    ft[base + (size_t)3 * n] = t.x; ft[base + (size_t)4 * n] = t.y; ft[base + (size_t)5 * n] = t.z;
}
__device__ __forceinline__ void ldFT(const float* __restrict__ ft, int c, int i, int n, V3& f, V3& t) {
    const size_t base = (size_t)(c * 6) * n + i;
    f = v3(ft[base + (size_t)0 * n], ft[base + (size_t)1 * n], ft[base + (size_t)2 * n]);
    t = v3(ft[base + (size_t)3 * n], ft[base + (size_t)4 * n], ft[base + (size_t)5 * n]);
}

// ---------------------------------------------------------------- kickoff & controls
__device__ __forceinline__ unsigned hmix(unsigned a, unsigned b, unsigned c)
{
    unsigned h = a * 0x9E3779B1u ^ (b + 0x7F4A7C15u) * 0x85EBCA77u ^ (c + 0x165667B1u) * 0xC2B2AE3Du;
    h ^= h >> 15; h *= 0x2C1B3C6Du; h ^= h >> 12; h *= 0x297A2D39u; h ^= h >> 15;
    return h;
}

template <int NC>
__device__ __noinline__ void kickoffT(BallState& ball, CarState* cars, PadState& pads, int& tick, unsigned key, float spawnZ)
{
    ball = {};
    ball.pos = v3(0.f, 0.f, BALL_REST_Z * UU_TO_BT);
    padsInit(pads);
    tick = 0;
    for (int c = 0; c < NC; c++) {
        cars[c] = {};
        cars[c].team = c < NC / 2 ? 0 : 1;
        cars[c].rot = identity3();
        cars[c].boost = 33.3f;
        cars[c].onGround = 1;
        cars[c].bumpOther = -1; cars[c].ballTouchTick = -1; cars[c].extraImpulseTick = -1000000;
    }
    bpInitProxies(ball, cars, NC);
    int order[5] = {0, 1, 2, 3, 4};
    for (int i = 4; i > 0; i--) {
        const int j = (int)(hmix(key, (unsigned)i, 3u) % (unsigned)(i + 1));
        const int t = order[i]; order[i] = order[j]; order[j] = t;
    }
    (void)spawnZ;
    kickoffCars(cars, NC, order);
    for (int c = 0; c < NC; c++) cars[c].rngState = (int)hmix(key, (unsigned)c, 11u);
}

template <int NC>
__device__ __noinline__ void kickoffKeepBroadphaseT(BallState& ball, CarState* cars, PadState& pads, int& tick, unsigned key, float spawnZ)
{
    const int savedTick = tick;
    BpSave bs;
    bpSave(bs, ball, cars, NC);
    kickoffT<NC>(ball, cars, pads, tick, key, spawnZ);
    bpRestore(bs, ball, cars, NC);
    tick = savedTick;
}

__device__ __forceinline__ Controls loadCtl(const float* __restrict__ ctl, int i, int c, int nCars)
{
    const float* p = ctl + ((size_t)i * nCars + c) * BSIM_CTL_W;
    const float4 a = __ldg(reinterpret_cast<const float4*>(p));
    const float4 b = __ldg(reinterpret_cast<const float4*>(p + 4));
    Controls k;
    k.throttle = fminf(fmaxf(a.x, -1.f), 1.f);
    k.steer = fminf(fmaxf(a.y, -1.f), 1.f);
    k.pitch = fminf(fmaxf(a.z, -1.f), 1.f);
    k.yaw = fminf(fmaxf(a.w, -1.f), 1.f);
    k.roll = fminf(fmaxf(b.x, -1.f), 1.f);
    k.jump = b.y > 0.5f;
    k.boost = b.z > 0.5f;
    k.handbrake = b.w > 0.5f;
    return k;
}

struct Aux {
    int32_t* touched;       // [nSims] bit c = car c touched the ball during the current step
    float*   ft;            // [6 * NC * nSims] totalForce & totalTorque between Stage 1 and Stage 2/3
    float*   dynImp;        // [(1 + NC) * 6 * nSims] rare wheel-on-ball / wheel-on-car impulse accumulator
    uint8_t* hasDynImp;     // [nSims] 1 iff any wheel hit ball or another car this tick
    int32_t* slowList;      // [nSims] compacted slow sim indices
    int32_t* slowCount;     // [1] count of slow sims on current tick
    uint32_t* dCounter;     // [1] monotonic step counter on GPU (for graph reuse)
    uint32_t seed;
};

template <int NC>
__device__ __forceinline__ void applyAndClearDynImp(const Aux& aux, int i, int nSims, BallState& ball, CarState* cars) {
    if (!aux.hasDynImp[i]) return;
    const size_t stride = (size_t)nSims;
    // target 0 = ball
    {
        const size_t b = (size_t)i;
        const float vx = aux.dynImp[b + 0 * stride], vy = aux.dynImp[b + 1 * stride], vz = aux.dynImp[b + 2 * stride];
        const float wx = aux.dynImp[b + 3 * stride], wy = aux.dynImp[b + 4 * stride], wz = aux.dynImp[b + 5 * stride];
        if (vx != 0.f || vy != 0.f || vz != 0.f || wx != 0.f || wy != 0.f || wz != 0.f) {
            ball.vel += v3(vx, vy, vz);
            ball.ang += v3(wx, wy, wz);
            ball.sleeping = 0;
            for (int k = 0; k < 6; k++) aux.dynImp[b + (size_t)k * stride] = 0.f;
        }
    }
    for (int c = 0; c < NC; c++) {
        const size_t b = (size_t)((1 + c) * 6) * stride + i;
        const float vx = aux.dynImp[b + 0 * stride], vy = aux.dynImp[b + 1 * stride], vz = aux.dynImp[b + 2 * stride];
        const float wx = aux.dynImp[b + 3 * stride], wy = aux.dynImp[b + 4 * stride], wz = aux.dynImp[b + 5 * stride];
        if (vx != 0.f || vy != 0.f || vz != 0.f || wx != 0.f || wy != 0.f || wz != 0.f) {
            cars[c].vel += v3(vx, vy, vz);
            cars[c].ang += v3(wx, wy, wz);
            for (int k = 0; k < 6; k++) aux.dynImp[b + (size_t)k * stride] = 0.f;
        }
    }
    aux.hasDynImp[i] = 0;
}

// ---------------------------------------------------------------- Stage 1: 1 thread per CAR (coalesced by sim)
template <int NC>
__global__ void __launch_bounds__(128)
kCarPreTickT(ArenaView A, uint32_t* __restrict__ g, int nSims, const float* __restrict__ ctlIn,
             int32_t* __restrict__ goal, Aux aux, int bodyId, int subTick)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid == 0) {
        *aux.slowCount = 0;
        if (subTick == 0) (*aux.dCounter)++;
    }
    if (tid >= nSims * NC) return;
    const int c = tid / nSims;
    const int i = tid - c * nSims;
    if (subTick == 0 && c == 0) {
        aux.touched[i] = 0;
        goal[i] = 0;
    }

    CarState car;
    ldCar(car, g, c, i, nSims);
    const CarConst& K = cBodies[bodyId];
    const Controls ctl = loadCtl(ctlIn, i, c, NC);

    // Lightweight proximity check using ONLY positions before reading full ball/other-car state!
    BallState ballLocal;
    BallState* pBall = nullptr;
    {
        const V3 bp = ldV3(g, 0, i, nSims);
        const V3 db = car.pos - bp;
        const float r = K.boundingR + BALL_R_BT + 1.5f;
        if (dot(db, db) <= r * r) {
            ballLocal.pos = bp;
            ballLocal.vel = ldV3(g, 3, i, nSims);
            ballLocal.ang = ldV3(g, 6, i, nSims);
            pBall = &ballLocal;
        }
    }
    CarPoseLite otherCars[NC];
    CarPoseLite* pCars = nullptr;
    {
        const float r = 2.f * K.boundingR + 1.5f;
        const float r2 = r * r;
        bool anyNear = false;
#pragma unroll
        for (int oc = 0; oc < NC; oc++) {
            if (oc == c) continue;
            const int ob = CAR_W0 + oc * CAR_WN;
            const uint32_t oflags = ldU(g, ob + 36, i, nSims);
            if ((oflags >> 10) & 1u) continue; // demoed
            const V3 op = ldV3(g, ob + 0, i, nSims);
            const V3 dc = car.pos - op;
            if (dot(dc, dc) <= r2) { anyNear = true; break; }
        }
        if (anyNear) {
#pragma unroll
            for (int oc = 0; oc < NC; oc++) {
                if (oc == c) {
                    otherCars[oc] = {car.pos, car.vel, car.ang, car.rot, car.isDemoed};
                    continue;
                }
                const int ob = CAR_W0 + oc * CAR_WN;
                otherCars[oc].pos = ldV3(g, ob + 0, i, nSims);
                otherCars[oc].vel = ldV3(g, ob + 3, i, nSims);
                otherCars[oc].ang = ldV3(g, ob + 6, i, nSims);
                otherCars[oc].rot.r0 = ldV3(g, ob + 9, i, nSims);
                otherCars[oc].rot.r1 = ldV3(g, ob + 12, i, nSims);
                otherCars[oc].rot.r2 = ldV3(g, ob + 15, i, nSims);
                otherCars[oc].isDemoed = (ldU(g, ob + 36, i, nSims) >> 10) & 1u;
            }
            pCars = otherCars;
        }
    }

    DynWheelOut dynOut;
    carPreTick<CarPoseLite>(A, car, ctl, K, TICK_DT, pBall, pCars, NC, c, &dynOut);

    if (dynOut.count > 0) {
        aux.hasDynImp[i] = 1;
        const size_t stride = (size_t)nSims;
        for (int d = 0; d < dynOut.count; d++) {
            const size_t b = (size_t)(dynOut.imp[d].target * 6) * stride + i;
            atomicAdd(&aux.dynImp[b + 0 * stride], dynOut.imp[d].dVel.x);
            atomicAdd(&aux.dynImp[b + 1 * stride], dynOut.imp[d].dVel.y);
            atomicAdd(&aux.dynImp[b + 2 * stride], dynOut.imp[d].dVel.z);
            atomicAdd(&aux.dynImp[b + 3 * stride], dynOut.imp[d].dAng.x);
            atomicAdd(&aux.dynImp[b + 4 * stride], dynOut.imp[d].dAng.y);
            atomicAdd(&aux.dynImp[b + 5 * stride], dynOut.imp[d].dAng.z);
        }
    }

    stCar(car, g, c, i, nSims);
    stFT(aux.ft, c, i, nSims, car.totalForce, car.totalTorque);
}

// ---------------------------------------------------------------- Stage 2: Zero-stack fast path + warp compaction
template <int NC>
__global__ void __launch_bounds__(128, 4)
kFastStepT(ArenaView A, uint32_t* __restrict__ g, int nSims, const float* __restrict__ ctlIn,
           int32_t* __restrict__ goal, Aux aux, int bodyId, int subTick)
{
    (void)goal; (void)subTick;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const bool valid = i < nSims;
    bool needFull = false;

    const CarConst& K = cBodies[bodyId];
    BallState ball;

    if (valid) {
        ldBall(ball, g, i, nSims);
        // Check if ball is outside safe octagonal interior (needs arena meshes/walls/goals) or has dynamic wheel impulse
        needFull = !inBallSafe(A, ball.pos) || (aux.hasDynImp[i] != 0);

        const float cbR = K.boundingR + BALL_R_BT + 0.12f;
        const float cbR2 = cbR * cbR;
        const float ccR = 2.f * K.boundingR + 0.12f;
        const float ccR2 = ccR * ccR;

        // Quick load car positions & check fast-path eligibility BEFORE loading full car state
        V3 cPos[NC];
        uint32_t cFlags[NC];
#pragma unroll
        for (int c = 0; c < NC; c++) {
            const int cb = CAR_W0 + c * CAR_WN;
            cPos[c] = ldV3(g, cb + 0, i, nSims);
            cFlags[c] = ldU(g, cb + 36, i, nSims);
        }
        if (!needFull) {
#pragma unroll
            for (int c = 0; c < NC; c++) {
                if ((cFlags[c] >> 10) & 1u) continue; // isDemoed
                if ((cFlags[c] >> 13) & 1u) continue; // justRespawned
                const int cb = CAR_W0 + c * CAR_WN;
                const V3 r0 = ldV3(g, cb + 9, i, nSims);
                const V3 r1 = ldV3(g, cb + 12, i, nSims);
                const V3 r2 = ldV3(g, cb + 15, i, nSims);
                const M3 rot = {r0, r1, r2};
                const V3 cOrig = mul(rot, K.hitboxOfs) + cPos[c];
                if (!inBallSafe(A, cOrig)) { needFull = true; break; }
                const float floorZ = fabsf(r2.x) * K.halfExt.x + fabsf(r2.y) * K.halfExt.y + fabsf(r2.z) * K.halfExt.z;
                if ((cOrig.z - floorZ) < K.contactThr) { needFull = true; break; }
                const V3 db = cPos[c] - ball.pos;
                if (dot(db, db) <= cbR2) { needFull = true; break; }
                for (int c2 = c + 1; c2 < NC; c2++) {
                    if (((cFlags[c2] >> 10) & 1u) || ((cFlags[c2] >> 13) & 1u)) continue;
                    const V3 dc = cPos[c] - cPos[c2];
                    if (dot(dc, dc) <= ccR2) { needFull = true; break; }
                }
                if (needFull) break;
            }
        }
    }

    // Warp-aggregated compaction of slow sims into aux.slowList!
    const unsigned mask = __ballot_sync(0xFFFFFFFFu, valid && needFull);
    if (mask) {
        const int lane = threadIdx.x & 31;
        const int leader = __ffs(mask) - 1;
        int base = 0;
        if (lane == leader) base = atomicAdd(aux.slowCount, __popc(mask));
        base = __shfl_sync(mask, base, leader);
        if (valid && needFull) {
            const int pos = base + __popc(mask & ((1u << lane) - 1u));
            aux.slowList[pos] = i;
        }
    }

    if (!valid || needFull) return;

    // ---- ZERO-STACK FAST PATH (open-air OR flat-floor ball + 1 scalar CarState reused per car!) ----
    // Note: ballScored is mathematically impossible here because inBallSafe guarantees |ball.pos.y| < 4800 < 5211 uu!
    PadState pads;
    ldPadsT<NC>(pads, g, i, nSims);
    int tick = ldI(g, TICK_W_T<NC>(), i, nSims);

    PadTick pt;
    padsPreTick(pads, pt);

    ballTickSafeInterior(ball);
    ballFinish(ball);
    stBall(ball, g, i, nSims);

    float carBoost[NC];
    for (int c = 0; c < NC; c++) {
        CarState car;
        ldCar(car, g, c, i, nSims);
        if (car.justRespawned) {
            car.justRespawned = 0;
        } else {
            ldFT(aux.ft, c, i, nSims, car.totalForce, car.totalTorque);
            carIntegrateFree(car, K);
        }
        const Controls ctl = loadCtl(ctlIn, i, c, NC);
        carPostTick(car, ctl);
        carFinish(car);
        padsCheckCar(pads, pt, car, c, K);
        carBoost[c] = car.boost;
        stCar(car, g, c, i, nSims);
    }

    // Inline padsPostTick updating ONLY boost word of any car that picked up a pad
    uint64_t taken = 0;
    for (int c = NC - 1; c >= 0; c--) {
        const uint64_t own = pt.cur[c] & ~taken;
        pads.prevLocked[c] = own;
        taken |= own;
    }
    uint64_t m = taken;
    while (m) {
        const int p = lowBit(m);
        m &= m - 1;
        if (pads.cooldown[p] == 0.f) {
            int owner = 0;
            for (int c = 0; c < NC; c++) if ((pads.prevLocked[c] >> p) & 1ull) owner = c;
            carBoost[owner] = fminf(carBoost[owner] + (p < 6 ? 100.f : 12.f), 100.f);
            stF(g, CAR_W0 + owner * CAR_WN + 23, i, nSims, carBoost[owner]);
            pads.cooldown[p] = p < 6 ? 10.f : 4.f;
        }
    }
    stPadsT<NC>(pads, g, i, nSims);
    stI(g, TICK_W_T<NC>(), i, nSims, tick + 1);
}

// ---------------------------------------------------------------- Stage 3: Compacted slow Bullet contact solver
template <int NC>
__global__ void __launch_bounds__(64, 2)
kSlowStepT(ArenaView A, uint32_t* __restrict__ g, int nSims, const float* __restrict__ ctlIn,
           int32_t* __restrict__ goal, Aux aux, int bodyId, int subTick)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= *aux.slowCount) return;
    const int i = aux.slowList[tid];

    const CarConst& K = cBodies[bodyId];
    BallState ball;
    CarState cars[NC];
    PadState pads;
    ldBall(ball, g, i, nSims);
#pragma unroll
    for (int c = 0; c < NC; c++) {
        ldCar(cars[c], g, c, i, nSims);
        ldFT(aux.ft, c, i, nSims, cars[c].totalForce, cars[c].totalTorque);
    }
    ldPadsT<NC>(pads, g, i, nSims);
    int tick = ldI(g, TICK_W_T<NC>(), i, nSims);

    applyAndClearDynImp<NC>(aux, i, nSims, ball, cars);

    PadTick pt;
    padsPreTick(pads, pt);
    physicsStepFullT<NC>(A, ball, cars, NC, K, tick);

    int bits = aux.touched[i];
#pragma unroll
    for (int c = 0; c < NC; c++) {
        const Controls ctl = loadCtl(ctlIn, i, c, NC);
        carPostTick(cars[c], ctl);
        carFinish(cars[c]);
        padsCheckCar(pads, pt, cars[c], c, K);
    }
    padsPostTick(pads, pt, cars, NC);
    ballFinish(ball);
    tick++;

#pragma unroll
    for (int c = 0; c < NC; c++)
        if (cars[c].ballTouchTick == tick - 1) bits |= 1 << c;
    aux.touched[i] = bits;

    if (ballScored(ball)) {
        if (!goal[i]) goal[i] = ball.pos.y > 0.f ? 1 : 2;
        const unsigned key = hmix(aux.seed, (unsigned)i, (*aux.dCounter) * 31u + (unsigned)subTick);
        kickoffKeepBroadphaseT<NC>(ball, cars, pads, tick, key, K.spawnZ);
    }

    stBall(ball, g, i, nSims);
#pragma unroll
    for (int c = 0; c < NC; c++) stCar(cars[c], g, c, i, nSims);
    stPadsT<NC>(pads, g, i, nSims);
    stI(g, TICK_W_T<NC>(), i, nSims, tick);
}

// ---------------------------------------------------------------- Reset / Export / SetState (zero-stack!)
template <int NC>
__global__ void kResetT(uint32_t* __restrict__ g, int nSims, const uint8_t* __restrict__ mask,
                        Aux aux, unsigned counter, int fresh, int bodyId)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nSims) return;
    if (mask && !mask[i]) return;
    const unsigned key = hmix(aux.seed, (unsigned)i, 0xA5A5u + counter);
    const float spawnZ = cBodies[bodyId].spawnZ;
    BallState ball;
    CarState cars[NC];
    PadState pads;
    int tick = 0;
    if (fresh) {
        kickoffT<NC>(ball, cars, pads, tick, key, spawnZ);
    } else {
        ldBall(ball, g, i, nSims);
        for (int c = 0; c < NC; c++) ldCar(cars[c], g, c, i, nSims);
        tick = ldI(g, TICK_W_T<NC>(), i, nSims);
        kickoffKeepBroadphaseT<NC>(ball, cars, pads, tick, key, spawnZ);
    }
    stBall(ball, g, i, nSims);
    for (int c = 0; c < NC; c++) stCar(cars[c], g, c, i, nSims);
    stPadsT<NC>(pads, g, i, nSims);
    stI(g, TICK_W_T<NC>(), i, nSims, tick);
    aux.touched[i] = 0;
    aux.hasDynImp[i] = 0;
}

// Zero-stack direct SoA export: reads ONLY the exported fields + 2-word pad inactiveMask!
template <int NC>
__global__ void kExportT(const uint32_t* __restrict__ g, int nSims, const Aux aux, float* __restrict__ out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nSims) return;
    constexpr int W = BSIM_BALL_W + NC * BSIM_CAR_W + BSIM_PADS_W;
    float* o = out + (size_t)i * W;
    o[0] = ldF(g, 0, i, nSims) * BT_TO_UU;
    o[1] = ldF(g, 1, i, nSims) * BT_TO_UU;
    o[2] = ldF(g, 2, i, nSims) * BT_TO_UU;
    o[3] = ldF(g, 3, i, nSims) * BT_TO_UU;
    o[4] = ldF(g, 4, i, nSims) * BT_TO_UU;
    o[5] = ldF(g, 5, i, nSims) * BT_TO_UU;
    o[6] = ldF(g, 6, i, nSims);
    o[7] = ldF(g, 7, i, nSims);
    o[8] = ldF(g, 8, i, nSims);
    o += 9;
    const int bits = aux.touched[i];
#pragma unroll
    for (int c = 0; c < NC; c++) {
        const int cb = CAR_W0 + c * CAR_WN;
        o[0] = ldF(g, cb + 0, i, nSims) * BT_TO_UU;
        o[1] = ldF(g, cb + 1, i, nSims) * BT_TO_UU;
        o[2] = ldF(g, cb + 2, i, nSims) * BT_TO_UU;
        o[3] = ldF(g, cb + 3, i, nSims) * BT_TO_UU;
        o[4] = ldF(g, cb + 4, i, nSims) * BT_TO_UU;
        o[5] = ldF(g, cb + 5, i, nSims) * BT_TO_UU;
        o[6] = ldF(g, cb + 6, i, nSims);
        o[7] = ldF(g, cb + 7, i, nSims);
        o[8] = ldF(g, cb + 8, i, nSims);
        // col0(rot) = (r0.x, r1.x, r2.x), col2(rot) = (r0.z, r1.z, r2.z)
        o[9]  = ldF(g, cb + 9, i, nSims);
        o[10] = ldF(g, cb + 12, i, nSims);
        o[11] = ldF(g, cb + 15, i, nSims);
        o[12] = ldF(g, cb + 11, i, nSims);
        o[13] = ldF(g, cb + 14, i, nSims);
        o[14] = ldF(g, cb + 17, i, nSims);
        const uint32_t fl = ldU(g, cb + 36, i, nSims);
        const int onGnd = (fl >> 1) & 1u;
        const int hasDJ = (fl >> 3) & 1u;
        const int hasFl = (fl >> 4) & 1u;
        const float atsj = ldF(g, cb + 27, i, nSims);
        const bool hasFlip = onGnd || (!hasFl && !hasDJ && atsj < DOUBLEJUMP_MAX_DELAY);
        o[15] = ldF(g, cb + 23, i, nSims);
        o[16] = (float)onGnd;
        o[17] = hasFlip ? 1.f : 0.f;
        o[18] = (float)((fl >> 10) & 1u);
        o[19] = (float)((fl >> 0) & 1u);
        o[20] = (bits >> c) & 1 ? 1.f : 0.f;
        o[21] = (float)((fl >> 8) & 1u);
        o += 22;
    }
    const int pb = PAD_W0_T<NC>();
    const uint64_t inactive = (uint64_t)ldU(g, pb + 17, i, nSims) | ((uint64_t)ldU(g, pb + 18, i, nSims) << 32);
#pragma unroll
    for (int p = 0; p < N_PADS; p++) o[p] = ((inactive >> p) & 1ull) ? 0.f : 1.f;
}

template <int NC>
__global__ void kSetStateT(uint32_t* __restrict__ g, int nSims, const float* __restrict__ in,
                           const uint8_t* __restrict__ mask, Aux aux)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nSims) return;
    if (mask && !mask[i]) return;
    constexpr int W = BSIM_BALL_W + NC * BSIM_CAR_W + BSIM_PADS_W;
    const float* s = in + (size_t)i * W;
    BallState ball{};
    ball.pos = v3(s[0], s[1], s[2]) * UU_TO_BT;
    ball.vel = v3(s[3], s[4], s[5]) * UU_TO_BT;
    ball.ang = v3(s[6], s[7], s[8]);
    s += 9;
    CarState cars[NC];
    for (int c = 0; c < NC; c++) {
        CarState& k = cars[c];
        k = {};
        k.pos = v3(s[0], s[1], s[2]) * UU_TO_BT;
        k.vel = v3(s[3], s[4], s[5]) * UU_TO_BT;
        k.ang = v3(s[6], s[7], s[8]);
        const V3 fwd = safeNormalized(v3(s[9], s[10], s[11]));
        const V3 up  = safeNormalized(v3(s[12], s[13], s[14]));
        const V3 rgt = safeNormalized(cross(up, fwd));
        const V3 up2 = safeNormalized(cross(fwd, rgt));
        k.rot = fromCols(fwd, rgt, up2);
        k.boost = s[15];
        k.onGround = s[16] > 0.5f ? 1 : 0;
        const bool hasFlip = s[17] > 0.5f;
        if (!k.onGround && !hasFlip) k.hasFlipped = 1;
        k.isDemoed = s[18] > 0.5f ? 1 : 0;
        k.team = s[19] > 0.5f ? 1 : 0;
        k.isSupersonic = s[21] > 0.5f ? 1 : 0;
        k.bumpOther = -1; k.ballTouchTick = -1; k.extraImpulseTick = -1000000;
        k.rngState = (int)hmix(aux.seed, (unsigned)i, (unsigned)c + 17u);
        s += 22;
    }
    PadState pads{};
    padsInit(pads);
    for (int p = 0; p < N_PADS; p++) {
        if (s[p] < 0.5f) pads.cooldown[p] = p < 6 ? 10.f : 4.f;
    }
    bpInitProxies(ball, cars, NC);
    stBall(ball, g, i, nSims);
    for (int c = 0; c < NC; c++) stCar(cars[c], g, c, i, nSims);
    stPadsT<NC>(pads, g, i, nSims);
    stI(g, TICK_W_T<NC>(), i, nSims, 0);
    aux.touched[i] = 0;
    aux.hasDynImp[i] = 0;
}

// ---------------------------------------------------------------- host side + CUDA Graph capture
struct Arena {
    ArenaView dv;
    std::vector<void*> allocs;
};

struct Env {
    Arena* arena;
    int nSims, nCars, tickSkip;
    int bodyId = BODY_OCTANE;
    unsigned counter = 0;
    uint32_t* state = nullptr;
    Aux aux{};
    // Cached CUDA graph for zero-overhead multi-tick step launches
    cudaGraphExec_t graphExec = nullptr;
    const float* graphCtl = nullptr;
    int32_t* graphGoal = nullptr;
    int graphBody = -1;
};

static void invalidateGraph(Env* e) {
    if (e->graphExec) {
        cudaGraphExecDestroy(e->graphExec);
        e->graphExec = nullptr;
    }
    e->graphCtl = nullptr;
    e->graphGoal = nullptr;
    e->graphBody = -1;
}

template <int NC>
static void enqueueStepT(Env* e, const float* ctl, int32_t* goal, cudaStream_t s) {
    const int n = e->nSims;
    const int bsCar = 128, nbCar = (n * NC + bsCar - 1) / bsCar;
    const int bsFast = 128, nbFast = (n + bsFast - 1) / bsFast;
    const int bsSlow = 64, nbSlow = (n + bsSlow - 1) / bsSlow;
    for (int t = 0; t < e->tickSkip; t++) {
        kCarPreTickT<NC><<<nbCar, bsCar, 0, s>>>(e->arena->dv, e->state, n, ctl, goal, e->aux, e->bodyId, t);
        kFastStepT<NC><<<nbFast, bsFast, 0, s>>>(e->arena->dv, e->state, n, ctl, goal, e->aux, e->bodyId, t);
        kSlowStepT<NC><<<nbSlow, bsSlow, 0, s>>>(e->arena->dv, e->state, n, ctl, goal, e->aux, e->bodyId, t);
    }
}

template <class T> static T* upload(const std::vector<T>& v, std::vector<void*>& allocs)
{
    T* d = nullptr;
    if (cudaMalloc(&d, v.size() * sizeof(T) + 16) != cudaSuccess) return nullptr;
    allocs.push_back(d);
    if (cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) return nullptr;
    return d;
}

BSIM_API void* bsim_arena_load(const char* meshDir)
{
    ArenaHost ah;
    if (!ah.load(meshDir)) { g_err = std::string("could not load collision meshes from ") + meshDir; return nullptr; }
    Arena* a = new Arena;
    ArenaView dv = ah.view();
    auto& al = a->allocs;
    dv.tris = upload(ah.tris, al);
    dv.triInfo = upload(ah.edgeInfo, al);
    dv.triMesh = upload(ah.meshOf, al);
    dv.ballGrid.cellStart = upload(ah.ballGrid.cellStart, al);
    dv.ballGrid.cellTris = upload(ah.ballGrid.cellTris, al);
    dv.carGrid.cellStart = dv.ballGrid.cellStart;
    dv.carGrid.cellTris = dv.ballGrid.cellTris;
    dv.wheelGrid.cellStart = upload(ah.wheelGrid.cellStart, al);
    dv.wheelGrid.cellTris = upload(ah.wheelGrid.cellTris, al);
    dv.bpCellStart = upload(ah.bpCellStart, al);
    dv.bpCellStatics = upload(ah.bpCellStatics, al);
    dv.staticAabb = upload(ah.staticAabb, al);
    for (void* p : al) if (!p) { g_err = "cudaMalloc/cudaMemcpy failed while uploading the arena"; return nullptr; }
    a->dv = dv;
    CarConst bodies[N_BODIES];
    for (int b = 0; b < N_BODIES; b++) carConstInitBody(bodies[b], b);
    CKR(cudaMemcpyToSymbol(cBodies, bodies, sizeof(bodies)), nullptr);
    return a;
}

BSIM_API void bsim_arena_free(void* arena)
{
    Arena* a = (Arena*)arena;
    if (!a) return;
    for (void* p : a->allocs) cudaFree(p);
    delete a;
}

BSIM_API int bsim_state_width(int nCars) { return BSIM_BALL_W + nCars * BSIM_CAR_W + BSIM_PADS_W; }

BSIM_API void* bsim_create(void* arena, int nSims, int nCars, int tickSkip, uint32_t seed)
{
    if (!arena) { g_err = "arena is NULL"; return nullptr; }
    if (nCars < 2 || nCars > MAX_CARS_SIM || nCars % 2) { g_err = "n_cars must be 2, 4 or 6"; return nullptr; }
    if (nSims < 1 || tickSkip < 1) { g_err = "n_sims and tick_skip must be >= 1"; return nullptr; }
    Env* e = new Env;
    e->arena = (Arena*)arena;
    e->nSims = nSims; e->nCars = nCars; e->tickSkip = tickSkip;
    e->bodyId = BODY_OCTANE;
    e->counter = 0;
    const int totalW = (nCars == 2) ? TOTAL_W_T<2>() : ((nCars == 4) ? TOTAL_W_T<4>() : TOTAL_W_T<6>());
    CKR(cudaMalloc(&e->state, (size_t)totalW * 4 * nSims), nullptr);
    CKR(cudaMalloc(&e->aux.touched, sizeof(int32_t) * nSims), nullptr);
    CKR(cudaMalloc(&e->aux.ft, (size_t)6 * nCars * nSims * sizeof(float)), nullptr);
    CKR(cudaMalloc(&e->aux.dynImp, (size_t)6 * (1 + nCars) * nSims * sizeof(float)), nullptr);
    CKR(cudaMalloc(&e->aux.hasDynImp, (size_t)nSims), nullptr);
    CKR(cudaMalloc(&e->aux.slowList, sizeof(int32_t) * nSims), nullptr);
    CKR(cudaMalloc(&e->aux.slowCount, sizeof(int32_t)), nullptr);
    CKR(cudaMalloc(&e->aux.dCounter, sizeof(uint32_t)), nullptr);
    CKR(cudaMemset(e->aux.dynImp, 0, (size_t)6 * (1 + nCars) * nSims * sizeof(float)), nullptr);
    CKR(cudaMemset(e->aux.hasDynImp, 0, (size_t)nSims), nullptr);
    CKR(cudaMemset(e->aux.slowCount, 0, sizeof(int32_t)), nullptr);
    CKR(cudaMemset(e->aux.dCounter, 0, sizeof(uint32_t)), nullptr);
    e->aux.seed = seed;
    const int bs = 128, nb = (nSims + bs - 1) / bs;
    if (nCars == 2) kResetT<2><<<nb, bs>>>(e->state, nSims, nullptr, e->aux, 0u, 1, e->bodyId);
    else if (nCars == 4) kResetT<4><<<nb, bs>>>(e->state, nSims, nullptr, e->aux, 0u, 1, e->bodyId);
    else kResetT<6><<<nb, bs>>>(e->state, nSims, nullptr, e->aux, 0u, 1, e->bodyId);
    CKR(cudaDeviceSynchronize(), nullptr);
    return e;
}

BSIM_API void bsim_free(void* env)
{
    Env* e = (Env*)env;
    if (!e) return;
    invalidateGraph(e);
    cudaFree(e->state);
    cudaFree(e->aux.touched);
    cudaFree(e->aux.ft);
    cudaFree(e->aux.dynImp);
    cudaFree(e->aux.hasDynImp);
    cudaFree(e->aux.slowList);
    cudaFree(e->aux.slowCount);
    cudaFree(e->aux.dCounter);
    delete e;
}

BSIM_API int bsim_set_body(void* env, int bodyId)
{
    Env* e = (Env*)env;
    if (!e || bodyId < 0 || bodyId >= N_BODIES) { g_err = "invalid body_id (must be 0..5)"; return 1; }
    if (e->bodyId != bodyId) {
        e->bodyId = bodyId;
        invalidateGraph(e);
    }
    return 0;
}

BSIM_API int bsim_reset(void* env, const uint8_t* mask, void* stream)
{
    Env* e = (Env*)env;
    cudaStream_t s = (cudaStream_t)stream;
    const int bs = 128, nb = (e->nSims + bs - 1) / bs;
    const unsigned cnt = e->counter++;
    if (e->nCars == 2) kResetT<2><<<nb, bs, 0, s>>>(e->state, e->nSims, mask, e->aux, cnt, 0, e->bodyId);
    else if (e->nCars == 4) kResetT<4><<<nb, bs, 0, s>>>(e->state, e->nSims, mask, e->aux, cnt, 0, e->bodyId);
    else kResetT<6><<<nb, bs, 0, s>>>(e->state, e->nSims, mask, e->aux, cnt, 0, e->bodyId);
    CKR(cudaGetLastError(), 1);
    return 0;
}

BSIM_API int bsim_step(void* env, const float* ctl, int32_t* goal, void* stream)
{
    Env* e = (Env*)env;
    cudaStream_t s = (cudaStream_t)stream;
    // Capture into a CUDA Graph when stream is non-default (PyTorch always uses a stream, or we use a dedicated capture stream)
    if (!e->graphExec || e->graphCtl != ctl || e->graphGoal != goal || e->graphBody != e->bodyId) {
        invalidateGraph(e);
        cudaStream_t capStream = s;
        bool ownStream = (capStream == nullptr);
        if (ownStream) CKR(cudaStreamCreateWithFlags(&capStream, cudaStreamNonBlocking), 1);
        cudaError_t ce = cudaStreamBeginCapture(capStream, cudaStreamCaptureModeThreadLocal);
        if (ce == cudaSuccess) {
            if (e->nCars == 2) enqueueStepT<2>(e, ctl, goal, capStream);
            else if (e->nCars == 4) enqueueStepT<4>(e, ctl, goal, capStream);
            else enqueueStepT<6>(e, ctl, goal, capStream);
            cudaGraph_t graph = nullptr;
            ce = cudaStreamEndCapture(capStream, &graph);
            if (ce == cudaSuccess && graph != nullptr) {
                ce = cudaGraphInstantiate(&e->graphExec, graph, nullptr, nullptr, 0);
                cudaGraphDestroy(graph);
                if (ce == cudaSuccess) {
                    e->graphCtl = ctl;
                    e->graphGoal = goal;
                    e->graphBody = e->bodyId;
                }
            }
        }
        if (ownStream) cudaStreamDestroy(capStream);
    }
    if (e->graphExec) {
        CKR(cudaGraphLaunch(e->graphExec, s), 1);
        return 0;
    }
    // Fallback direct enqueue if capture was not permitted (e.g. caller is capturing an outer graph)
    if (e->nCars == 2) enqueueStepT<2>(e, ctl, goal, s);
    else if (e->nCars == 4) enqueueStepT<4>(e, ctl, goal, s);
    else enqueueStepT<6>(e, ctl, goal, s);
    CKR(cudaGetLastError(), 1);
    return 0;
}

BSIM_API int bsim_export(void* env, float* out, void* stream)
{
    Env* e = (Env*)env;
    cudaStream_t s = (cudaStream_t)stream;
    const int bs = 128, nb = (e->nSims + bs - 1) / bs;
    if (e->nCars == 2) kExportT<2><<<nb, bs, 0, s>>>(e->state, e->nSims, e->aux, out);
    else if (e->nCars == 4) kExportT<4><<<nb, bs, 0, s>>>(e->state, e->nSims, e->aux, out);
    else kExportT<6><<<nb, bs, 0, s>>>(e->state, e->nSims, e->aux, out);
    CKR(cudaGetLastError(), 1);
    return 0;
}

BSIM_API int bsim_set_state(void* env, const float* stateIn, const uint8_t* mask, void* stream)
{
    Env* e = (Env*)env;
    cudaStream_t s = (cudaStream_t)stream;
    const int bs = 128, nb = (e->nSims + bs - 1) / bs;
    if (e->nCars == 2) kSetStateT<2><<<nb, bs, 0, s>>>(e->state, e->nSims, stateIn, mask, e->aux);
    else if (e->nCars == 4) kSetStateT<4><<<nb, bs, 0, s>>>(e->state, e->nSims, stateIn, mask, e->aux);
    else kSetStateT<6><<<nb, bs, 0, s>>>(e->state, e->nSims, stateIn, mask, e->aux);
    CKR(cudaGetLastError(), 1);
    return 0;
}
