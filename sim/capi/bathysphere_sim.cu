// Bathysphere – C interface of the GPU simulator.
// Every tick runs these kernels, a whole step is captured into one CUDA graph:
//   1. kCarPreTickT : one thread per car. Controls, wheels, forces.
//   2. kFastStepT   : one thread per match. Closed-form step if nothing touches anything, otherwise the match goes on a list.
//   3. kCarTrisT, kTriGjkT, kCarArenaT : contacts between car bodies and the arena, for the cars of the listed matches. One
//                     thread per car, then per (car, triangle), then per car again.
//   4. kSlowStepT   : one thread per listed match. All other contacts and Bullet's solver.
// Every stage only gets work that is really there, so threads of a warp do similar things. Results do not depend on the order.
// Compact bit-packed SoA state fits entirely in L2 cache (16,384 arenas: 7.6 MB 1v1, 13.1 MB 2v2, 18.6 MB 3v3).
#include <algorithm>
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
BSIM_API int bsim_version() { return 4; }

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
    f |= (uint32_t)(k.autoFlipTorqueScale > 0.f)    << 22;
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
    k.autoFlipTorqueScale = ((f >> 22) & 1u) ? 1.f : -1.f;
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
    k.wheelNormal         = v3(ldF(g, b + 26, i, n), ldF(g, b + 30, i, n), ldF(g, b + 33, i, n));
    k.airTimeSinceJump    = ldF(g, b + 27, i, n);
    k.handbrakeVal        = ldF(g, b + 28, i, n);
    k.boostingTime        = ldF(g, b + 29, i, n);
    k.supersonicTime      = ldF(g, b + 31, i, n);
    k.autoFlipTimer       = ldF(g, b + 32, i, n);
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
    stF(g, b + 26, i, n, k.wheelNormal.x);
    stF(g, b + 27, i, n, k.airTimeSinceJump);
    stF(g, b + 28, i, n, k.handbrakeVal);
    stF(g, b + 29, i, n, k.boostingTime);
    stF(g, b + 30, i, n, k.wheelNormal.y);
    stF(g, b + 31, i, n, k.supersonicTime);
    stF(g, b + 32, i, n, k.autoFlipTimer);
    stF(g, b + 33, i, n, k.wheelNormal.z);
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
__device__ __forceinline__ V3 ldVel0(const float* __restrict__ ft, int nCars, int c, int i, int n) { return ldV3((const uint32_t*)ft, 6 * nCars + 3 * c, i, n); }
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
    float*   ft;            // [9 * NC * nSims] totalForce, totalTorque & velocity at the start of the tick between Stage 1 and Stage 2/4
    uint8_t* respawnDue;    // [nSims] 1 if a demoed car may come back in the next tick
    int32_t* slowList;      // [nSims] compacted slow sim indices
    int32_t* slowCount;     // [3] slow sims on the current tick, cars in them that are close to the arena, triangles close to those
    int32_t* nearList;      // [NC * nSims] those cars, as (position in slowList) + car * nSims
    uint32_t* hitCount;     // [NC * nSims] contacts of the car with the arena, bit 31: touched it. Same index as nearList
    int32_t* triCount;      // [NC * nSims] triangles close to the car or TRIS_IN_PLACE. Same index
    int32_t* triFirst;      // [NC * nSims] where they begin in the three lists of all close triangles:
    int32_t* triSlot;       // [triRoom] index of the car
    int32_t* tris;          // [triRoom] triangle, after the GJK ~triangle if it is no contact
    float*   triHits;       // [7 * triRoom] normal, point and distance
    int32_t  triRoom;
    float*   hits;          // [HIT_WORDS * NC * nSims] the contacts themselves, see StoredHits
    // Contact points the game keeps for the next tick, only read and written by cars that touch something. A stamp is the
    // tick << 4 | number of points, see keptCount.
    uint32_t* keptStamp;    // [(NC + pairs) * nSims] per car (arena), then per pair of cars
    KeptPoint* keptArena;   // [nSims * NC * KEPT_POINTS] whole points one after the other: few cars need them
    KeptPoint* keptPair;    // [nSims * pairs * MANIFOLD_POINTS]
    int32_t* noTouchTicks;  // [nSims] physics ticks since the last ball touch (bsim_transition)
    int32_t* epTicks;       // [nSims] physics ticks since the episode started (bsim_transition)
    uint32_t* dCounter;     // [1] monotonic step counter on GPU (for graph reuse)
    uint32_t seed;
};

template <int NC> constexpr int PAIRS_T() { return NC * (NC - 1) / 2; }
__device__ __forceinline__ uint32_t keptStampOf(int tick, int count) { return (uint32_t)tick << 4 | (uint32_t)count; }
__device__ __forceinline__ int keptCount(uint32_t stamp, int tick) { return stamp >> 4 == ((uint32_t)(tick - 1) & 0x0FFFFFFFu) ? (int)(stamp & 15u) : 0; }

template <int NC>
__device__ __forceinline__ void forgetContacts(const Aux& aux, int i, int nSims)
{
    for (int k = 0; k < NC + PAIRS_T<NC>(); k++) aux.keptStamp[(size_t)k * nSims + i] = 0;
}

// Contacts between car bodies and the arena, found by kCarArenaT for the match at position `at` of slowList.
constexpr int MAX_TRIS = 250;          // per car; with more, or without room in the lists, the car does everything itself
constexpr int TRIS_IN_PLACE = -1;
constexpr int HIT_W = 8, HIT_WORDS = 3 + CAR_MAX_ROWS * HIT_W;
template <int NC>
struct StoredHits {
    const Aux& aux;
    size_t at, nSims, stride;
    int i, tick;
    int n[MAX_CARS_SIM];
    __device__ __forceinline__ float word(int c, int w) const { return aux.hits[(size_t)w * stride + c * nSims + at]; }
    __device__ __forceinline__ V3 vec(int c, int w) const { return v3(word(c, w), word(c, w + 1), word(c, w + 2)); }
    __device__ __forceinline__ void find(const ArenaView&, CarState* cars, const bool*, int nCars, const CarConst&)
    {
        for (int c = 0; c < nCars; c++) {
            const uint32_t v = aux.hitCount[c * nSims + at];
            n[c] = (int)(v & 0xFFu);
            if (v >> 31) { cars[c].worldContact = 1; cars[c].worldContactNormal = vec(c, 0); }
        }
    }
    __device__ __forceinline__ int count(int c) const { return n[c]; }
    __device__ __forceinline__ int obj(int c, int j) const { return __float_as_int(word(c, 3 + j * HIT_W)); }
    __device__ __forceinline__ CarHit get(int c, int j) const
    {
        const int w = 3 + j * HIT_W;
        return {vec(c, w + 1), vec(c, w + 4), word(c, w + 7), __float_as_int(word(c, w))};
    }
    __device__ __forceinline__ KeptPoint* pairPoints(int pair) const { return aux.keptPair + ((size_t)i * PAIRS_T<NC>() + pair) * MANIFOLD_POINTS; }
    __device__ __forceinline__ int pairCount(int pair) const { return keptCount(aux.keptStamp[(size_t)(NC + pair) * nSims + i], tick); }
    __device__ __forceinline__ KeptPoint pairPoint(int pair, int j) const { return pairPoints(pair)[j]; }
    __device__ __forceinline__ void keepPair(int pair, const CPoint* pt, int count)
    {
        aux.keptStamp[(size_t)(NC + pair) * nSims + i] = keptStampOf(tick, count);
        KeptPoint* p = pairPoints(pair);
        for (int j = 0; j < count; j++) p[j] = {pt[j].locA, pt[j].locB, pt[j].n, 0};
    }
};

// ---------------------------------------------------------------- Stage 1: controls, wheels and forces of every car
// Wheels can stand on another car or push the ball, so close cars influence each other in this stage. To get the same result
// in every run they are processed in the order of RocketSim, one after the other, by the thread of the first car in the
// group. Returns the cars thread `self` has to process as a bit mask: only itself in most cases, 0 if another thread does it.
// Reads nothing that this stage writes: positions only change when a car respawns, and then the whole match is one group.
template <int NC>
__device__ __forceinline__ unsigned carsToProcess(const uint32_t* __restrict__ g, int i, int nSims, const Aux& aux, const CarConst& K, int self)
{
    if (aux.respawnDue[i]) return self == 0 ? (1u << NC) - 1u : 0u;
    const V3 bp = ldV3(g, 0, i, nSims);
    const float rb = K.boundingR + BALL_R_BT + 1.5f, rc = 2.f * K.boundingR + 1.5f;
    V3 pos[NC];
    bool atBall[NC];
    unsigned group[NC];
#pragma unroll
    for (int c = 0; c < NC; c++) {
        pos[c] = ldV3(g, CAR_W0 + c * CAR_WN, i, nSims);
        const V3 d = pos[c] - bp;
        atBall[c] = dot(d, d) <= rb * rb;
        unsigned m = 1u << c;
#pragma unroll
        for (int o = 0; o < c; o++) {
            const V3 q = pos[c] - pos[o];
            if (dot(q, q) <= rc * rc || (atBall[c] && atBall[o])) m |= group[o];
        }
        group[c] = m;
#pragma unroll
        for (int o = 0; o < c; o++) if ((m >> o) & 1u) group[o] = m;
    }
    unsigned mine = 0;
#pragma unroll
    for (int c = 0; c < NC; c++) if (c == self) mine = group[c];
    return (mine & ((1u << self) - 1u)) ? 0u : mine;
}

template <int NC>
__device__ __forceinline__ void preTickCar(const ArenaView& A, uint32_t* __restrict__ g, int nSims, const float* __restrict__ ctlIn,
                                           const Aux& aux, int bodyId, int i, int c)
{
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

    // Wheels push the ball or the car they stand on right away: the cars of this group that follow see the new speed, as in
    // the game. Everything that is close enough to be pushed belongs to the group, so no other thread touches it.
    for (int d = 0; d < dynOut.count; d++) {
        const DynWheelImp& p = dynOut.imp[d];
        const int w = p.target ? CAR_W0 + (p.target - 1) * CAR_WN + 3 : 3;       // velocity, followed by the spin
        stV3(g, w, i, nSims, ldV3(g, w, i, nSims) + p.dVel);
        stV3(g, w + 3, i, nSims, ldV3(g, w + 3, i, nSims) + p.dAng);
        if (!p.target) stI(g, 9, i, nSims, 0);      // wakes the ball up
    }

    stCar(car, g, c, i, nSims);
    stFT(aux.ft, c, i, nSims, car.totalForce, car.totalTorque);
    if (pBall || pCars) stV3((uint32_t*)aux.ft, 6 * NC + 3 * c, i, nSims, car.vel0);     // only hits need it
}


// FREEZE_ON_GOAL: a match that scored stands still for the remaining ticks of the step, so its final state survives.
template <int NC, bool FREEZE_ON_GOAL>
__global__ void __launch_bounds__(128)
kCarPreTickT(ArenaView A, uint32_t* __restrict__ g, int nSims, const float* __restrict__ ctlIn,
             int32_t* __restrict__ goal, Aux aux, int bodyId, int subTick)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid == 0) {
        aux.slowCount[0] = aux.slowCount[1] = aux.slowCount[2] = 0;
        if (subTick == 0) (*aux.dCounter)++;
    }
    if (tid >= nSims * NC) return;
    const int self = tid / nSims;
    const int i = tid - self * nSims;
    if (subTick == 0 && self == 0) {
        aux.touched[i] = 0;
        goal[i] = 0;
    }
    if constexpr (FREEZE_ON_GOAL) {
        if (subTick > 0 && goal[i] != 0) return;
    }
    for (unsigned todo = carsToProcess<NC>(g, i, nSims, aux, cBodies[bodyId], self); todo; todo &= todo - 1u)
        preTickCar<NC>(A, g, nSims, ctlIn, aux, bodyId, i, __ffs(todo) - 1);
}

// ---------------------------------------------------------------- Stage 2: Zero-stack fast path + warp compaction
// Does the match need the full contact solver in this tick? Otherwise nothing touches anything (or only the ball the floor).
template <int NC>
__device__ __forceinline__ bool needsContacts(const ArenaView& A, const uint32_t* __restrict__ g, int nSims, const Aux& aux, int bodyId, int i)
{
    const CarConst& K = cBodies[bodyId];
    BallState ball;
    bool needFull = false;
    ldBall(ball, g, i, nSims);
    // Check if ball is outside safe octagonal interior (needs arena meshes/walls/goals)
    needFull = !inBallSafe(A, ball.pos);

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
    return needFull;
}

template <int NC>
__device__ __forceinline__ void stepFree(const ArenaView& A, uint32_t* __restrict__ g, int nSims, const float* __restrict__ ctlIn,
                                         const Aux& aux, int bodyId, int i)
{
    const CarConst& K = cBodies[bodyId];
    BallState ball;
    ldBall(ball, g, i, nSims);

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
    bool respawn = false;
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
        respawn |= car.isDemoed && car.demoRespawnTimer <= 2.f * TICK_DT;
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
    aux.respawnDue[i] = respawn;
}

// Appends the values of all threads of a warp with `mine` to a list, in one piece. Returns the position, -1 without `mine`.
__device__ __forceinline__ int appendTo(int32_t* list, int32_t* count, bool mine, int value)
{
    const unsigned mask = __ballot_sync(0xFFFFFFFFu, mine);
    if (!mask) return -1;
    const int lane = threadIdx.x & 31, leader = __ffs(mask) - 1;
    int base = 0;
    if (lane == leader) base = atomicAdd(count, __popc(mask));
    base = __shfl_sync(0xFFFFFFFFu, base, leader);
    if (!mine) return -1;
    const int pos = base + __popc(mask & ((1u << lane) - 1u));
    list[pos] = value;
    return pos;
}

template <int NC, bool FREEZE_ON_GOAL>
__global__ void __launch_bounds__(128, 4)
kFastStepT(ArenaView A, uint32_t* __restrict__ g, int nSims, const float* __restrict__ ctlIn,
           int32_t* __restrict__ goal, Aux aux, int bodyId, int subTick)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const bool valid = i < nSims;
    bool frozen = false;
    if constexpr (FREEZE_ON_GOAL) frozen = valid && subTick > 0 && goal[i] != 0;
    const bool needFull = valid && !frozen && needsContacts<NC>(A, g, nSims, aux, bodyId, i);

    // Warp-aggregated compaction of slow sims into aux.slowList!
    const int at = appendTo(aux.slowList, &aux.slowCount[0], valid && needFull, i);
#pragma unroll
    for (int c = 0; c < NC; c++) {      // and of their cars that may touch the arena
        bool near = false;
        if (at >= 0) {
            const int cb = CAR_W0 + c * CAR_WN;
            const uint32_t fl = ldU(g, cb + 36, i, nSims);
            const M3 rot = {ldV3(g, cb + 9, i, nSims), ldV3(g, cb + 12, i, nSims), ldV3(g, cb + 15, i, nSims)};
            near = !((fl >> 10) & 1u) && !((fl >> 13) & 1u) && carNearArena(A, ldV3(g, cb, i, nSims), rot, cBodies[bodyId]);
            aux.hitCount[(size_t)c * nSims + at] = 0;
        }
        appendTo(aux.nearList, &aux.slowCount[1], near, at + c * nSims);
    }

    if (valid && !frozen && !needFull) stepFree<NC>(A, g, nSims, ctlIn, aux, bodyId, i);
}

// ---------------------------------------------------------------- Stage 3: contacts between car bodies and the arena
// The most expensive search of all. Three kernels, so that nobody waits for a car that is close to many triangles: list the
// close triangles of every car, run the GJK for every (car, triangle), put the contacts together in the order of Bullet.
struct NearCar {
    int slot, i;
    V3 pos;
    M3 rot;
};
template <int NC>
__device__ __forceinline__ NearCar loadNear(const uint32_t* g, int nSims, const Aux& aux, int slot)
{
    const int c = slot / nSims, i = aux.slowList[slot - c * nSims], cb = CAR_W0 + c * CAR_WN;
    return {slot, i, ldV3(g, cb, i, nSims), {ldV3(g, cb + 9, i, nSims), ldV3(g, cb + 12, i, nSims), ldV3(g, cb + 15, i, nSims)}};
}

template <int NC>
__global__ void __launch_bounds__(128)
kCarTrisT(ArenaView A, const uint32_t* __restrict__ g, int nSims, Aux aux, int bodyId)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= aux.slowCount[1]) return;
    const NearCar car = loadNear<NC>(g, nSims, aux, aux.nearList[tid]);
    const CarConst& K = cBodies[bodyId];
    const V3 cOrig = mul(car.rot, K.hitboxOfs) + car.pos;
    uint16_t found[MAX_TRIS];
    int n = 0;
    if (!inBallSafe(A, cOrig)) {
        CarWorldCtx x;
        x.pos = car.pos; x.rot = car.rot; x.thr = K.contactThr;
        TriSearch search(A, x, K, cOrig);
        TriData tri;
        for (int ti; (ti = search.next(tri)) >= 0; n++) {
            if (n == MAX_TRIS) { n = TRIS_IN_PLACE; break; }
            found[n] = (uint16_t)ti;
        }
    }
    if (n > 0) {
        const int at = atomicAdd(&aux.slowCount[2], n);
        if (at + n <= aux.triRoom) {
            aux.triFirst[car.slot] = at;
            for (int k = 0; k < n; k++) { aux.triSlot[at + k] = car.slot; aux.tris[at + k] = found[k]; }
        } else {                                        // no room left
            for (int k = at; k < aux.triRoom; k++) aux.triSlot[k] = -1;
            n = TRIS_IN_PLACE;
        }
    }
    aux.triCount[car.slot] = n;
}

template <int NC>
__global__ void __launch_bounds__(64)
kTriGjkT(ArenaView A, const uint32_t* __restrict__ g, int nSims, Aux aux, int bodyId)
{
    const CarConst& K = cBodies[bodyId];
    const int n = min(aux.slowCount[2], aux.triRoom);
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < n; t += gridDim.x * blockDim.x) {
        if (aux.triSlot[t] < 0) continue;
        const NearCar car = loadNear<NC>(g, nSims, aux, aux.triSlot[t]);
        const V3 cOrig = mul(car.rot, K.hitboxOfs) + car.pos;
        V3 nB, pB;
        float d;
        const int ti = aux.tris[t];
        if (carTriGjk(car.rot, cOrig, K, loadTri(A.tris + ti), nB, pB, d)) {
            const float v[7] = {nB.x, nB.y, nB.z, pB.x, pB.y, pB.z, d};
#pragma unroll
            for (int j = 0; j < 7; j++) aux.triHits[(size_t)j * aux.triRoom + t] = v[j];
        } else {
            aux.tris[t] = ~ti;
        }
    }
}

struct StoredTris {
    const ArenaView& A;
    const Aux& aux;
    int n, at;
    __device__ __forceinline__ int next(TriData& tri, bool& hit, V3& nB, V3& pB, float& d)
    {
        if (n-- <= 0) return -1;
        const int t = at++;
        const int ti = aux.tris[t];
        hit = ti >= 0;
        if (!hit) return ~ti;
        tri = loadTri(A.tris + ti);
        auto v = [&](int j) { return aux.triHits[(size_t)j * aux.triRoom + t]; };
        nB = v3(v(0), v(1), v(2)); pB = v3(v(3), v(4), v(5)); d = v(6);
        return ti;
    }
};

template <int NC>
__global__ void __launch_bounds__(64, 2)
kCarArenaT(ArenaView A, const uint32_t* __restrict__ g, int nSims, Aux aux, int bodyId)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= aux.slowCount[1]) return;
    const NearCar car = loadNear<NC>(g, nSims, aux, aux.nearList[tid]);
    const int slot = car.slot;
    const int nTris = aux.triCount[slot];
    StoredTris tris{A, aux, nTris, nTris > 0 ? aux.triFirst[slot] : 0};
    CarHit hit[CAR_MAX_ROWS];
    bool touches; V3 normal;
    const int c = slot / nSims, tick = ldI(g, TICK_W_T<NC>(), car.i, nSims);
    KeptSet keep;
    uint32_t& stamp = aux.keptStamp[(size_t)c * nSims + car.i];
    KeptPoint* const kept = aux.keptArena + ((size_t)car.i * NC + c) * KEPT_POINTS;
    keep.n = keptCount(stamp, tick);
    for (int j = 0; j < keep.n; j++) keep.p[j] = kept[j];
    const int n = carArenaHits(A, car.pos, car.rot, cBodies[bodyId], hit, touches, normal, nTris == TRIS_IN_PLACE ? nullptr : &tris, &keep);
    if (!touches && n == 0) return;
    stamp = keptStampOf(tick, keep.n);
    for (int j = 0; j < keep.n; j++) kept[j] = keep.p[j];
    const size_t stride = (size_t)nSims * NC;
    float* p = aux.hits + slot;
    auto put = [&](V3 v) { p[0] = v.x; p[stride] = v.y; p[2 * stride] = v.z; p += 3 * stride; };
    put(normal);
    for (int j = 0; j < n; j++) {
        *p = __int_as_float(hit[j].obj); p += stride;
        put(hit[j].n);
        put(hit[j].rel);
        *p = hit[j].dist; p += stride;
    }
    aux.hitCount[slot] = (uint32_t)n | (touches ? 1u << 31 : 0u);
}

// ---------------------------------------------------------------- Stage 4: Compacted slow Bullet contact solver
template <int NC, bool FREEZE_ON_GOAL>
__device__ __forceinline__ void stepContacts(const ArenaView& A, uint32_t* __restrict__ g, int nSims, const float* __restrict__ ctlIn,
                                             int32_t* __restrict__ goal, const Aux& aux, int bodyId, int subTick, int i, int at)
{
    const CarConst& K = cBodies[bodyId];
    BallState ball;
    CarState cars[NC];
    PadState pads;
    ldBall(ball, g, i, nSims);
#pragma unroll
    for (int c = 0; c < NC; c++) {
        ldCar(cars[c], g, c, i, nSims);
        ldFT(aux.ft, c, i, nSims, cars[c].totalForce, cars[c].totalTorque);
        cars[c].vel0 = ldVel0(aux.ft, NC, c, i, nSims);
    }
    ldPadsT<NC>(pads, g, i, nSims);
    int tick = ldI(g, TICK_W_T<NC>(), i, nSims);

    PadTick pt;
    padsPreTick(pads, pt);
    StoredHits<NC> hits{aux, (size_t)at, (size_t)nSims, (size_t)nSims * NC, i, tick, {}};
    physicsStepFullT<NC>(A, ball, cars, NC, K, tick, hits);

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
        if constexpr (!FREEZE_ON_GOAL) {
            const unsigned key = hmix(aux.seed, (unsigned)i, (*aux.dCounter) * 31u + (unsigned)subTick);
            kickoffKeepBroadphaseT<NC>(ball, cars, pads, tick, key, K.spawnZ);
            forgetContacts<NC>(aux, i, nSims);
        }
    }

    bool respawn = false;
#pragma unroll
    for (int c = 0; c < NC; c++) respawn |= cars[c].isDemoed && cars[c].demoRespawnTimer <= 2.f * TICK_DT;
    aux.respawnDue[i] = respawn;
    stBall(ball, g, i, nSims);
#pragma unroll
    for (int c = 0; c < NC; c++) stCar(cars[c], g, c, i, nSims);
    stPadsT<NC>(pads, g, i, nSims);
    stI(g, TICK_W_T<NC>(), i, nSims, tick);
}

template <int NC, bool FREEZE_ON_GOAL>
__global__ void __launch_bounds__(64, 2)
kSlowStepT(ArenaView A, uint32_t* __restrict__ g, int nSims, const float* __restrict__ ctlIn,
           int32_t* __restrict__ goal, Aux aux, int bodyId, int subTick)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= *aux.slowCount) return;
    const int i = aux.slowList[tid];

    stepContacts<NC, FREEZE_ON_GOAL>(A, g, nSims, ctlIn, goal, aux, bodyId, subTick, i, tid);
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
    forgetContacts<NC>(aux, i, nSims);
    aux.respawnDue[i] = 1;
    aux.noTouchTicks[i] = 0;
    aux.epTicks[i] = 0;
}

// Zero-stack direct SoA export: reads ONLY the exported fields + 2-word pad inactiveMask!
template <int NC>
__device__ __forceinline__ void exportSimT(const uint32_t* g, int i, int nSims, int bits, float* out)
{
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
__global__ void kExportT(const uint32_t* __restrict__ g, int nSims, const Aux aux, float* __restrict__ out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nSims) exportSimT<NC>(g, i, nSims, aux.touched[i], out);
}

// ---------------------------------------------------------------- Transition: final state, episode end, reset, new state
template <int NC>
__global__ void __launch_bounds__(128)
kFinishTransitionT(uint32_t* g, int nSims, int tickSkip, int maxTicks, int noTouchTicks, int bodyId,
                   const int32_t* __restrict__ goal, Aux aux, uint8_t* __restrict__ done,
                   float* finalOut, float* stateOut)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nSims) return;
    const int bits = aux.touched[i];
    exportSimT<NC>(g, i, nSims, bits, finalOut);

    const int nt = bits ? 0 : aux.noTouchTicks[i] + tickSkip;
    const int et = aux.epTicks[i] + tickSkip;
    const bool scored = goal[i] != 0;
    const bool timeout = !scored && ((maxTicks > 0 && et >= maxTicks) || (noTouchTicks > 0 && nt >= noTouchTicks));
    done[i] = scored ? 1 : (timeout ? 2 : 0);
    if (!scored && !timeout) {
        aux.noTouchTicks[i] = nt;
        aux.epTicks[i] = et;
        exportSimT<NC>(g, i, nSims, bits, stateOut);
        return;
    }

    BallState ball;
    CarState cars[NC];
    PadState pads;
    ldBall(ball, g, i, nSims);
#pragma unroll
    for (int c = 0; c < NC; c++) ldCar(cars[c], g, c, i, nSims);
    int tick = ldI(g, TICK_W_T<NC>(), i, nSims);
    const unsigned key = hmix(aux.seed, (unsigned)i, (*aux.dCounter) * 31u + 7u);
    kickoffKeepBroadphaseT<NC>(ball, cars, pads, tick, key, cBodies[bodyId].spawnZ);
    stBall(ball, g, i, nSims);
#pragma unroll
    for (int c = 0; c < NC; c++) stCar(cars[c], g, c, i, nSims);
    stPadsT<NC>(pads, g, i, nSims);
    stI(g, TICK_W_T<NC>(), i, nSims, tick);
    aux.touched[i] = 0;
    forgetContacts<NC>(aux, i, nSims);
    aux.respawnDue[i] = 1;
    aux.noTouchTicks[i] = 0;
    aux.epTicks[i] = 0;
    exportSimT<NC>(g, i, nSims, 0, stateOut);
}

// ---------------------------------------------------------------- Ball prediction (no cars, live state untouched)
__global__ void __launch_bounds__(64)
kPredictBall(ArenaView A, int nSims, int stateW, const float* __restrict__ stateIn, float* __restrict__ out,
             int nSteps, int tickSkip)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nSims) return;
    const float* st = stateIn + (size_t)i * stateW;
    BallState b{};
    b.pos = v3(st[0], st[1], st[2]) * UU_TO_BT;
    b.vel = v3(st[3], st[4], st[5]) * UU_TO_BT;
    b.ang = v3(st[6], st[7], st[8]);
    float* row = out + (size_t)i * (size_t)(nSteps + 1) * 9;
    for (int j = 0; j < 9; j++) row[j] = st[j];
    bool scored = ballScored(b);
    for (int step = 1; step <= nSteps; step++) {
        for (int t = 0; t < tickSkip && !scored; t++) {
            ballTickAlone(A, b);
            ballFinish(b);
            scored = ballScored(b);
        }
        row += 9;
        row[0] = b.pos.x * BT_TO_UU; row[1] = b.pos.y * BT_TO_UU; row[2] = b.pos.z * BT_TO_UU;
        row[3] = b.vel.x * BT_TO_UU; row[4] = b.vel.y * BT_TO_UU; row[5] = b.vel.z * BT_TO_UU;
        row[6] = b.ang.x;            row[7] = b.ang.y;            row[8] = b.ang.z;
    }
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
        if (k.onGround) { k.wheelContacts = 15; k.wheelNormal = up2; }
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
    forgetContacts<NC>(aux, i, nSims);
    aux.respawnDue[i] = 1;
    aux.noTouchTicks[i] = 0;
    aux.epTicks[i] = 0;
}

// ---------------------------------------------------------------- host side + CUDA Graph capture
struct Arena {
    ArenaView dv;
    std::vector<void*> allocs;
};

// Arguments of a step call. A captured graph is only valid for exactly these.
struct StepArgs {
    const float* ctl = nullptr;
    int32_t* goal = nullptr;
    uint8_t* done = nullptr;        // the members from here on are only used by bsim_transition
    float* finalOut = nullptr;
    float* stateOut = nullptr;
    int maxTicks = 0, noTouchTicks = 0;
    bool operator==(const StepArgs& o) const {
        return ctl == o.ctl && goal == o.goal && done == o.done && finalOut == o.finalOut && stateOut == o.stateOut &&
               maxTicks == o.maxTicks && noTouchTicks == o.noTouchTicks;
    }
};

struct StepGraph {
    cudaGraphExec_t exec = nullptr;
    StepArgs args;
    void clear() {
        if (exec) cudaGraphExecDestroy(exec);
        exec = nullptr;
    }
};

struct Env {
    Arena* arena;
    int nSims, nCars, tickSkip;
    int bodyId = BODY_OCTANE;
    unsigned counter = 0;
    uint32_t* state = nullptr;
    Aux aux{};
    // Cached CUDA graphs for zero-overhead multi-tick step launches
    StepGraph stepGraph, transitionGraph;
};

static void invalidateGraphs(Env* e) {
    e->stepGraph.clear();
    e->transitionGraph.clear();
}

template <int NC, bool TRANSITION>
static void enqueueStepT(Env* e, const StepArgs& a, cudaStream_t s) {
    const int n = e->nSims;
    const int bsCar = 128, nbCar = (n * NC + bsCar - 1) / bsCar;
    const int bsFast = 128, nbFast = (n + bsFast - 1) / bsFast;
    const int bsSlow = 64, nbSlow = (n + bsSlow - 1) / bsSlow, nbNear = (n * NC + bsSlow - 1) / bsSlow;
    const int nbTri = std::min((e->aux.triRoom + bsSlow - 1) / bsSlow, 512);     // fills any GPU, every thread takes several if needed
    for (int t = 0; t < e->tickSkip; t++) {
        kCarPreTickT<NC, TRANSITION><<<nbCar, bsCar, 0, s>>>(e->arena->dv, e->state, n, a.ctl, a.goal, e->aux, e->bodyId, t);
        kFastStepT<NC, TRANSITION><<<nbFast, bsFast, 0, s>>>(e->arena->dv, e->state, n, a.ctl, a.goal, e->aux, e->bodyId, t);
        kCarTrisT<NC><<<nbCar, bsCar, 0, s>>>(e->arena->dv, e->state, n, e->aux, e->bodyId);
        kTriGjkT<NC><<<nbTri, bsSlow, 0, s>>>(e->arena->dv, e->state, n, e->aux, e->bodyId);
        kCarArenaT<NC><<<nbNear, bsSlow, 0, s>>>(e->arena->dv, e->state, n, e->aux, e->bodyId);
        kSlowStepT<NC, TRANSITION><<<nbSlow, bsSlow, 0, s>>>(e->arena->dv, e->state, n, a.ctl, a.goal, e->aux, e->bodyId, t);
    }
    if constexpr (TRANSITION)
        kFinishTransitionT<NC><<<nbFast, bsFast, 0, s>>>(e->state, n, e->tickSkip, a.maxTicks, a.noTouchTicks, e->bodyId,
                                                         a.goal, e->aux, a.done, a.finalOut, a.stateOut);
}

template <bool TRANSITION>
static void enqueueStep(Env* e, const StepArgs& a, cudaStream_t s) {
    if (e->nCars == 2) enqueueStepT<2, TRANSITION>(e, a, s);
    else if (e->nCars == 4) enqueueStepT<4, TRANSITION>(e, a, s);
    else enqueueStepT<6, TRANSITION>(e, a, s);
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
    CKR(cudaMalloc(&e->aux.ft, (size_t)9 * nCars * nSims * sizeof(float)), nullptr);
    CKR(cudaMalloc(&e->aux.respawnDue, (size_t)nSims), nullptr);
    CKR(cudaMalloc(&e->aux.slowList, sizeof(int32_t) * nSims), nullptr);
    CKR(cudaMalloc(&e->aux.slowCount, 3 * sizeof(int32_t)), nullptr);
    CKR(cudaMalloc(&e->aux.triCount, sizeof(int32_t) * nCars * nSims), nullptr);
    CKR(cudaMalloc(&e->aux.triFirst, sizeof(int32_t) * nCars * nSims), nullptr);
    e->aux.triRoom = 2 * nCars * nSims + 4096;       // a car is close to 0.1 triangles on average
    CKR(cudaMalloc(&e->aux.triSlot, sizeof(int32_t) * e->aux.triRoom), nullptr);
    CKR(cudaMalloc(&e->aux.tris, sizeof(int32_t) * e->aux.triRoom), nullptr);
    CKR(cudaMalloc(&e->aux.triHits, 7 * sizeof(float) * e->aux.triRoom), nullptr);
    CKR(cudaMalloc(&e->aux.nearList, sizeof(int32_t) * nCars * nSims), nullptr);
    CKR(cudaMalloc(&e->aux.hitCount, sizeof(uint32_t) * nCars * nSims), nullptr);
    CKR(cudaMalloc(&e->aux.hits, (size_t)HIT_WORDS * nCars * nSims * sizeof(float)), nullptr);
    const int pairs = nCars * (nCars - 1) / 2;
    CKR(cudaMalloc(&e->aux.keptStamp, sizeof(uint32_t) * (nCars + pairs) * nSims), nullptr);
    CKR(cudaMalloc(&e->aux.keptArena, sizeof(KeptPoint) * nCars * KEPT_POINTS * nSims), nullptr);
    CKR(cudaMalloc(&e->aux.keptPair, sizeof(KeptPoint) * pairs * MANIFOLD_POINTS * nSims), nullptr);
    CKR(cudaMalloc(&e->aux.noTouchTicks, sizeof(int32_t) * nSims), nullptr);
    CKR(cudaMalloc(&e->aux.epTicks, sizeof(int32_t) * nSims), nullptr);
    CKR(cudaMalloc(&e->aux.dCounter, sizeof(uint32_t)), nullptr);
    CKR(cudaMemset(e->aux.slowCount, 0, 3 * sizeof(int32_t)), nullptr);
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
    invalidateGraphs(e);
    cudaFree(e->state);
    cudaFree(e->aux.touched);
    cudaFree(e->aux.ft);
    cudaFree(e->aux.respawnDue);
    cudaFree(e->aux.slowList);
    cudaFree(e->aux.slowCount);
    cudaFree(e->aux.nearList);
    cudaFree(e->aux.hitCount);
    cudaFree(e->aux.hits);
    cudaFree(e->aux.triCount);
    cudaFree(e->aux.triFirst);
    cudaFree(e->aux.triSlot);
    cudaFree(e->aux.tris);
    cudaFree(e->aux.triHits);
    cudaFree(e->aux.keptStamp);
    cudaFree(e->aux.keptArena);
    cudaFree(e->aux.keptPair);
    cudaFree(e->aux.noTouchTicks);
    cudaFree(e->aux.epTicks);
    cudaFree(e->aux.dCounter);
    delete e;
}

BSIM_API int bsim_set_body(void* env, int bodyId)
{
    Env* e = (Env*)env;
    if (!e || bodyId < 0 || bodyId >= N_BODIES) { g_err = "invalid body_id (must be 0..5)"; return 1; }
    if (e->bodyId != bodyId) {
        e->bodyId = bodyId;
        invalidateGraphs(e);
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

template <bool TRANSITION>
static int launchStep(Env* e, StepGraph& g, const StepArgs& a, cudaStream_t s)
{
    // The caller records a graph of its own: become part of it.
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    if (s && cudaStreamIsCapturing(s, &status) == cudaSuccess && status != cudaStreamCaptureStatusNone) {
        enqueueStep<TRANSITION>(e, a, s);
        CKR(cudaGetLastError(), 1);
        return 0;
    }
    // Captured into a CUDA graph on the first call. PyTorch passes its own stream; for the default stream a temporary
    // one is used for the capture.
    if (!g.exec || !(g.args == a)) {
        g.clear();
        cudaStream_t capStream = s;
        const bool ownStream = (capStream == nullptr);
        if (ownStream) CKR(cudaStreamCreateWithFlags(&capStream, cudaStreamNonBlocking), 1);
        cudaError_t ce = cudaStreamBeginCapture(capStream, cudaStreamCaptureModeThreadLocal);
        if (ce == cudaSuccess) {
            enqueueStep<TRANSITION>(e, a, capStream);
            cudaGraph_t graph = nullptr;
            ce = cudaStreamEndCapture(capStream, &graph);
            if (ce == cudaSuccess && graph != nullptr) {
                ce = cudaGraphInstantiate(&g.exec, graph, nullptr, nullptr, 0);
                cudaGraphDestroy(graph);
                if (ce == cudaSuccess) g.args = a;
                else g.exec = nullptr;
            }
        }
        if (ownStream) cudaStreamDestroy(capStream);
    }
    if (g.exec) {
        CKR(cudaGraphLaunch(g.exec, s), 1);
        return 0;
    }
    // Fallback direct enqueue if capture was not permitted (e.g. caller is capturing an outer graph)
    enqueueStep<TRANSITION>(e, a, s);
    CKR(cudaGetLastError(), 1);
    return 0;
}

BSIM_API int bsim_step(void* env, const float* ctl, int32_t* goal, void* stream)
{
    Env* e = (Env*)env;
    StepArgs a;
    a.ctl = ctl; a.goal = goal;
    return launchStep<false>(e, e->stepGraph, a, (cudaStream_t)stream);
}

BSIM_API int bsim_transition(void* env, const float* ctl, int32_t* goal, uint8_t* done, float* finalOut, float* stateOut,
                             int maxTicks, int noTouchTicks, void* stream)
{
    Env* e = (Env*)env;
    StepArgs a;
    a.ctl = ctl; a.goal = goal; a.done = done; a.finalOut = finalOut; a.stateOut = stateOut;
    a.maxTicks = maxTicks; a.noTouchTicks = noTouchTicks;
    return launchStep<true>(e, e->transitionGraph, a, (cudaStream_t)stream);
}

BSIM_API int bsim_predict_ball(void* env, const float* stateIn, float* out, int nSteps, int tickSkip, void* stream)
{
    Env* e = (Env*)env;
    if (nSteps < 1 || tickSkip < 1) { g_err = "n_steps and tick_skip must be >= 1"; return 1; }
    const int bs = 64, nb = (e->nSims + bs - 1) / bs;
    kPredictBall<<<nb, bs, 0, (cudaStream_t)stream>>>(e->arena->dv, e->nSims, bsim_state_width(e->nCars), stateIn, out,
                                                      nSteps, tickSkip);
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
