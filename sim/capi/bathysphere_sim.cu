// Bathysphere – C interface of the GPU simulator.
// Two kernel layouts, both bit-identical:
//   mono  : one thread per sim runs all tick_skip ticks (faster for many sims)
//   graph : per tick one thread per car (car pre-tick) + one thread per sim (rest), captured as a CUDA graph
//           (faster for few sims). Default: graph up to 3072 sims, mono above. Override: BSIM_KERNEL=mono|graph.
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
BSIM_API int bsim_version() { return 1; }

__constant__ CarConst cK;

// ---------------------------------------------------------------- state layout in VRAM
// Word w of sim i lives at g[w * nSims + i] (coalesced). Only occupied car slots are touched.
constexpr int SW = (int)(sizeof(SimState1) / 4);
static_assert(sizeof(SimState1) % 4 == 0, "SimState1 not word-sized");
constexpr int CAR_W0 = (int)(offsetof(SimState1, cars) / 4), CAR_WN = (int)(sizeof(CarState) / 4);
constexpr int PAD_W0 = (int)(offsetof(SimState1, pads) / 4);
constexpr int TICK_W = (int)(offsetof(SimState1, tick) / 4);
static_assert(PAD_W0 == CAR_W0 + MAX_CARS_SIM * CAR_WN, "layout: pads directly after cars");

__device__ __forceinline__ void ldState(SimState1& st, const uint32_t* g, int i, int n, int nCars)
{
    uint32_t* d = reinterpret_cast<uint32_t*>(&st);
    const int e = CAR_W0 + nCars * CAR_WN;
#pragma unroll 8
    for (int w = 0; w < e; w++) d[w] = g[(size_t)w * n + i];
#pragma unroll 8
    for (int w = PAD_W0; w < SW; w++) d[w] = g[(size_t)w * n + i];
}
__device__ __forceinline__ void stState(const SimState1& st, uint32_t* g, int i, int n, int nCars)
{
    const uint32_t* d = reinterpret_cast<const uint32_t*>(&st);
    const int e = CAR_W0 + nCars * CAR_WN;
#pragma unroll 8
    for (int w = 0; w < e; w++) g[(size_t)w * n + i] = d[w];
#pragma unroll 8
    for (int w = PAD_W0; w < SW; w++) g[(size_t)w * n + i] = d[w];
}
__device__ __forceinline__ void ldWords(void* dst, int w0, int nw, const uint32_t* g, int i, int n)
{
    uint32_t* d = reinterpret_cast<uint32_t*>(dst);
#pragma unroll 8
    for (int w = 0; w < nw; w++) d[w] = g[(size_t)(w0 + w) * n + i];
}
__device__ __forceinline__ void stWords(const void* src, int w0, int nw, uint32_t* g, int i, int n)
{
    const uint32_t* d = reinterpret_cast<const uint32_t*>(src);
#pragma unroll 8
    for (int w = 0; w < nw; w++) g[(size_t)(w0 + w) * n + i] = d[w];
}

// ---------------------------------------------------------------- kickoff
__device__ __forceinline__ unsigned hmix(unsigned a, unsigned b, unsigned c)
{
    unsigned h = a * 0x9E3779B1u ^ (b + 0x7F4A7C15u) * 0x85EBCA77u ^ (c + 0x165667B1u) * 0xC2B2AE3Du;
    h ^= h >> 15; h *= 0x2C1B3C6Du; h ^= h >> 12; h *= 0x297A2D39u; h ^= h >> 15;
    return h;
}

// Random kickoff (RocketSim Arena::ResetToRandomKickoff): shuffled kickoff spots, ball at rest in the centre.
__device__ void kickoff(SimState1& st, int nCars, unsigned key)
{
    CarInit1 ci[MAX_CARS_SIM];
    for (int c = 0; c < nCars; c++) {
        ci[c].team = c < nCars / 2 ? 0 : 1;
        ci[c].pos = zero3(); ci[c].vel = zero3(); ci[c].ang = zero3(); ci[c].rot = identity3();
        ci[c].boost = 100.f / 3.f; ci[c].onGround = 1;
    }
    simInit1(st, v3(0.f, 0.f, BALL_REST_Z * UU_TO_BT), zero3(), zero3(), ci, nCars);
    int order[5] = {0, 1, 2, 3, 4};
    for (int i = 4; i > 0; i--) {
        const int j = (int)(hmix(key, (unsigned)i, 3u) % (unsigned)(i + 1));
        const int t = order[i]; order[i] = order[j]; order[j] = t;
    }
    kickoffCars(st.cars, nCars, order);
    for (int c = 0; c < nCars; c++) st.cars[c].rngState = (int)hmix(key, (unsigned)c, 11u);
}

// A goal starts a new kickoff inside the step. Like a RocketSim arena that is reset (not recreated), the broadphase
// keeps its state and the tick counter keeps running (the first-tick solver time step of 1/60 applies only once).
__device__ __forceinline__ void kickoffKeepBroadphase(SimState1& st, unsigned key)
{
    const int n = st.nCars, tick = st.tick;
    BpSave bs;
    bpSave(bs, st.ball, st.cars, n);
    kickoff(st, n, key);
    bpRestore(bs, st.ball, st.cars, n);
    st.tick = tick;
}

__device__ __forceinline__ Controls loadCtl(const float* ctl, int i, int c, int nCars)
{
    const float* p = ctl + ((size_t)i * nCars + c) * BSIM_CTL_W;
    Controls k;
    k.throttle = fminf(fmaxf(p[0], -1.f), 1.f);
    k.steer = fminf(fmaxf(p[1], -1.f), 1.f);
    k.pitch = fminf(fmaxf(p[2], -1.f), 1.f);
    k.yaw = fminf(fmaxf(p[3], -1.f), 1.f);
    k.roll = fminf(fmaxf(p[4], -1.f), 1.f);
    k.jump = p[5] > 0.5f;
    k.boost = p[6] > 0.5f;
    k.handbrake = p[7] > 0.5f;
    return k;
}

// Per-sim bookkeeping next to the physics state: touch bits of this step, goal of this step.
struct Aux {
    int32_t* touched;   // [nSims] bit c = car c touched the ball during the current step
    unsigned* counter;  // [1] step counter (kickoff seeds)
    uint32_t seed;
};

__device__ __forceinline__ void noteTouches(const SimState1& st, int& bits)
{
    for (int c = 0; c < st.nCars; c++)
        if (st.cars[c].ballTouchTick == st.tick - 1) bits |= 1 << c;
}

// ---------------------------------------------------------------- kernels
__global__ void kReset(uint32_t* g, int nSims, int nCars, const uint8_t* mask, Aux aux, int fresh)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nSims) return;
    if (mask && !mask[i]) return;
    const unsigned key = hmix(aux.seed, (unsigned)i, 0xA5A5u + *aux.counter);
    SimState1 st;
    if (fresh) {
        kickoff(st, nCars, key);
        stState(st, g, i, nSims, MAX_CARS_SIM);   // whole state, free slots zeroed
    } else {
        ldState(st, g, i, nSims, nCars);
        kickoffKeepBroadphase(st, key);
        stState(st, g, i, nSims, nCars);
    }
    aux.touched[i] = 0;
}

__global__ void kStepMono(ArenaView A, uint32_t* g, int nSims, int nCars, int tickSkip, const float* ctlIn, int32_t* goal, Aux aux)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nSims) return;
    SimState1 st;
    ldState(st, g, i, nSims, nCars);
    Controls ctl[MAX_CARS_SIM];
    for (int c = 0; c < nCars; c++) ctl[c] = loadCtl(ctlIn, i, c, nCars);
    int bits = 0, gl = 0;
    for (int t = 0; t < tickSkip; t++) {
        simTick1K(A, st, ctl, cK);
        noteTouches(st, bits);
        if (ballScored(st.ball)) {
            if (!gl) gl = st.ball.pos.y > 0.f ? 1 : 2;   // ball in orange goal (+y) = blue scored
            kickoffKeepBroadphase(st, hmix(aux.seed, (unsigned)i, *aux.counter * 31u + t));
        }
    }
    stState(st, g, i, nSims, nCars);
    aux.touched[i] = bits;
    goal[i] = gl;
}

// graph layout
__global__ void kBegin(int32_t* goal, int nSims, Aux aux)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nSims) return;
    goal[i] = 0;
    aux.touched[i] = 0;
}

__global__ void kCarPre(ArenaView A, uint32_t* g, int nSims, int nCars, const float* ctlIn)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= nSims * nCars) return;
    const int c = t / nSims, i = t - c * nSims;
    CarState car;
    ldWords(&car, CAR_W0 + c * CAR_WN, CAR_WN, g, i, nSims);
    const int tick = (int)g[(size_t)TICK_W * nSims + i];
    carPreTick(A, car, loadCtl(ctlIn, i, c, nCars), cK, simErpDt(tick));
    stWords(&car, CAR_W0 + c * CAR_WN, CAR_WN, g, i, nSims);
}

__global__ void kSimRest(ArenaView A, uint32_t* g, int nSims, int nCars, const float* ctlIn, int32_t* goal, Aux aux, int t)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nSims) return;
    SimState1 st;
    ldState(st, g, i, nSims, nCars);
    Controls ctl[MAX_CARS_SIM];
    for (int c = 0; c < nCars; c++) ctl[c] = loadCtl(ctlIn, i, c, nCars);
    simTickRest(A, st, ctl, cK);
    int bits = aux.touched[i];
    noteTouches(st, bits);
    aux.touched[i] = bits;
    if (ballScored(st.ball)) {
        if (!goal[i]) goal[i] = st.ball.pos.y > 0.f ? 1 : 2;
        kickoffKeepBroadphase(st, hmix(aux.seed, (unsigned)i, *aux.counter * 31u + t));
    }
    stState(st, g, i, nSims, nCars);
}

__global__ void kCount(Aux aux) { (*aux.counter)++; }

__global__ void kExport(const uint32_t* g, int nSims, int nCars, const Aux aux, float* out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nSims) return;
    SimState1 st;
    ldState(st, g, i, nSims, nCars);
    const int W = BSIM_BALL_W + nCars * BSIM_CAR_W + BSIM_PADS_W;
    float* o = out + (size_t)i * W;
    auto put3 = [&](V3 v, float s) { o[0] = v.x * s; o[1] = v.y * s; o[2] = v.z * s; o += 3; };
    put3(st.ball.pos, BT_TO_UU); put3(st.ball.vel, BT_TO_UU); put3(st.ball.ang, 1.f);
    const int bits = aux.touched[i];
    for (int c = 0; c < nCars; c++) {
        const CarState& k = st.cars[c];
        put3(k.pos, BT_TO_UU); put3(k.vel, BT_TO_UU); put3(k.ang, 1.f);
        put3(col0(k.rot), 1.f); put3(col2(k.rot), 1.f);
        const bool hasFlip = k.onGround || (!k.hasFlipped && !k.hasDoubleJumped && k.airTimeSinceJump < DOUBLEJUMP_MAX_DELAY);
        o[0] = k.boost; o[1] = (float)(k.onGround != 0); o[2] = hasFlip ? 1.f : 0.f; o[3] = (float)(k.isDemoed != 0);
        o[4] = (float)k.team; o[5] = (bits >> c) & 1 ? 1.f : 0.f; o[6] = (float)(k.isSupersonic != 0);
        o += 7;
    }
    for (int p = 0; p < N_PADS; p++) o[p] = st.pads.cooldown[p] > 0.f ? 0.f : 1.f;
}

// ---------------------------------------------------------------- host side
struct Arena {
    ArenaView dv;
    std::vector<void*> allocs;
};

struct Env {
    Arena* arena;
    int nSims, nCars, tickSkip;
    bool mono;
    uint32_t* state = nullptr;
    Aux aux{};
    cudaGraphExec_t graph = nullptr;
    const float* gCtl = nullptr;
    int32_t* gGoal = nullptr;
};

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
    dv.carGrid.cellStart = dv.ballGrid.cellStart;   // car grid == ball grid (same cell size and radius)
    dv.carGrid.cellTris = dv.ballGrid.cellTris;
    dv.wheelGrid.cellStart = upload(ah.wheelGrid.cellStart, al);
    dv.wheelGrid.cellTris = upload(ah.wheelGrid.cellTris, al);
    dv.bpCellStart = upload(ah.bpCellStart, al);
    dv.bpCellStatics = upload(ah.bpCellStatics, al);
    dv.staticAabb = upload(ah.staticAabb, al);
    for (void* p : al) if (!p) { g_err = "cudaMalloc/cudaMemcpy failed while uploading the arena"; return nullptr; }
    a->dv = dv;
    CarConst K;
    carConstInit(K);
    CKR(cudaMemcpyToSymbol(cK, &K, sizeof(K)), nullptr);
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
    const char* k = std::getenv("BSIM_KERNEL");
    e->mono = k ? std::string(k) == "mono" : nSims > 3072;
    CKR(cudaMalloc(&e->state, (size_t)SW * 4 * nSims), nullptr);
    CKR(cudaMalloc(&e->aux.touched, sizeof(int32_t) * nSims), nullptr);
    CKR(cudaMalloc(&e->aux.counter, sizeof(unsigned)), nullptr);
    CKR(cudaMemset(e->aux.counter, 0, sizeof(unsigned)), nullptr);
    e->aux.seed = seed;
    const int bs = 64, nb = (nSims + bs - 1) / bs;
    kReset<<<nb, bs>>>(e->state, nSims, nCars, nullptr, e->aux, 1);
    CKR(cudaDeviceSynchronize(), nullptr);
    return e;
}

BSIM_API void bsim_free(void* env)
{
    Env* e = (Env*)env;
    if (!e) return;
    if (e->graph) cudaGraphExecDestroy(e->graph);
    cudaFree(e->state); cudaFree(e->aux.touched); cudaFree(e->aux.counter);
    delete e;
}

BSIM_API int bsim_reset(void* env, const uint8_t* mask, void* stream)
{
    Env* e = (Env*)env;
    cudaStream_t s = (cudaStream_t)stream;
    const int bs = 64, nb = (e->nSims + bs - 1) / bs;
    kReset<<<nb, bs, 0, s>>>(e->state, e->nSims, e->nCars, mask, e->aux, 0);
    kCount<<<1, 1, 0, s>>>(e->aux);
    CKR(cudaGetLastError(), 1);
    return 0;
}

static int buildGraph(Env* e, const float* ctl, int32_t* goal)
{
    if (e->graph) { cudaGraphExecDestroy(e->graph); e->graph = nullptr; }
    cudaStream_t cs;
    CKR(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking), 1);
    const ArenaView& A = e->arena->dv;
    const int n = e->nSims, bs = 64, nb = (n + bs - 1) / bs, nbc = (n * e->nCars + bs - 1) / bs;
    cudaGraph_t gr;
    CKR(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal), 1);
    kBegin<<<nb, bs, 0, cs>>>(goal, n, e->aux);
    for (int t = 0; t < e->tickSkip; t++) {
        kCarPre<<<nbc, bs, 0, cs>>>(A, e->state, n, e->nCars, ctl);
        kSimRest<<<nb, bs, 0, cs>>>(A, e->state, n, e->nCars, ctl, goal, e->aux, t);
    }
    kCount<<<1, 1, 0, cs>>>(e->aux);
    CKR(cudaStreamEndCapture(cs, &gr), 1);
    CKR(cudaGraphInstantiate(&e->graph, gr, 0), 1);
    cudaGraphDestroy(gr);
    cudaStreamDestroy(cs);
    e->gCtl = ctl; e->gGoal = goal;
    return 0;
}

BSIM_API int bsim_step(void* env, const float* ctl, int32_t* goal, void* stream)
{
    Env* e = (Env*)env;
    cudaStream_t s = (cudaStream_t)stream;
    if (e->mono) {
        const int bs = 64, nb = (e->nSims + bs - 1) / bs;
        kStepMono<<<nb, bs, 0, s>>>(e->arena->dv, e->state, e->nSims, e->nCars, e->tickSkip, ctl, goal, e->aux);
        kCount<<<1, 1, 0, s>>>(e->aux);
    } else {
        // the graph bakes in the buffer addresses; it is rebuilt when the caller passes different buffers
        if (!e->graph || e->gCtl != ctl || e->gGoal != goal)
            if (buildGraph(e, ctl, goal)) return 1;
        CKR(cudaGraphLaunch(e->graph, s), 1);
    }
    CKR(cudaGetLastError(), 1);
    return 0;
}

BSIM_API int bsim_export(void* env, float* out, void* stream)
{
    Env* e = (Env*)env;
    const int bs = 64, nb = (e->nSims + bs - 1) / bs;
    kExport<<<nb, bs, 0, (cudaStream_t)stream>>>(e->state, e->nSims, e->nCars, e->aux, out);
    CKR(cudaGetLastError(), 1);
    return 0;
}
