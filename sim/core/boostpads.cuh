// Bathysphere sim – boost pads (original code, written by Claude). Reproduces: RocketSim v2.2.1 BoostPad/BoostPadGrid (MIT, (c) Zealan),
// constants from RLConst::BoostPads (locations per RocketSim, which took them from a "Rocket Science" video).
#pragma once
#include "car.cuh"

namespace bsim {

constexpr int N_PADS = 34;           // 6 big + 28 small (Soccar)
// State of all pads of one sim. RocketSim keeps isActive, curLockedCar, prevLockedCar per pad; equivalent here:
//  - isActive == (cooldown == 0): both are only ever set together (init 0/active, PreTick, PostTick 10 s / 4 s / inactive).
//  - prevLocked[c]: bit i if pad i was locked by car c in the previous tick (prevLockedCar == c; at most one car per pad).
//  - curLocked: only within one tick, as masks per car (PadTick, not persistent).
struct PadState {
    float cooldown[N_PADS];
    uint64_t prevLocked[6];
};
struct PadTick {
    uint64_t cur[6];   // bit i: car c collides with pad i in this tick (curLockedCar = highest such c)
};

// Locations (uu): 6 big (x, y, z = 73), 28 small (x, y, z = 70). Fixed table instead of a stack array per call
// (GPU: __constant__ memory; same literals, same values).
#define BSIM_PAD_TABLE {-3584.f, 0.f, 73.f}, {3584.f, 0.f, 73.f}, {-3072.f, 4096.f, 73.f}, {3072.f, 4096.f, 73.f}, \
    {-3072.f, -4096.f, 73.f}, {3072.f, -4096.f, 73.f}, \
    {0.f, -4240.f, 70.f}, {-1792.f, -4184.f, 70.f}, {1792.f, -4184.f, 70.f}, {-940.f, -3308.f, 70.f}, {940.f, -3308.f, 70.f}, \
    {0.f, -2816.f, 70.f}, {-3584.f, -2484.f, 70.f}, {3584.f, -2484.f, 70.f}, {-1788.f, -2302.f, 70.f}, {1788.f, -2302.f, 70.f}, \
    {-2048.f, -1036.f, 70.f}, {0.f, -1024.f, 70.f}, {2048.f, -1036.f, 70.f}, {-1024.f, 0.f, 70.f}, {1024.f, 0.f, 70.f}, \
    {-2048.f, 1036.f, 70.f}, {0.f, 1024.f, 70.f}, {2048.f, 1036.f, 70.f}, {-1788.f, 2302.f, 70.f}, {1788.f, 2302.f, 70.f}, \
    {-3584.f, 2484.f, 70.f}, {3584.f, 2484.f, 70.f}, {0.f, 2816.f, 70.f}, {-940.f, 3308.f, 70.f}, {940.f, 3308.f, 70.f}, \
    {-1792.f, 4184.f, 70.f}, {1792.f, 4184.f, 70.f}, {0.f, 4240.f, 70.f}
#ifdef __CUDACC__
__constant__ float c_padPos[34][3] = {BSIM_PAD_TABLE};
#endif
static const float h_padPos[34][3] = {BSIM_PAD_TABLE};

BSIM_HD V3 padPosUU(int i)
{
#ifdef __CUDA_ARCH__
    return v3(c_padPos[i][0], c_padPos[i][1], c_padPos[i][2]);
#else
    return v3(h_padPos[i][0], h_padPos[i][1], h_padPos[i][2]);
#endif
}

// BoostPadGrid cells of the pads: px = (int)(x / 1024 + 4), py = (int)(y / 1024 + 5) (exact, power-of-two division).
// Masks of all pads per column px (0..7) and row py (0..9), built at compile time from the same table.
struct PadCellMasks { uint64_t col[8], row[10]; };
constexpr PadCellMasks padCellMasks()
{
    constexpr float t[34][3] = {BSIM_PAD_TABLE};
    PadCellMasks m{};
    for (int i = 0; i < N_PADS; i++) {
        m.col[(int)(t[i][0] / 1024 + 4)] |= 1ull << i;
        m.row[(int)(t[i][1] / 1024 + 5)] |= 1ull << i;
    }
    return m;
}
#ifdef __CUDACC__
__constant__ PadCellMasks c_padCells = padCellMasks();
#endif
static constexpr PadCellMasks h_padCells = padCellMasks();
BSIM_HD const PadCellMasks& padCells()
{
#ifdef __CUDA_ARCH__
    return c_padCells;
#else
    return h_padCells;
#endif
}
BSIM_HD int lowBit(uint64_t m)
{
#ifdef __CUDA_ARCH__
    return __ffsll((long long)m) - 1;
#else
    int i = 0;
    while (!(m & 1ull)) { m >>= 1; i++; }
    return i;
#endif
}

BSIM_HD void padsInit(PadState& p)
{
    for (int i = 0; i < N_PADS; i++) p.cooldown[i] = 0.f;
    for (int c = 0; c < 6; c++) p.prevLocked[c] = 0;
}

// BoostPad::_PreTickUpdate (curLocked = none: PadTick is cleared)
BSIM_HD void padsPreTick(PadState& p, PadTick& t)
{
    for (int i = 0; i < N_PADS; i++)
        if (p.cooldown[i] > 0.f) p.cooldown[i] = fmaxf(p.cooldown[i] - TICK_DT, 0.f);
    for (int c = 0; c < 6; c++) t.cur[c] = 0;
}

// BoostPadGrid::CheckCollision + BoostPad::_CheckCollide for one car (after this car's _FinishPhysicsTick).
// Candidates = pads of cells ix-1..ix+1 / iy-1..iy+1 (clamped), ascending; per-pad test unchanged.
BSIM_HD void padsCheckCar(const PadState& p, PadTick& t, const CarState& c, int ci, const CarConst& K)
{
    if (c.isDemoed || c.boost >= 100.f) return;
    const V3 cp = c.pos * BT_TO_UU;
    if (cp.z > 95.f + 250.f) return;
    const int ix = (int)(cp.x / 1024 + 4), iy = (int)(cp.y / 1024 + 5);
    const PadCellMasks& M = padCells();
    const int x0 = ix - 1 > 0 ? ix - 1 : 0, x1 = ix + 1 < 7 ? ix + 1 : 7;
    const int y0 = iy - 1 > 0 ? iy - 1 : 0, y1 = iy + 1 < 9 ? iy + 1 : 9;
    uint64_t cx = 0, cy = 0;
    for (int x = x0; x <= x1; x++) cx |= M.col[x];
    for (int y = y0; y <= y1; y++) cy |= M.row[y];
    uint64_t cand = cx & cy;
    const uint64_t prev = p.prevLocked[ci];
    uint64_t hit = 0;
    while (cand) {
        const int i = lowBit(cand);
        cand &= cand - 1;
        const V3 pu = padPosUU(i);
        const bool big = i < 6;
        const V3 pb = pu * UU_TO_BT;
        bool col = false;
        if ((prev >> i) & 1ull) {
            const float br = (big ? 160.f : 120.f) * UU_TO_BT;
            const V3 bmin = pb - v3(br, br, 0.f), bmax = pb + v3(br, br, 64.f * UU_TO_BT);
            // btRigidBody::getAabb: compound shape at the current pose, without contact threshold
            const V3 mn0 = K.hitboxOfs - K.halfExt, mx0 = K.hitboxOfs + K.halfExt;
            const V3 he = (mx0 - mn0) * 0.5f, lc = (mx0 + mn0) * 0.5f;
            const M3& r = c.rot;
            const M3 aR = {v3(fabsf(r.r0.x), fabsf(r.r0.y), fabsf(r.r0.z)), v3(fabsf(r.r1.x), fabsf(r.r1.y), fabsf(r.r1.z)),
                           v3(fabsf(r.r2.x), fabsf(r.r2.y), fabsf(r.r2.z))};
            const V3 ctr = mul(r, lc) + c.pos, e = mul(aR, he);
            const V3 cmin = ctr - e, cmax = ctr + e;
            col = (bmax.x > cmin.x && bmax.y > cmin.y && bmax.z > cmin.z) && (bmin.x < cmax.x && bmin.y < cmax.y && bmin.z < cmax.z);
        } else {
            const float rad = (big ? 208.f : 144.f) * UU_TO_BT;
            const float dx = c.pos.x - pb.x, dy = c.pos.y - pb.y;
            if (dx * dx + dy * dy < rad * rad) col = fabsf(c.pos.z - pb.z) < 95.f * UU_TO_BT;
        }
        if (col) hit |= 1ull << i;
    }
    t.cur[ci] = hit;
}

// BoostPad::_PostTickUpdate (cooldowns 10 s / 4 s, boost 100 / 12). curLockedCar of a pad = highest car index
// with the bit set (cars are processed in ascending order, the last one overwrites). Pads in ascending order.
BSIM_HD void padsPostTick(PadState& p, const PadTick& t, CarState* cars, int nCars)
{
    uint64_t taken = 0;   // pads owned by a higher-indexed car
    for (int c = 5; c >= 0; c--) {
        const uint64_t own = c < nCars ? t.cur[c] & ~taken : 0ull;
        p.prevLocked[c] = own;
        taken |= own;
    }
    uint64_t m = taken;
    while (m) {
        const int i = lowBit(m);
        m &= m - 1;
        if (p.cooldown[i] == 0.f) {
            int owner = 0;
            for (int c = 0; c < 6; c++) if ((p.prevLocked[c] >> i) & 1ull) owner = c;
            CarState& c = cars[owner];
            c.boost = fminf(c.boost + (i < 6 ? 100.f : 12.f), 100.f);
            p.cooldown[i] = i < 6 ? 10.f : 4.f;
        }
    }
}

} // namespace bsim
