// Bathysphere side of the parity harness: the CPU path of the physics core (the same code as in the GPU kernel).
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "parity_types.h"
#include "host/arena_host.h"
#define BSIM_PARITY_DBG 1
#include "core/sim.cuh"

using namespace parity;

namespace {
bsim::ArenaHost g_arena;
bsim::ArenaView g_view;
bsim::SimState1 g_sim;   // one sim, host
int g_nCars = 0;

bsim::V3 toBT(const V3& v) { return {v.x * bsim::UU_TO_BT, v.y * bsim::UU_TO_BT, v.z * bsim::UU_TO_BT}; }
bsim::V3 raw(const V3& v) { return {v.x, v.y, v.z}; }
V3 toUU(const bsim::V3& v) { return {v.x * bsim::BT_TO_UU, v.y * bsim::BT_TO_UU, v.z * bsim::BT_TO_UU}; }
V3 P(const bsim::V3& v) { return {v.x, v.y, v.z}; }
} // namespace

namespace parity {

const std::vector<int>* bsimBvhOrder(int mesh)
{
    return mesh >= 0 && mesh < (int)g_arena.bvhOrderOf.size() ? &g_arena.bvhOrderOf[mesh] : nullptr;
}

void bsimDumpBroadphase(FILE* f)
{
    for (int s = 0; s < bsim::N_STATICS; s++) {
        const bsim::V3 a = g_arena.staticAabb[2 * s], b = g_arena.staticAabb[2 * s + 1];
        std::fprintf(f, "aabb %d %.9g %.9g %.9g %.9g %.9g %.9g\n", s, a.x, a.y, a.z, b.x, b.y, b.z);
    }
    for (int c = 0; c < bsim::BP_CELLS; c++) {
        std::fprintf(f, "cell %d", c);
        for (uint32_t i = g_arena.bpCellStart[c]; i < g_arena.bpCellStart[c + 1]; i++) std::fprintf(f, " %d", (int)g_arena.bpCellStatics[i]);
        std::fprintf(f, "\n");
    }
}

void bsimDumpBallContacts()
{
    bsim::Manifold man[bsim::BALL_MANIFOLDS];
    bsim::ballArenaContacts(g_view, man, g_sim.ball.pos, bsim::identity3(), bsim::BALL_R_BT, bsim::BALL_CONTACT_THR);
    for (int m = 0; m < bsim::BALL_MANIFOLDS; m++) {
        if (man[m].obj < 0) continue;
        std::printf("[eigen-man %d] obj=%d n=%d\n", m, man[m].obj, man[m].n);
        for (int i = 0; i < man[m].n; i++) {
            const bsim::MPoint& q = man[m].p[i];
            const bsim::V3 pA = g_sim.ball.pos + q.locA;
            std::printf("   n=(%.6f,%.6f,%.6f) d=%.6f pA=(%.5f,%.5f,%.5f) pB=(%.5f,%.5f,%.5f)\n", q.n.x, q.n.y, q.n.z, q.dist,
                        pA.x, pA.y, pA.z, q.pB.x, q.pB.y, q.pB.z);
        }
    }
}

void bsimInit(const char* meshDir)
{
    if (!g_arena.load(meshDir)) { std::fprintf(stderr, "arena loading failed\n"); std::exit(1); }
    g_arena.printStats();
    g_view = g_arena.view();
}

void bsimSetup(const BallInit& ball, const CarInit* cars, int nCars)
{
    g_nCars = nCars;
    bsim::CarInit1 ci[MAX_CARS];
    for (int c = 0; c < nCars; c++) {
        ci[c].team = cars[c].team;
        ci[c].pos = toBT(cars[c].pos);
        ci[c].vel = toBT(cars[c].vel);
        ci[c].ang = raw(cars[c].ang);
        ci[c].rot = bsim::fromCols(raw(cars[c].fwd), raw(cars[c].right), raw(cars[c].up));
        ci[c].boost = cars[c].boost;
        ci[c].onGround = cars[c].onGround;
    }
    bsim::simInit1(g_sim, toBT(ball.pos), toBT(ball.vel), raw(ball.ang), ci, nCars);
}

void bsimStep(const Ctl* ctl, int nCars)
{
    static const int dbgOn = std::getenv("PARITY_DEBUG") != nullptr; ::g_bsimDbg = dbgOn;
    bsim::Controls k[MAX_CARS];
    for (int c = 0; c < nCars; c++) {
        k[c].throttle = ctl[c].throttle; k[c].steer = ctl[c].steer; k[c].yaw = ctl[c].steer;
        k[c].pitch = ctl[c].pitch; k[c].roll = ctl[c].roll;
        k[c].jump = ctl[c].jump; k[c].boost = ctl[c].boost; k[c].handbrake = ctl[c].handbrake;
    }
    bsim::simTick1(g_view, g_sim, k);
}

void bsimCapture(ObjState* ballOut, ObjState* carsOut, int nCars)
{
    *ballOut = {};
    ballOut->pos = toUU(g_sim.ball.pos);
    ballOut->vel = toUU(g_sim.ball.vel);
    ballOut->ang = P(g_sim.ball.ang);
    ballOut->ballTouchTick = -1;
    ballOut->scored = bsim::ballScored(g_sim.ball);
    for (int c = 0; c < nCars; c++) {
        const bsim::CarState& s = g_sim.cars[c];
        ObjState& o = carsOut[c];
        o = {};
        o.pos = toUU(s.pos); o.vel = toUU(s.vel); o.ang = P(s.ang);
        o.fwd = P(bsim::col0(s.rot)); o.right = P(bsim::col1(s.rot)); o.up = P(bsim::col2(s.rot));
        o.onGround = s.onGround; o.hasJumped = s.hasJumped; o.hasDoubleJumped = s.hasDoubleJumped;
        o.hasFlipped = s.hasFlipped; o.isFlipping = s.isFlipping; o.isJumping = s.isJumping; o.demoed = s.isDemoed;
        o.boost = s.boost; o.jumpTime = s.jumpTime; o.flipTime = s.flipTime; o.handbrakeVal = s.handbrakeVal;
        o.ballTouchTick = s.ballTouchTick;
    }
}

} // namespace parity
