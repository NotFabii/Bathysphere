// EclipseRL side of the parity harness: the CPU path of the physics core (the same code as in the GPU kernel).
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "parity_types.h"
#include "host/arena_host.h"
#define ESIM_PARITY_DBG 1
#include "core/sim.cuh"

using namespace parity;

namespace {
esim::ArenaHost g_arena;
esim::ArenaView g_view;
esim::SimState1 g_sim;   // one sim, host
int g_nCars = 0;

esim::V3 toBT(const V3& v) { return {v.x * esim::UU_TO_BT, v.y * esim::UU_TO_BT, v.z * esim::UU_TO_BT}; }
esim::V3 raw(const V3& v) { return {v.x, v.y, v.z}; }
V3 toUU(const esim::V3& v) { return {v.x * esim::BT_TO_UU, v.y * esim::BT_TO_UU, v.z * esim::BT_TO_UU}; }
V3 P(const esim::V3& v) { return {v.x, v.y, v.z}; }
} // namespace

namespace parity {

const std::vector<int>* esimBvhOrder(int mesh)
{
    return mesh >= 0 && mesh < (int)g_arena.bvhOrderOf.size() ? &g_arena.bvhOrderOf[mesh] : nullptr;
}

void esimDumpBroadphase(FILE* f)
{
    for (int s = 0; s < esim::N_STATICS; s++) {
        const esim::V3 a = g_arena.staticAabb[2 * s], b = g_arena.staticAabb[2 * s + 1];
        std::fprintf(f, "aabb %d %.9g %.9g %.9g %.9g %.9g %.9g\n", s, a.x, a.y, a.z, b.x, b.y, b.z);
    }
    for (int c = 0; c < esim::BP_CELLS; c++) {
        std::fprintf(f, "cell %d", c);
        for (uint32_t i = g_arena.bpCellStart[c]; i < g_arena.bpCellStart[c + 1]; i++) std::fprintf(f, " %d", (int)g_arena.bpCellStatics[i]);
        std::fprintf(f, "\n");
    }
}

void esimDumpBallContacts()
{
    esim::Manifold man[esim::BALL_MANIFOLDS];
    esim::ballArenaContacts(g_view, man, g_sim.ball.pos, esim::identity3(), esim::BALL_R_BT, esim::BALL_CONTACT_THR);
    for (int m = 0; m < esim::BALL_MANIFOLDS; m++) {
        if (man[m].obj < 0) continue;
        std::printf("[eigen-man %d] obj=%d n=%d\n", m, man[m].obj, man[m].n);
        for (int i = 0; i < man[m].n; i++) {
            const esim::MPoint& q = man[m].p[i];
            const esim::V3 pA = g_sim.ball.pos + q.locA;
            std::printf("   n=(%.6f,%.6f,%.6f) d=%.6f pA=(%.5f,%.5f,%.5f) pB=(%.5f,%.5f,%.5f)\n", q.n.x, q.n.y, q.n.z, q.dist,
                        pA.x, pA.y, pA.z, q.pB.x, q.pB.y, q.pB.z);
        }
    }
}

void esimInit(const char* meshDir)
{
    if (!g_arena.load(meshDir)) { std::fprintf(stderr, "arena loading failed\n"); std::exit(1); }
    g_arena.printStats();
    g_view = g_arena.view();
}

void esimSetup(const BallInit& ball, const CarInit* cars, int nCars)
{
    g_nCars = nCars;
    esim::CarInit1 ci[MAX_CARS];
    for (int c = 0; c < nCars; c++) {
        ci[c].team = cars[c].team;
        ci[c].pos = toBT(cars[c].pos);
        ci[c].vel = toBT(cars[c].vel);
        ci[c].ang = raw(cars[c].ang);
        ci[c].rot = esim::fromCols(raw(cars[c].fwd), raw(cars[c].right), raw(cars[c].up));
        ci[c].boost = cars[c].boost;
        ci[c].onGround = cars[c].onGround;
    }
    esim::simInit1(g_sim, toBT(ball.pos), toBT(ball.vel), raw(ball.ang), ci, nCars);
}

void esimStep(const Ctl* ctl, int nCars)
{
    static const int dbgOn = std::getenv("PARITY_DEBUG") != nullptr; ::g_esimDbg = dbgOn;
    esim::Controls k[MAX_CARS];
    for (int c = 0; c < nCars; c++) {
        k[c].throttle = ctl[c].throttle; k[c].steer = ctl[c].steer; k[c].yaw = ctl[c].steer;
        k[c].pitch = ctl[c].pitch; k[c].roll = ctl[c].roll;
        k[c].jump = ctl[c].jump; k[c].boost = ctl[c].boost; k[c].handbrake = ctl[c].handbrake;
    }
    esim::simTick1(g_view, g_sim, k);
}

void esimCapture(ObjState* ballOut, ObjState* carsOut, int nCars)
{
    *ballOut = {};
    ballOut->pos = toUU(g_sim.ball.pos);
    ballOut->vel = toUU(g_sim.ball.vel);
    ballOut->ang = P(g_sim.ball.ang);
    ballOut->ballTouchTick = -1;
    ballOut->scored = esim::ballScored(g_sim.ball);
    for (int c = 0; c < nCars; c++) {
        const esim::CarState& s = g_sim.cars[c];
        ObjState& o = carsOut[c];
        o = {};
        o.pos = toUU(s.pos); o.vel = toUU(s.vel); o.ang = P(s.ang);
        o.fwd = P(esim::col0(s.rot)); o.right = P(esim::col1(s.rot)); o.up = P(esim::col2(s.rot));
        o.onGround = s.onGround; o.hasJumped = s.hasJumped; o.hasDoubleJumped = s.hasDoubleJumped;
        o.hasFlipped = s.hasFlipped; o.isFlipping = s.isFlipping; o.isJumping = s.isJumping; o.demoed = s.isDemoed;
        o.boost = s.boost; o.jumpTime = s.jumpTime; o.flipTime = s.flipTime; o.handbrakeVal = s.handbrakeVal;
        o.ballTouchTick = s.ballTouchTick;
    }
}

} // namespace parity
