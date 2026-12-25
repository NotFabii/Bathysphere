// EclipseRL sim – one sim (host reference path). The GPU kernel calls the same object functions per lane.
#pragma once
#include "ball.cuh"
#include "physics.cuh"
#include "boostpads.cuh"

namespace esim {

constexpr int MAX_CARS_SIM = 6;

struct SimState1 {
    BallState ball;
    CarState cars[MAX_CARS_SIM];
    PadState pads;
    int nCars;
    int tick;
    ContactMemory mem;
};

ESIM_HD void simInit1(SimState1& s, V3 ballPos, V3 ballVel, V3 ballAng, const CarInit1* cars, int nCars)
{
    s = {};
    s.ball.pos = ballPos; s.ball.vel = ballVel; s.ball.ang = ballAng;
    s.nCars = nCars;
    padsInit(s.pads);
    for (int c = 0; c < nCars; c++) {
        CarState& k = s.cars[c];
        k = {};
        k.team = cars[c].team;
        k.pos = cars[c].pos; k.vel = cars[c].vel; k.ang = cars[c].ang; k.rot = cars[c].rot;
        k.boost = cars[c].boost;
        k.onGround = cars[c].onGround;
        k.bumpOther = -1; k.ballTouchTick = -1; k.extraImpulseTick = -1000000;
    }
    bpInitProxies(s.ball, s.cars, nCars);
}

// Real Rocket League: solver_dt is always 1/120 for the step (extraPushback uses 1/60 internally in car.cuh)
ESIM_HD float simErpDt(int /*tick*/) { return TICK_DT; }

// Rest of a tick after carPreTick of all cars: pads, physics, PostTick per car, pad pickup, ball finish.
template <int NC>
ESIM_HD void simTickRestT(const ArenaView& A, BallState& ball, CarState* cars, PadState& pads, int& tick, int nCars, const Controls* ctl, const CarConst& K, ContactMemory& mem)
{
    PadTick pt;
    if (nCars > 0) padsPreTick(pads, pt);
    ESIM_PMARK(2);   // padsPreTick
    physicsStepT<NC>(A, ball, cars, nCars, K, tick, mem);
    ESIM_PMARK(-1);
    for (int c = 0; c < nCars; c++) { carPostTick(cars[c], ctl[c]); carFinish(cars[c]); padsCheckCar(pads, pt, cars[c], c, K); }
    ESIM_PMARK(11);   // PostTick, Finish, pad check
    if (nCars > 0) padsPostTick(pads, pt, cars, nCars);
    ballFinish(ball);
    ESIM_PMARK(12);   // padsPostTick, ballFinish
    tick++;
}

ESIM_HD void simTickRest(const ArenaView& A, SimState1& s, const Controls* ctl, const CarConst& K)
{
    if (s.nCars <= 2) simTickRestT<2>(A, s.ball, s.cars, s.pads, s.tick, s.nCars, ctl, K, s.mem);
    else if (s.nCars <= 4) simTickRestT<4>(A, s.ball, s.cars, s.pads, s.tick, s.nCars, ctl, K, s.mem);
    else simTickRestT<6>(A, s.ball, s.cars, s.pads, s.tick, s.nCars, ctl, K, s.mem);
}

// One tick: carPreTick per car (with dynamic wheel raycasts against ball & other cars), then physics + post-tick.
ESIM_HD void simTick1K(const ArenaView& A, SimState1& s, const Controls* ctl, const CarConst& K)
{
    const float erpDt = simErpDt(s.tick);
    ESIM_PMARK(-1);
    for (int c = 0; c < s.nCars; c++) carPreTick(A, s.cars[c], ctl[c], K, erpDt, &s.ball, s.cars, s.nCars, c);
    ESIM_PMARK(1);   // carPreTick: remainder (boost, free integration, etc.)
    simTickRest(A, s, ctl, K);
}

ESIM_HD void simTick1(const ArenaView& A, SimState1& s, const Controls* ctl)
{
    CarConst K;
    carConstInit(K);
    simTick1K(A, s, ctl, K);
}

} // namespace esim
