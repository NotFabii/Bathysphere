// Bathysphere sim – one sim (host reference path). The GPU kernel calls the same object functions per lane.
#pragma once
#include "ball.cuh"
#include "physics.cuh"
#include "boostpads.cuh"

namespace bsim {

constexpr int MAX_CARS_SIM = 6;

struct SimState1 {
    BallState ball;
    CarState cars[MAX_CARS_SIM];
    PadState pads;
    int nCars;
    int tick;
};

BSIM_HD void simInit1(SimState1& s, V3 ballPos, V3 ballVel, V3 ballAng, const CarInit1* cars, int nCars)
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

// btContactSolverInfo::m_timeStep is 1/60 before the first step of a RocketSim arena
BSIM_HD float simErpDt(int tick) { return tick == 0 ? 1.f / 60.f : TICK_DT; }

// Rest of a tick after carPreTick of all cars: pads, physics (serial, in Bullet's order), PostTick per car,
// pad pickup, ball finish. Kept separate so the GPU can compute carPreTick with one thread per car.
BSIM_HD void simTickRest(const ArenaView& A, SimState1& s, const Controls* ctl, const CarConst& K)
{
    PadTick pt;
    if (s.nCars > 0) padsPreTick(s.pads, pt);
    BSIM_PMARK(2);   // padsPreTick
    physicsStep(A, s.ball, s.cars, s.nCars, K, s.tick);
    BSIM_PMARK(-1);
    for (int c = 0; c < s.nCars; c++) { carPostTick(s.cars[c], ctl[c]); carFinish(s.cars[c]); padsCheckCar(s.pads, pt, s.cars[c], c, K); }
    BSIM_PMARK(11);   // PostTick, Finish, pad check
    if (s.nCars > 0) padsPostTick(s.pads, pt, s.cars, s.nCars);
    ballFinish(s.ball);
    BSIM_PMARK(12);   // padsPostTick, ballFinish
    s.tick++;
}

// One tick as in RocketSim Arena::Step: carPreTick per car (depends only on that car), then the rest.
BSIM_HD void simTick1K(const ArenaView& A, SimState1& s, const Controls* ctl, const CarConst& K)
{
    const float erpDt = simErpDt(s.tick);
    BSIM_PMARK(-1);
    for (int c = 0; c < s.nCars; c++) carPreTick(A, s.cars[c], ctl[c], K, erpDt);
    BSIM_PMARK(1);   // carPreTick: remainder (boost, free integration, etc.)
    simTickRest(A, s, ctl, K);
}

BSIM_HD void simTick1(const ArenaView& A, SimState1& s, const Controls* ctl)
{
    CarConst K;
    carConstInit(K);
    simTick1K(A, s, ctl, K);
}

} // namespace bsim
