// Bathysphere sim – kickoff setup and respawn (original code, written by Claude). Modelled on: RocketSim v2.2.1
// Arena::ResetToRandomKickoff and Car::Respawn (MIT, (c) Zealan); locations from RLConst (taken there from the RLBot wiki).
// Deviation [decision: Claude]: RocketSim shuffles the kickoff locations and picks respawn locations with std::default_random_engine;
// here the caller specifies the order, and a deterministic per-car counter picks the respawn location.
#pragma once
#include "car_state.cuh"
#include "vmath.cuh"

namespace bsim {

// btMatrix3x3::setEulerYPR(yaw, -0, -0) as in Angle(yaw, 0, 0).ToRotMat()
BSIM_HD M3 spawnRot(float yaw)
{
    const float X = -0.f, Y = -0.f, Z = yaw;
    const float ci = cosf(X), cj = cosf(Y), ch = cosf(Z), si = sinf(X), sj = sinf(Y), sh = sinf(Z);
    const float cc = ci * ch, cs = ci * sh, sc = si * ch, ss = si * sh;
    return {v3(cj * ch, sj * sc - cs, sj * cc + ss), v3(cj * sh, sj * ss + cc, sj * cs - sc), v3(-sj, cj * si, cj * ci)};
}

BSIM_HD void carResetState(CarState& c, V3 posUU, float yaw, float boost)
{
    // CarState() without the btVehicleRL wheel states (RocketSim keeps those)
    const int team = c.team;
    float lat[4], lon[4], ep[4];
    for (int i = 0; i < 4; i++) { lat[i] = c.latFriction[i]; lon[i] = c.longFriction[i]; ep[i] = c.extraPushback[i]; }
    const float steer = c.steerAngle, eng = c.engineForce, brk = c.brake;
    const int rng = c.rngState, bpc = c.bpCell, bpk = c.bpKey;
    c = CarState{};
    c.team = team;
    for (int i = 0; i < 4; i++) { c.latFriction[i] = lat[i]; c.longFriction[i] = lon[i]; c.extraPushback[i] = ep[i]; }
    c.steerAngle = steer; c.engineForce = eng; c.brake = brk; c.rngState = rng; c.bpCell = bpc; c.bpKey = bpk;
    c.pos = posUU * UU_TO_BT;
    c.rot = spawnRot(yaw);
    c.boost = boost;
    c.onGround = 1; c.wheelContacts = 15; c.wheelNormal = v3(0.f, 0.f, 1.f);
    c.bumpOther = -1; c.ballTouchTick = -1; c.extraImpulseTick = -1000000;
}

// Arena::ResetToRandomKickoff (Soccar). order[5] = permutation of the 5 kickoff locations (RocketSim: std::shuffle).
BSIM_HD void kickoffCars(CarState* cars, int nCars, const int* order)
{
    const float L[5][3] = {{-2048.f, -2560.f, (float)(0.78539816339744830962 * 1)}, {2048.f, -2560.f, (float)(0.78539816339744830962 * 3)},
                           {-256.f, -3840.f, (float)(0.78539816339744830962 * 2)}, {256.f, -3840.f, (float)(0.78539816339744830962 * 2)},
                           {0.f, -4608.f, (float)(0.78539816339744830962 * 2)}};
    for (int team = 0; team < 2; team++) {
        int i = 0;
        for (int c = 0; c < nCars; c++) {
            if (cars[c].team != team) continue;
            const float* p = L[order[i] < 4 ? order[i] : 4];
            V3 pos = v3(p[0], p[1], 17.f);   // CAR_SPAWN_REST_Z
            float yaw = p[2];
            if (team == 1) { pos = v3(pos.x * -1.f, pos.y * -1.f, pos.z * 1.f); yaw = (float)((double)yaw + 3.14159265358979323846); }
            carResetState(cars[c], pos, yaw, 33.3f);
            i++;
        }
    }
}

// Car::Respawn (Soccar respawn locations, real RL Octane spawn_z = 36.02, boost = 33.3)
BSIM_HD void carRespawn(CarState& c, float spawnZ = 36.02f)
{
    const float L[4][2] = {{-2304.f, -4608.f}, {-2688.f, -4608.f}, {2304.f, -4608.f}, {2688.f, -4608.f}};
    unsigned s = (unsigned)c.rngState * 1664525u + 1013904223u;
    c.rngState = (int)s;
    const int idx = (int)((s >> 16) % 4u);
    const bool blue = c.team == 0;
    const V3 pos = v3(L[idx][0], L[idx][1] * (blue ? 1.f : -1.f), spawnZ);
    const float yaw = (float)(1.57079632679489661923 + (blue ? 0.0 : 3.14159265358979323846));
    carResetState(c, pos, yaw, 33.3f);
    c.justRespawned = 1;
}

} // namespace bsim
