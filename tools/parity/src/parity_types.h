// Shared, simulator-neutral state and action contract for the parity harness.
// Units: Rocket League units (uu), uu/s, rad/s; axes as in RocketSim (X forward at yaw 0,
// Y right, Z up); rotation as a matrix with columns forward/right/up (world coordinates).
// Physics timestep 1/120 s; controls apply to exactly the next tick.
#pragma once
#include <cstdio>
#include <vector>
#include <cstdint>

namespace parity {

struct V3 { float x, y, z; };

struct Ctl {             // inputs of one car for one tick
    float throttle, steer; // CARL couples yaw == steer (one "horizontal" axis)
    float pitch, roll;
    int jump, boost, handbrake;
};

struct CarInit {
    int team;            // 0 blue, 1 orange
    V3 pos, vel, ang;
    V3 fwd, right, up;   // orthonormal
    float boost;         // 0..100
    int onGround;
};

struct BallInit { V3 pos, vel, ang; };

struct ObjState {        // one object after one tick
    V3 pos, vel, ang;
    V3 fwd, right, up;   // Ball: 0
    int onGround, hasJumped, hasDoubleJumped, hasFlipped, isFlipping, isJumping, demoed;
    float boost, jumpTime, flipTime, handbrakeVal;
    int ballTouchTick;   // last tick with car-ball contact (relative to scenario start), -1 = never
    int scored;          // ball only: goal detected (CARL goals.lastScorer != 0, RocketSim IsBallScored)
};

constexpr int MAX_CARS = 4;

// --- Bathysphere side (bsim_side.cpp) ---
void bsimInit(const char* meshDir);
const std::vector<int>* bsimBvhOrder(int mesh);
void bsimDumpBallContacts();
void bsimDumpBroadphase(FILE* f);
void bsimSetup(const BallInit& ball, const CarInit* cars, int nCars);
void bsimStep(const Ctl* ctl, int nCars);
void bsimCapture(ObjState* ballOut, ObjState* carsOut, int nCars);

// --- CARL side (parity_carl/carl_side.cu, copy from parity/src with yaw fix) ---
void carlInit(int nBlue, int nOrange);
void carlSetup(const BallInit& ball, const CarInit* cars, int nCars);
void carlStep(const Ctl* ctl, int nCars);
void carlCapture(ObjState* ballOut, ObjState* carsOut, int nCars);
void carlShutdown();

} // namespace parity
