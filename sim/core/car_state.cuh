// Bathysphere sim – state of one car (original code, written by Claude). Fields match the game logic of RocketSim CarState
// plus the part of Bullet/btVehicleRL that persists from tick to tick (wheel friction values, steering angle, ...).
#pragma once
#include "vmath.cuh"

namespace bsim {

struct Controls {
    float throttle, steer, pitch, yaw, roll;
    int jump, boost, handbrake;
};

// Contact points between a car and the arena that the game keeps for the next tick
struct KeptPoint { V3 locA, locB, n; int obj; };
constexpr int KEPT_POINTS = 12;
struct KeptSet { int n; KeptPoint p[KEPT_POINTS]; };

struct CarState {
    V3 vel0, ang0;             // velocities at the start of the tick
    V3 pos, vel, ang;          // BT, BT/s, rad/s (pos = rigid-body origin as in RocketSim)
    M3 rot;                    // Bullet basis (rows); columns forward/right/up
    V3 velCache;               // bump impulses, added at the end of the tick
    V3 flipRelTorque;
    V3 worldContactNormal;
    V3 wheelNormal;            // sum of the arena normals under the wheels, 0 = no wheel on the arena
    float boost;               // 0..100
    float jumpTime, flipTime, airTimeSinceJump;
    float handbrakeVal;
    float boostingTime;
    float supersonicTime;
    float autoFlipTimer, autoFlipTorqueScale;
    float bumpCooldown;
    float demoRespawnTimer;
    int team;
    int onGround, hasJumped, hasDoubleJumped, hasFlipped, isFlipping, isJumping;
    int isBoosting, isSupersonic, isAutoFlipping, isDemoed;
    int worldContact;
    int lastJump;
    int bumpOther;             // index of the most recently bumped car, -1
    int ballTouchTick;         // last tick with ball contact, -1
    int extraImpulseTick;      // tick of the last Psyonix extra impulse (RocketSim tickCountWhenExtraImpulseApplied)
    int justRespawned;         // RocketSim: DISABLE_SIMULATION in the respawn tick, PreTick runs anyway
    int rngState;              // own counter for the respawn location
    int bpCell, bpKey;         // btRSBroadphase: cell of the AABB corner, insertion time into the cell lists
    int wheelContacts;         // bitmask of the wheels in contact
    // --- btVehicleRL wheel state that persists beyond the tick (RocketSim btWheelInfoRL, initial values 0) ---
    float latFriction[4], longFriction[4];  // set in _UpdateWheels, used in calcFrictionImpulses in the next tick
    float extraPushback[4];                 // only re-set on a hit below the threshold (otherwise the old value)
    float steerAngle;                       // front wheels; the wheel basis uses the previous tick's value
    float engineForce, brake;               // same for all wheels
    // --- Bullet accumulators within a tick ---
    V3 totalForce, totalTorque;
};

struct CarInit1 {
    int team;
    V3 pos, vel, ang;   // BT
    M3 rot;
    float boost;
    int onGround;
};

} // namespace bsim
