// Bathysphere sim – game constants.
// Origin: unless noted otherwise RocketSim v2.2.1 (MIT, Zealan) `src/RLConst.h` or
// `src/Sim/Car/CarConfig/CarConfig.cpp` (Octane). These values are treated as facts about Rocket League.
// Internal computation in Bullet units (1 BT = 50 uu) like RocketSim, so rounding stays close (decision: Claude).
#pragma once
#include "vmath.cuh"

namespace bsim {

constexpr float UU_TO_BT = 1.f / 50.f;   // RocketSim BaseInc.h
constexpr float BT_TO_UU = 50.f;
constexpr float TICK_DT = 1.f / 120.f;   // Rocket League physics rate 120 Hz

// --- World ---
constexpr float GRAVITY_Z = -650.f;               // RLConst::GRAVITY_Z (uu/s^2)
constexpr float ARENA_EXTENT_X = 4096.f;          // RLConst::ARENA_EXTENT_X
constexpr float ARENA_EXTENT_Y = 5120.f;          // RLConst::ARENA_EXTENT_Y
constexpr float ARENA_HEIGHT = 2048.f;            // RLConst::ARENA_HEIGHT (ceiling plane)
constexpr float ARENA_FRICTION = 0.6f;            // RLConst::ARENA_COLLISION_BASE_FRICTION
constexpr float ARENA_RESTITUTION = 0.3f;         // RLConst::ARENA_COLLISION_BASE_RESTITUTION

// --- Ball ---
constexpr float CAR_MASS_BT = 180.f;              // RLConst::CAR_MASS_BT
// Real Rocket League: ball invMass = 0x3d088888 = 1 / 30.000002f, ball radius = 91.24999f (1.8249998 bt)
constexpr float BALL_MASS_BT = 30.000002f;        // real RL ball mass (BT)
constexpr float BALL_RADIUS = 91.24999f;          // real RL Soccar ball collision radius (uu)
constexpr float BALL_DRAG = 0.03f;                // RLConst::BALL_DRAG (Bullet linear damping)
constexpr float BALL_FRICTION = 0.35f;            // RLConst::BALL_FRICTION
constexpr float BALL_RESTITUTION = 0.6f;          // RLConst::BALL_RESTITUTION
constexpr float BALL_MAX_SPEED = 6000.f;          // RLConst::BALL_MAX_SPEED
constexpr float BALL_MAX_ANG_SPEED = 6.f;         // RLConst::BALL_MAX_ANG_SPEED
constexpr float BALL_REST_Z = 93.15f;             // RLConst::BALL_REST_Z
constexpr float GOAL_THRESHOLD_Y = 5124.25f;      // RLConst::SOCCAR_GOAL_SCORE_BASE_THRESHOLD_Y

// --- Bullet behaviour as configured in RocketSim (Bullet 3.24 defaults, zlib) ---
// Contact threshold: gContactBreakingThreshold (0.02) * angular motion disc of the sphere (= radius in BT)
constexpr float CONTACT_BREAKING_FRAC = 0.02f;
constexpr float RESTITUTION_VEL_THRESH_BT = 0.2f;  // btContactSolverInfo::m_restitutionVelocityThreshold
constexpr int SOLVER_ITERATIONS = 10;              // btContactSolverInfo::m_numIterations
constexpr float SOLVER_ERP2 = 0.8f;                // RocketSim Arena.cpp: solverInfo.m_erp2 = 0.8
constexpr float SPLIT_TURN_ERP = 0.1f;             // btContactSolverInfo::m_splitImpulseTurnErp
constexpr float WARMSTART_FACTOR = 0.85f;          // btContactSolverInfo::m_warmstartingFactor
constexpr float SLEEP_LIN_THRESH_BT = 0.8f;        // btRigidBody default m_linearSleepingThreshold
constexpr float SLEEP_ANG_THRESH = 1.0f;           // btRigidBody default m_angularSleepingThreshold
constexpr float SLEEP_TIME = 2.0f;                 // gDeactivationTime
constexpr float ANGULAR_MOTION_THRESHOLD = 0.5f * 1.5707963267948966f; // btTransformUtil

} // namespace bsim
