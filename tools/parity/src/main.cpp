// Parity harness: Bathysphere vs. RocketSim (derived from the project harness parity/src/main.cpp)
// Originally: CARL vs. RocketSim (pinned v2.2.1), tick by tick, same initial states and inputs.
// Output: CSV, one row per (scenario, tick, object, simulator). Analysis: parity/analyze.py.
//
// Usage: parity_harness.exe <collision_meshes_dir> <out.csv> [filter]
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

#include "RocketSim.h"
#include "parity_types.h"
#include "../libsrc/bullet3-3.24/BulletCollision/BroadphaseCollision/btRSBroadphase.h"
#include "../libsrc/bullet3-3.24/BulletCollision/CollisionShapes/btBvhTriangleMeshShape.h"
#include "../libsrc/bullet3-3.24/BulletCollision/CollisionShapes/btOptimizedBvh.h"

using namespace parity;
namespace RS = RocketSim;

namespace {

bool g_ballDbg = false;
std::string g_ballDbgScen;
int g_ballDbgTick = -1;
bool g_debug = false; // PARITY_DEBUG=1: per-wheel output for car0 (only meaningful with a debug build)

// ---------- Orientations (right-handed basis forward/right/up, as in RocketSim RotMat) ----------
V3 rotAxis(V3 v, V3 k, float a) // Rodrigues
{
    const float c = std::cos(a), s = std::sin(a);
    const float d = k.x * v.x + k.y * v.y + k.z * v.z;
    const V3 kxv = { k.y * v.z - k.z * v.y, k.z * v.x - k.x * v.z, k.x * v.y - k.y * v.x };
    return { v.x * c + kxv.x * s + k.x * d * (1 - c), v.y * c + kxv.y * s + k.y * d * (1 - c),
             v.z * c + kxv.z * s + k.z * d * (1 - c) };
}
struct Frame { V3 f, r, u; };
// Yaw about world Z, then pitch about the local right axis (nose up = positive), then roll about the local forward axis.
Frame frame(float yaw, float pitch = 0.f, float roll = 0.f)
{
    Frame o{ {1, 0, 0}, {0, 1, 0}, {0, 0, 1} };
    const V3 z{ 0, 0, 1 };
    o = { rotAxis(o.f, z, yaw), rotAxis(o.r, z, yaw), rotAxis(o.u, z, yaw) };
    const V3 r = o.r;
    o = { rotAxis(o.f, r, -pitch), o.r, rotAxis(o.u, r, -pitch) };
    const V3 f = o.f;
    o = { o.f, rotAxis(o.r, f, roll), rotAxis(o.u, f, roll) };
    return o;
}

constexpr float PI = 3.14159265f;
constexpr float CAR_REST_Z = 17.f;   // RocketSim CAR_SPAWN_REST_Z
constexpr float BALL_REST_Z = 93.15f;

CarInit car(int team, V3 pos, float yaw, V3 vel = { 0, 0, 0 }, bool ground = true, float boost = 100.f,
            float pitch = 0.f, float roll = 0.f, V3 ang = { 0, 0, 0 })
{
    const Frame fr = frame(yaw, pitch, roll);
    return { team, pos, vel, ang, fr.f, fr.r, fr.u, boost, ground ? 1 : 0 };
}

using CtlFn = std::function<Ctl(int tick, int carIdx)>;

struct Scenario {
    std::string name, cls;
    int ticks;
    BallInit ball;
    std::vector<CarInit> cars;
    CtlFn ctl;
};

Ctl none() { return {}; }
const BallInit BALL_AWAY{ {0, 0, BALL_REST_Z}, {0, 0, 0}, {0, 0, 0} };       // centre, at rest
const BallInit BALL_FAR{ {3000, 4000, BALL_REST_Z}, {0, 0, 0}, {0, 0, 0} };  // out of the way

std::vector<Scenario> scenarios()
{
    std::vector<Scenario> s;
    const CtlFn idle = [](int, int) { return none(); };

    // --- Ball alone ---
    s.push_back({ "ball_freefall", "ball_free", 240, { {0, 0, 1500}, {0, 0, 0}, {0, 0, 0} }, {}, idle });
    s.push_back({ "ball_flight_spin", "ball_free", 120, { {0, -2000, 300}, {300, 1200, 900}, {2, -3, 1} }, {}, idle });
    s.push_back({ "ball_fast_flight", "ball_free", 90, { {0, 0, 1000}, {4000, 3000, 500}, {0, 0, 0} }, {}, idle });
    s.push_back({ "ball_bounce_floor", "ball_arena", 240, { {0, 0, 800}, {200, 0, -500}, {0, 0, 0} }, {}, idle });
    s.push_back({ "ball_roll_floor", "ball_arena", 240, { {0, 0, BALL_REST_Z}, {800, 300, 0}, {0, 0, 0} }, {}, idle });
    s.push_back({ "ball_side_wall", "ball_arena", 120, { {3200, 0, 600}, {2500, 0, 0}, {0, 0, 0} }, {}, idle });
    s.push_back({ "ball_back_wall", "ball_arena", 120, { {1500, 4200, 800}, {0, 3000, 200}, {0, 0, 0} }, {}, idle });
    s.push_back({ "ball_ceiling", "ball_arena", 90, { {0, 0, 1600}, {0, 0, 2500}, {0, 0, 0} }, {}, idle });
    s.push_back({ "ball_corner", "ball_arena", 150, { {2800, 4000, 400}, {2000, 2000, 0}, {0, 0, 0} }, {}, idle });
    s.push_back({ "ball_into_goal", "ball_arena", 120, { {0, 4000, 300}, {0, 3000, 0}, {0, 0, 0} }, {}, idle });
    s.push_back({ "ball_grazing_wall", "ball_arena", 120, { {3500, -1000, 400}, {600, 2500, 0}, {0, 0, 0} }, {}, idle });
    s.push_back({ "ball_hispeed_floor", "ball_arena", 90, { {0, 0, 400}, {3000, 0, -4000}, {0, 0, 0} }, {}, idle });
    // Random throws (Bathysphere addition, Claude): 40 deterministic starts, 600 ticks (5 s), so that walls, corners,
    // ramps, goals and ceiling are hit in many combinations.
    {
        uint32_t st = 12345u;
        auto rnd = [&](float lo, float hi) { st = st * 1664525u + 1013904223u; return lo + (hi - lo) * ((st >> 8) / 16777216.f); };
        for (int k = 0; k < 40; k++) {
            char nm[32];
            std::snprintf(nm, sizeof nm, "ballrand_%02d", k);
            BallInit b{ { rnd(-3500, 3500), rnd(-4500, 4500), rnd(150, 1800) },
                        { rnd(-4000, 4000), rnd(-4000, 4000), rnd(-1500, 2000) },
                        { rnd(-4, 4), rnd(-4, 4), rnd(-4, 4) } };
            s.push_back({ nm, "ball_arena", 600, b, {}, idle });
        }
    }

    // --- Car on the ground ---
    auto c0 = std::vector<CarInit>{ car(0, { 0, -2000, CAR_REST_Z }, PI / 2) };
    s.push_back({ "car_idle", "car_ground", 120, BALL_FAR, c0, idle });
    s.push_back({ "car_throttle", "car_ground", 240, BALL_FAR, c0, [](int, int) { Ctl c{}; c.throttle = 1; return c; } });
    s.push_back({ "car_half_throttle", "car_ground", 180, BALL_FAR, c0, [](int, int) { Ctl c{}; c.throttle = .5f; return c; } });
    s.push_back({ "car_boost_ground", "car_ground", 240, BALL_FAR, c0, [](int, int) { Ctl c{}; c.throttle = 1; c.boost = 1; return c; } });
    s.push_back({ "car_brake", "car_ground", 180, BALL_FAR, { car(0, { 0, -2000, CAR_REST_Z }, PI / 2, { 0, 1500, 0 }) },
                  [](int, int) { Ctl c{}; c.throttle = -1; return c; } });
    s.push_back({ "car_coast", "car_ground", 180, BALL_FAR, { car(0, { 0, -2000, CAR_REST_Z }, PI / 2, { 0, 1500, 0 }) }, idle });
    s.push_back({ "car_reverse", "car_ground", 180, BALL_FAR, c0, [](int, int) { Ctl c{}; c.throttle = -1; return c; } });
    s.push_back({ "car_steer", "car_ground", 240, BALL_FAR, c0, [](int, int) { Ctl c{}; c.throttle = 1; c.steer = 1; return c; } });
    s.push_back({ "car_powerslide", "car_ground", 180, BALL_FAR, { car(0, { 0, -2000, CAR_REST_Z }, PI / 2, { 0, 1400, 0 }) },
                  [](int, int) { Ctl c{}; c.throttle = 1; c.steer = -1; c.handbrake = 1; return c; } });
    // Control variant: input only from tick 10 on (rules out state-injection artefacts in the 1st tick)
    s.push_back({ "car_powerslide_settled", "car_ground", 180, BALL_FAR, { car(0, { 0, -2000, CAR_REST_Z }, PI / 2, { 0, 1400, 0 }) },
                  [](int t, int) { Ctl c{}; if (t >= 10) { c.throttle = 1; c.steer = -1; c.handbrake = 1; } return c; } });
    s.push_back({ "car_steer_moving_settled", "car_ground", 180, BALL_FAR, { car(0, { 0, -2000, CAR_REST_Z }, PI / 2, { 0, 1000, 0 }) },
                  [](int t, int) { Ctl c{}; if (t >= 10) { c.throttle = 1; c.steer = 1; } return c; } });
    s.push_back({ "car_supersonic", "car_ground", 300, BALL_FAR, { car(0, { 0, -4000, CAR_REST_Z }, PI / 2, { 0, 1800, 0 }) },
                  [](int, int) { Ctl c{}; c.throttle = 1; c.boost = 1; return c; } });

    // --- Jumps, flips, air control (start on the ground, at rest) ---
    auto jumpFor = [](int holdTicks) { return CtlFn([holdTicks](int t, int) { Ctl c{}; c.jump = t < holdTicks; return c; }); };
    s.push_back({ "jump_short", "car_jump", 150, BALL_FAR, c0, jumpFor(1) });
    s.push_back({ "jump_held", "car_jump", 150, BALL_FAR, c0, jumpFor(30) });
    s.push_back({ "double_jump", "car_jump", 180, BALL_FAR, c0, [](int t, int) { Ctl c{}; c.jump = t < 10 || (t >= 20 && t < 22); return c; } });
    auto flip = [](float pitch, float steer) { return CtlFn([=](int t, int) {
        Ctl c{}; c.jump = t < 10 || (t >= 20 && t < 22);
        if (t >= 20) { c.pitch = pitch; c.steer = steer; } return c; }); };
    s.push_back({ "front_flip", "car_jump", 150, BALL_FAR, c0, flip(-1, 0) });
    s.push_back({ "back_flip", "car_jump", 150, BALL_FAR, c0, flip(1, 0) });
    s.push_back({ "side_flip", "car_jump", 150, BALL_FAR, c0, flip(0, 1) });
    s.push_back({ "diag_flip", "car_jump", 150, BALL_FAR, c0, flip(-1, 1) });
    s.push_back({ "flip_cancel", "car_jump", 150, BALL_FAR, c0, [](int t, int) {
        Ctl c{}; c.jump = t < 10 || (t >= 20 && t < 22);
        if (t >= 20 && t < 22) c.pitch = -1; if (t >= 24) c.pitch = 1; return c; } });
    // Air control: car starts in the air
    auto air = std::vector<CarInit>{ car(0, { 0, 0, 1000 }, 0, { 0, 0, 0 }, false) };
    s.push_back({ "air_pitch", "car_air", 90, BALL_FAR, air, [](int, int) { Ctl c{}; c.pitch = 1; return c; } });
    s.push_back({ "air_yaw", "car_air", 90, BALL_FAR, air, [](int, int) { Ctl c{}; c.steer = 1; return c; } });
    s.push_back({ "air_roll", "car_air", 90, BALL_FAR, air, [](int, int) { Ctl c{}; c.roll = 1; return c; } });
    s.push_back({ "air_combo_boost", "car_air", 90, BALL_FAR, air, [](int, int) { Ctl c{}; c.pitch = .5f; c.steer = -.7f; c.roll = .3f; c.boost = 1; return c; } });
    s.push_back({ "air_flip_from_air", "car_air", 90, BALL_FAR, air, [](int t, int) { Ctl c{}; c.jump = t < 2; c.pitch = -1; return c; } });

    // --- Landings, walls ---
    s.push_back({ "land_flat", "car_land", 150, BALL_FAR, { car(0, { 0, 0, 300 }, 0.3f, { 300, 0, -200 }, false) }, idle });
    s.push_back({ "land_tilted", "car_land", 150, BALL_FAR, { car(0, { 0, 0, 300 }, 0, { 0, 0, 0 }, false, 100, 0.4f, 0.6f) }, idle });
    s.push_back({ "land_upside_down", "car_land", 240, BALL_FAR, { car(0, { 0, 0, 200 }, 0, { 0, 0, 0 }, false, 100, 0, PI) }, idle });
    s.push_back({ "drive_up_wall", "car_wall", 180, BALL_FAR, { car(0, { 3200, 0, CAR_REST_Z }, 0, { 1600, 0, 0 }) },
                  [](int, int) { Ctl c{}; c.throttle = 1; return c; } });
    s.push_back({ "jump_into_wall", "car_wall", 150, BALL_FAR, { car(0, { 3600, 0, CAR_REST_Z }, 0, { 1200, 0, 0 }) },
                  [](int t, int) { Ctl c{}; c.throttle = 1; c.jump = t < 8; return c; } });

    // --- Car-ball ---
    s.push_back({ "car_hits_ball", "car_ball", 150, { {0, 0, BALL_REST_Z}, {0, 0, 0}, {0, 0, 0} },
                  { car(0, { 0, -1000, CAR_REST_Z }, PI / 2, { 0, 1400, 0 }) }, [](int, int) { Ctl c{}; c.throttle = 1; return c; } });
    s.push_back({ "car_hits_ball_boost", "car_ball", 120, { {0, 0, BALL_REST_Z}, {0, 0, 0}, {0, 0, 0} },
                  { car(0, { 0, -1500, CAR_REST_Z }, PI / 2, { 0, 2000, 0 }) }, [](int, int) { Ctl c{}; c.throttle = 1; c.boost = 1; return c; } });
    s.push_back({ "ball_on_roof", "car_ball", 150, { {0, -2000, 400}, {0, 0, 0}, {0, 0, 0} }, c0, idle });
    s.push_back({ "flip_into_ball", "car_ball", 150, { {0, -1500, BALL_REST_Z}, {0, 0, 0}, {0, 0, 0} },
                  { car(0, { 0, -1900, CAR_REST_Z }, PI / 2, { 0, 1000, 0 }) },
                  [](int t, int) { Ctl c{}; c.throttle = 1; c.jump = t < 3 || (t >= 6 && t < 8); if (t >= 6) c.pitch = -1; return c; } });
    s.push_back({ "ball_glance_car", "car_ball", 120, { {300, -1700, 200}, {-900, 0, 0}, {0, 0, 0} },
                  { car(0, { 0, -1700, CAR_REST_Z }, PI / 2) }, idle });

    // --- Car-car ---
    s.push_back({ "car_head_on", "car_car", 150, BALL_FAR,
                  { car(0, { 0, -800, CAR_REST_Z }, PI / 2, { 0, 1000, 0 }), car(1, { 0, 800, CAR_REST_Z }, -PI / 2, { 0, -1000, 0 }) },
                  [](int, int) { Ctl c{}; c.throttle = 1; return c; } });
    s.push_back({ "car_side_bump", "car_car", 150, BALL_FAR,
                  { car(0, { -600, 0, CAR_REST_Z }, 0, { 1500, 0, 0 }), car(1, { 0, -300, CAR_REST_Z }, PI / 2, { 0, 400, 0 }) },
                  [](int, int) { Ctl c{}; c.throttle = 1; return c; } });
    s.push_back({ "car_demo", "car_car", 120, BALL_FAR,
                  { car(0, { 0, -1500, CAR_REST_Z }, PI / 2, { 0, 2250, 0 }), car(1, { 0, 0, CAR_REST_Z }, 0) },
                  [](int, int c) { Ctl k{}; if (c == 0) { k.throttle = 1; k.boost = 1; } return k; } });

    // Supersonic hysteresis: set from 2200, held down to 2100 during the first second
    s.push_back({ "demo_supersonic_maintained", "car_car", 90, BALL_FAR,
                  { car(0, { 0, -700, CAR_REST_Z }, PI / 2, { 0, 2250, 0 }), car(1, { 0, 0, CAR_REST_Z }, 0) },
                  [](int t, int c) { Ctl k{}; if (c == 0) k.throttle = (t >= 1 && t < 4) ? -1.f : 1.f; return k; } });
    s.push_back({ "bump_never_supersonic", "car_car", 90, BALL_FAR,
                  { car(0, { 0, -700, CAR_REST_Z }, PI / 2, { 0, 2160, 0 }), car(1, { 0, 0, CAR_REST_Z }, 0) },
                  [](int, int) { return none(); } });

    // --- Boost-Pads ---
    // Small pad at (0, -2816) in the RocketSim layout; car drives over it
    s.push_back({ "boost_pad_pickup", "boost", 180, BALL_FAR,
                  { car(0, { 0, -3500, CAR_REST_Z }, PI / 2, { 0, 1200, 0 }, true, 20.f) },
                  [](int, int) { Ctl c{}; c.throttle = 1; return c; } });
    s.push_back({ "boost_consumption", "boost", 180, BALL_FAR, c0, [](int t, int) { Ctl c{}; c.boost = t < 120; c.throttle = 1; return c; } });
    return s;
}

// ---------- RocketSim side ----------
RS::Vec rv(V3 v) { return RS::Vec(v.x, v.y, v.z); }
V3 pv(const RS::Vec& v) { return { v.x, v.y, v.z }; }

ObjState rsCar(RS::Car* car)
{
    const RS::CarState s = car->GetState();
    ObjState o{};
    o.pos = pv(s.pos); o.vel = pv(s.vel); o.ang = pv(s.angVel);
    o.fwd = pv(s.rotMat.forward); o.right = pv(s.rotMat.right); o.up = pv(s.rotMat.up);
    o.onGround = s.isOnGround; o.hasJumped = s.hasJumped; o.hasDoubleJumped = s.hasDoubleJumped;
    o.hasFlipped = s.hasFlipped; o.isFlipping = s.isFlipping; o.isJumping = s.isJumping; o.demoed = s.isDemoed;
    o.boost = s.boost; o.jumpTime = s.jumpTime; o.flipTime = s.flipTime; o.handbrakeVal = s.handbrakeVal;
    o.ballTouchTick = s.ballHitInfo.isValid ? (int)s.ballHitInfo.tickCountWhenHit : -1;
    return o;
}

void writeRow(FILE* f, const Scenario& sc, int tick, const char* obj, const char* sim, const ObjState& o)
{
    std::fprintf(f, "%s,%s,%d,%s,%s,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,"
                    "%.7g,%.7g,%.7g,%.7g,%.7g,%.7g,%.7g,%.7g,%.7g,%d,%d,%d,%d,%d,%d,%d,%.6g,%.6g,%.6g,%.6g,%d,%d\n",
                 sc.name.c_str(), sc.cls.c_str(), tick, obj, sim,
                 o.pos.x, o.pos.y, o.pos.z, o.vel.x, o.vel.y, o.vel.z, o.ang.x, o.ang.y, o.ang.z,
                 o.fwd.x, o.fwd.y, o.fwd.z, o.right.x, o.right.y, o.right.z, o.up.x, o.up.y, o.up.z,
                 o.onGround, o.hasJumped, o.hasDoubleJumped, o.hasFlipped, o.isFlipping, o.isJumping, o.demoed,
                 o.boost, o.jumpTime, o.flipTime, o.handbrakeVal, o.ballTouchTick, o.scored);
}

} // namespace

int main(int argc, char** argv)
{
    if (argc < 3) { std::fprintf(stderr, "usage: %s <collision_meshes_dir> <out.csv> [filter]\n", argv[0]); return 2; }
    const std::string filter = argc > 3 ? argv[3] : "";
    RS::Init(argv[1], true);
    bsimInit(argv[1]);
#ifndef PARITY_CARL
    {   // Check: replicated BVH traversal order == Bullet
        struct Cb : btTriangleCallback {
            std::vector<int> v;
            void processTriangle(btVector3*, int, int tri) override { v.push_back(tri); }
        };
        auto& shapes = RS::GetArenaCollisionShapes(RS::GameMode::SOCCAR);
        int bad = 0;
        for (size_t i = 0; i < shapes.size(); i++) {
            Cb cb;
            shapes[i]->processAllTriangles(&cb, btVector3(-1e6f, -1e6f, -1e6f), btVector3(1e6f, 1e6f, 1e6f));
            const std::vector<int>* mine = bsimBvhOrder((int)i);
            if (!mine || *mine != cb.v) {
                bad++;
                size_t k = 0;
                while (mine && k < mine->size() && k < cb.v.size() && (*mine)[k] == cb.v[k]) k++;
                std::printf("[bvh] mesh %zu: MISMATCH (bullet %zu, bathysphere %zu, equal up to %zu)\n", i, cb.v.size(), mine ? mine->size() : 0, k);
            }
        }
        std::printf("[bvh] %zu meshes, %d mismatched\n", shapes.size(), bad);
    }
#endif
    g_debug = std::getenv("PARITY_DEBUG") != nullptr;
    if (const char* bd = std::getenv("PARITY_BALLDBG")) {   // format scenario:tick
        std::string v = bd;
        const size_t c = v.rfind(':');
        if (c != std::string::npos) { g_ballDbg = true; g_ballDbgScen = v.substr(0, c); g_ballDbgTick = std::atoi(v.c_str() + c + 1); }
    }

    FILE* f = std::fopen(argv[2], "w");
    std::fprintf(f, "scenario,cls,tick,obj,sim,px,py,pz,vx,vy,vz,wx,wy,wz,fx,fy,fz,rx,ry,rz,ux,uy,uz,"
                    "on_ground,has_jumped,has_djump,has_flipped,is_flipping,is_jumping,demoed,boost,jump_time,flip_time,handbrake,ball_touch_tick,scored\n");

    int nRun = 0;
    for (const Scenario& sc : scenarios()) {
        if (!filter.empty() && sc.name.find(filter) == std::string::npos && sc.cls.find(filter) == std::string::npos) continue;
        int nBlue = 0, nOrange = 0;
        for (auto& c : sc.cars) (c.team ? nOrange : nBlue)++;
        const int nCars = (int)sc.cars.size();
        // CARL needs at least one car per sim -> ball-only scenarios get a distant car at rest
        std::vector<CarInit> cars = sc.cars;
#ifdef PARITY_CARL
        // like the CARL harness in parity/: a distant car at rest on both sides
        if (nCars == 0) cars.push_back(car(0, { -3000, -4500, CAR_REST_Z }, 0));
#endif
        const int n = (int)cars.size();

        bsimSetup(sc.ball, cars.data(), n);

        RS::Arena* arena = RS::Arena::Create(RS::GameMode::SOCCAR);
        if (std::getenv("PARITY_BPCHECK") && nRun == 0) {   // broadphase cells of both sides after one step
            arena->Step(1);
            auto* bp = (btRSBroadphase*)arena->_bulletWorld.getBroadphase();
            FILE* fr = std::fopen("bp_rs.txt", "w");
            auto& arr = arena->_bulletWorld.getCollisionObjectArray();
            for (int i = 0; i < 20; i++) {
                const btBroadphaseProxy* h = arr[i]->getBroadphaseHandle();
                std::fprintf(fr, "aabb %d %.9g %.9g %.9g %.9g %.9g %.9g\n", i, h->m_aabbMin.x(), h->m_aabbMin.y(), h->m_aabbMin.z(),
                             h->m_aabbMax.x(), h->m_aabbMax.y(), h->m_aabbMax.z());
            }
            for (int c = 0; c < bp->totalCells; c++) {
                std::fprintf(fr, "cell %d", c);
                for (auto* sh : bp->cells[c].staticHandles) std::fprintf(fr, " %d", sh->m_uniqueId - 2);
                std::fprintf(fr, "\n");
            }
            {   // hits per mesh and cell (processAllTriangles) directly from Bullet
                struct HitCb : public btTriangleCallback { bool hit = false; void processTriangle(btVector3*, int, int) override { hit = true; } };
                for (int s = 0; s < 16; s++) {
                    auto* sh = (btTriangleMeshShape*)arr[s]->getCollisionShape();
                    for (int i = 0; i < bp->cellsX; i++) for (int j = 0; j < bp->cellsY; j++) for (int k = 0; k < bp->cellsZ; k++) {
                        HitCb cb;
                        const btVector3 cmin = bp->GetCellMinPos(i, j, k), cmax = cmin + btVector3(bp->cellSize, bp->cellSize, bp->cellSize);
                        sh->processAllTriangles(&cb, cmin, cmax);
                        if (cb.hit) std::fprintf(fr, "hit %d %d %d %d\n", s, i, j, k);
                    }
                }
            }
            std::fclose(fr);
            FILE* fe = std::fopen("bp_se.txt", "w");
            bsimDumpBroadphase(fe);
            std::fclose(fe);
        }
        if (std::getenv("PARITY_STATICS") && nRun == 0) {   // static objects: uid, shape type, broadphase AABB (BT)
            auto& arr = arena->_bulletWorld.getCollisionObjectArray();
            for (int i = 0; i < arr.size(); i++) {
                const btCollisionObject* o = arr[i];
                const btBroadphaseProxy* h = o->getBroadphaseHandle();
                std::printf("[rs-obj %d] uid=%d st=%d static=%d aabb=(%.9g,%.9g,%.9g)-(%.9g,%.9g,%.9g)\n", i, h ? h->m_uniqueId : -1,
                            o->getCollisionShape()->getShapeType(), (int)o->isStaticOrKinematicObject(),
                            h ? h->m_aabbMin.x() : 0., h ? h->m_aabbMin.y() : 0., h ? h->m_aabbMin.z() : 0.,
                            h ? h->m_aabbMax.x() : 0., h ? h->m_aabbMax.y() : 0., h ? h->m_aabbMax.z() : 0.);
            }
        }
        std::vector<RS::Car*> rsCars;
        for (auto& ci : cars) {
            RS::Car* c = arena->AddCar(ci.team ? RS::Team::ORANGE : RS::Team::BLUE, RS::CAR_CONFIG_OCTANE);
            RS::CarState st{};
            st.pos = rv(ci.pos); st.vel = rv(ci.vel); st.angVel = rv(ci.ang);
            st.rotMat = RS::RotMat(rv(ci.fwd), rv(ci.right), rv(ci.up));
            st.boost = ci.boost; st.isOnGround = ci.onGround;
            c->SetState(st);
            rsCars.push_back(c);
        }
        RS::BallState bs{};
        bs.pos = rv(sc.ball.pos); bs.vel = rv(sc.ball.vel); bs.angVel = rv(sc.ball.ang);
        arena->ball->SetState(bs);

        ObjState cb, cc[MAX_CARS];
        for (int tick = 0; tick <= sc.ticks; tick++) {
            // log the state AFTER `tick` ticks (tick 0 = injected initial state)
            bsimCapture(&cb, cc, n);
            RS::BallState b = arena->ball->GetState();
            ObjState rb{}; rb.pos = pv(b.pos); rb.vel = pv(b.vel); rb.ang = pv(b.angVel); rb.ballTouchTick = -1;
            rb.scored = arena->IsBallScored();
            writeRow(f, sc, tick, "ball", "bsim", cb);
            writeRow(f, sc, tick, "ball", "rs", rb);
            for (int c = 0; c < (int)sc.cars.size(); c++) {
                char name[8]; std::snprintf(name, sizeof name, "car%d", c);
                writeRow(f, sc, tick, name, "bsim", cc[c]);
                writeRow(f, sc, tick, name, "rs", rsCar(rsCars[c]));
            }
            // After a goal CARL resets the ball, RocketSim (without game logic) does not -> scenario ends at the goal tick
            if (tick == sc.ticks || cb.scored || rb.scored) break;

            Ctl ctl[MAX_CARS]{};
            for (int c = 0; c < (int)sc.cars.size(); c++) ctl[c] = sc.ctl(tick, c);
            for (int c = 0; c < n; c++) {
                RS::CarControls k;
                k.throttle = ctl[c].throttle; k.steer = ctl[c].steer; k.yaw = ctl[c].steer; // CARL: yaw == steer
                k.pitch = ctl[c].pitch; k.roll = ctl[c].roll;
                k.jump = ctl[c].jump; k.boost = ctl[c].boost; k.handbrake = ctl[c].handbrake;
                rsCars[c]->controls = k;
            }
            if (g_debug) std::printf("TICK %d\n", tick + 1);
            if (g_debug && tick == 0 && !sc.cars.empty()) {
                auto& hb = rsCars[0]->_childHitboxShape;
                const btVector3 hm = hb.getHalfExtentsWithMargin() * BT_TO_UU, hn = hb.getHalfExtentsWithoutMargin() * BT_TO_UU;
                std::printf("[rs-box] margin=%.5f withMargin=%.5f,%.5f,%.5f withoutMargin=%.5f,%.5f,%.5f\n", hb.getMargin() * BT_TO_UU,
                    hm.x(), hm.y(), hm.z(), hn.x(), hn.y(), hn.z());
            }
            const bool ballDbg = g_ballDbg && sc.name == g_ballDbgScen && (g_ballDbgTick < 0 || tick == g_ballDbgTick);
            if (ballDbg) std::printf("TICKDBG %d\n", tick + 1);
            if (ballDbg) bsimDumpBallContacts();
            bsimStep(ctl, n);
            arena->Step(1);
            if (ballDbg) {   // RocketSim: manifolds of this tick (only released in the next tick)
                auto* disp = arena->_bulletWorld.getDispatcher();
                for (int m = 0; m < disp->getNumManifolds(); m++) {
                    btPersistentManifold* pm = disp->getManifoldByIndexInternal(m);
                    auto* o0 = (const btCollisionObject*)pm->getBody0(); auto* o1 = (const btCollisionObject*)pm->getBody1();
                    std::printf("[rs-man %d] st%d/%d b0=%p(tag %d uid %d) b1=%p(tag %d uid %d) n=%d\n", m, o0->getCollisionShape()->getShapeType(), o1->getCollisionShape()->getShapeType(), (void*)o0, o0->getIslandTag(), o0->getBroadphaseHandle() ? o0->getBroadphaseHandle()->m_uniqueId : -9,
                                (void*)o1, o1->getIslandTag(), o1->getBroadphaseHandle() ? o1->getBroadphaseHandle()->m_uniqueId : -9, pm->getNumContacts());
                    for (int i = 0; i < pm->getNumContacts(); i++) {
                        const btManifoldPoint& cp = pm->getContactPoint(i);
                        std::printf("   n=(%.6f,%.6f,%.6f) d=%.6f pA=(%.5f,%.5f,%.5f) pB=(%.5f,%.5f,%.5f)\n",
                            cp.m_normalWorldOnB.x(), cp.m_normalWorldOnB.y(), cp.m_normalWorldOnB.z(), cp.m_distance1,
                            cp.m_positionWorldOnA.x(), cp.m_positionWorldOnA.y(), cp.m_positionWorldOnA.z(),
                            cp.m_positionWorldOnB.x(), cp.m_positionWorldOnB.y(), cp.m_positionWorldOnB.z());
                    }
                }
            }
            if (g_debug && !sc.cars.empty()) {
                const RS::CarState cs = rsCars[0]->GetState();
                if (cs.ballHitInfo.isValid && cs.ballHitInfo.tickCountWhenHit + 1 == arena->tickCount)
                    std::printf("[rs-cb]   tick=%d extra=%.4f,%.4f,%.4f ballPosAtHit=%.3f,%.3f,%.3f relPosOnBall=%.3f,%.3f,%.3f\n", tick + 1,
                        cs.ballHitInfo.extraHitVel.x, cs.ballHitInfo.extraHitVel.y, cs.ballHitInfo.extraHitVel.z,
                        cs.ballHitInfo.ballPos.x, cs.ballHitInfo.ballPos.y, cs.ballHitInfo.ballPos.z,
                        cs.ballHitInfo.relativePosOnBall.x, cs.ballHitInfo.relativePosOnBall.y, cs.ballHitInfo.relativePosOnBall.z);
            }
            if (g_debug && !sc.cars.empty()) {
                auto* disp = arena->_bulletWorld.getDispatcher();
                for (int mi = 0; mi < disp->getNumManifolds(); mi++) {
                    btPersistentManifold* man = disp->getManifoldByIndexInternal(mi);
                    const bool b0 = man->getBody0() == &rsCars[0]->_rigidBody, b1 = man->getBody1() == &rsCars[0]->_rigidBody;
                    if (!b0 && !b1) continue;
                    bool other = man->getBody0() == &arena->ball->_rigidBody || man->getBody1() == &arena->ball->_rigidBody;
                    for (auto* rc : rsCars) if (rc != rsCars[0]) other |= man->getBody0() == &rc->_rigidBody || man->getBody1() == &rc->_rigidBody;
                    if (other) continue;
                    for (int pi = 0; pi < man->getNumContacts(); pi++) {
                        const btManifoldPoint& pt = man->getContactPoint(pi);
                        const btVector3 lp = b0 ? pt.m_localPointA : pt.m_localPointB;
                        std::printf("[rs-ca]   tick=%d i=%d dist=%.4f n=%.3f,%.3f,%.3f carLocal=%.2f,%.2f,%.2f jn=%.3f life=%d\n", tick + 1, pi,
                            pt.getDistance() * BT_TO_UU, pt.m_normalWorldOnB.x(), pt.m_normalWorldOnB.y(), pt.m_normalWorldOnB.z(),
                            lp.x() * BT_TO_UU, lp.y() * BT_TO_UU, lp.z() * BT_TO_UU, pt.m_appliedImpulse * BT_TO_UU, pt.getLifeTime());
                    }
                }
            }
            if (g_debug) {
                auto* disp = arena->_bulletWorld.getDispatcher();
                for (int mi = 0; mi < disp->getNumManifolds(); mi++) {
                    btPersistentManifold* man = disp->getManifoldByIndexInternal(mi);
                    const bool hasBall = man->getBody0() == &arena->ball->_rigidBody || man->getBody1() == &arena->ball->_rigidBody;
                    bool hasCar = false;
                    for (auto* rc : rsCars) hasCar |= man->getBody0() == &rc->_rigidBody || man->getBody1() == &rc->_rigidBody;
                    if (!hasBall || hasCar) continue;
                    for (int pi = 0; pi < man->getNumContacts(); pi++) {
                        const btManifoldPoint& pt = man->getContactPoint(pi);
                        std::printf("[rs-ba]   tick=%d i=%d dist=%.4f n=%.4f,%.4f,%.4f jn=%.3f jpush=%.3f life=%d\n", tick + 1, pi,
                            pt.getDistance() * BT_TO_UU, pt.m_normalWorldOnB.x(), pt.m_normalWorldOnB.y(), pt.m_normalWorldOnB.z(),
                            pt.m_appliedImpulse * BT_TO_UU, 0.0, pt.getLifeTime());
                    }
                }
            }
            if (g_debug && sc.cars.size() >= 2) {
                auto* disp = arena->_bulletWorld.getDispatcher();
                for (int mi = 0; mi < disp->getNumManifolds(); mi++) {
                    btPersistentManifold* man = disp->getManifoldByIndexInternal(mi);
                    if (man->getBody0() != &rsCars[0]->_rigidBody && man->getBody1() != &rsCars[0]->_rigidBody) continue;
                    if (man->getBody0() != &rsCars[1]->_rigidBody && man->getBody1() != &rsCars[1]->_rigidBody) continue;
                    const bool aIs0 = man->getBody0() == &rsCars[0]->_rigidBody;
                    for (int pi = 0; pi < man->getNumContacts(); pi++) {
                        const btManifoldPoint& pt = man->getContactPoint(pi);
                        std::printf("[rs-cc]   tick=%d body0=car%d i=%d nB=%.4f,%.4f,%.4f dist=%.4f pA=%.2f,%.2f,%.2f pB=%.2f,%.2f,%.2f jn=%.3f jt1=%.3f life=%d\n",
                            tick + 1, aIs0 ? 0 : 1, pi, pt.m_normalWorldOnB.x(), pt.m_normalWorldOnB.y(), pt.m_normalWorldOnB.z(),
                            pt.getDistance() * BT_TO_UU, pt.m_localPointA.x() * BT_TO_UU, pt.m_localPointA.y() * BT_TO_UU, pt.m_localPointA.z() * BT_TO_UU,
                            pt.m_localPointB.x() * BT_TO_UU, pt.m_localPointB.y() * BT_TO_UU, pt.m_localPointB.z() * BT_TO_UU,
                            pt.m_appliedImpulse * BT_TO_UU, pt.m_appliedImpulseLateral1 * BT_TO_UU, pt.getLifeTime());
                    }
                }
            }
            if (g_debug && !sc.cars.empty()) {
                RS::Car* c0 = rsCars[0];
                const btVector3 com = c0->_rigidBody.getCenterOfMassPosition();
                for (int w = 0; w < (int)c0->_bulletVehicle.m_wheelInfo.size(); w++) {
                    auto& wi = c0->_bulletVehicle.m_wheelInfo[w];
                    const btVector3 imp = wi.m_impulse * (1.f / 120.f) * BT_TO_UU;
                    const btVector3 cp = (wi.m_raycastInfo.m_contactPointWS - com) * BT_TO_UU;
                    std::printf("[rs-wheel]   w=%d steer=%.6f lat=%.6f lon=%.6f contact=%d imp=%.4f,%.4f,%.4f cp=%.3f,%.3f,%.3f\n",
                        w, wi.m_steerAngle, wi.m_latFriction, wi.m_longFriction, (int)wi.m_raycastInfo.m_isInContact,
                        imp.x(), imp.y(), imp.z(), cp.x(), cp.y(), cp.z());
                }
            }
        }
        delete arena;
        nRun++;
        std::printf("[parity] %-22s %-11s %4d ticks\n", sc.name.c_str(), sc.cls.c_str(), sc.ticks);
    }
    std::fclose(f);
    std::printf("[parity] %d scenarios -> %s\n", nRun, argv[2]);
    return 0;
}
