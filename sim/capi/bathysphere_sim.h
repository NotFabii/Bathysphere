// Bathysphere – C interface of the GPU simulator (loaded from Python via ctypes).
// All buffers passed in are CUDA device pointers owned by the caller (e.g. torch tensors).
#pragma once
#include <stdint.h>

#ifdef _WIN32
#define BSIM_API extern "C" __declspec(dllexport)
#else
#define BSIM_API extern "C" __attribute__((visibility("default")))
#endif

// Layout of one sim in the exported state (floats, Unreal units / seconds / radians):
//   ball:  pos(3) vel(3) angvel(3)                                           -> BSIM_BALL_W
//   car c: pos(3) vel(3) angvel(3) forward(3) up(3)
//          boost(0..100) on_ground has_flip is_demoed team touched supersonic -> BSIM_CAR_W
//   pads:  34 values, 1 = available, 0 = on cooldown                          -> BSIM_PADS_W
#define BSIM_BALL_W 9
#define BSIM_CAR_W 22
#define BSIM_PADS_W 34
// Controls per car (floats): throttle steer pitch yaw roll jump boost handbrake
#define BSIM_CTL_W 8

BSIM_API const char* bsim_last_error();
BSIM_API int bsim_version();

// Loads the Soccar collision meshes (folder with the RocketSim .cmf dumps) and uploads them to the GPU.
BSIM_API void* bsim_arena_load(const char* mesh_dir);
BSIM_API void bsim_arena_free(void* arena);

// n_cars = 2, 4 or 6 (cars 0..n/2-1 blue, the rest orange). tick_skip = physics ticks per step (120 Hz).
BSIM_API void* bsim_create(void* arena, int n_sims, int n_cars, int tick_skip, uint32_t seed);
BSIM_API void bsim_free(void* env);
BSIM_API int bsim_state_width(int n_cars);

// Body preset IDs (Psyonix exact hitboxes):
//   0 = Octane, 1 = Dominus, 2 = Plank, 3 = Breakout, 4 = Hybrid, 5 = Merc
#define BSIM_BODY_OCTANE   0
#define BSIM_BODY_DOMINUS  1
#define BSIM_BODY_PLANK    2
#define BSIM_BODY_BREAKOUT 3
#define BSIM_BODY_HYBRID   4
#define BSIM_BODY_MERC     5

// Random kickoff for every sim with mask[i] != 0 (mask == NULL: all sims).
BSIM_API int bsim_reset(void* env, const uint8_t* mask, void* stream);
// Runs tick_skip ticks with fixed controls [n_sims][n_cars][8]. goal[i] is set to 0 (no goal), 1 (blue scored) or
// 2 (orange scored); a sim with a goal is reset to a new kickoff inside the step.
BSIM_API int bsim_step(void* env, const float* controls, int32_t* goal, void* stream);
// Like bsim_step, but made for training: also ends episodes on time limits and keeps the last state of an episode.
//   done[i]        0 = running, 1 = goal (terminal), 2 = time limit (truncated)
//   final_out      state at the end of the step, before any reset [n_sims][state_width]
//   state_out      state after matches with done != 0 got a new random kickoff; equal to final_out for the others
//   max_ticks      episode length limit, no_touch_ticks: limit without a ball touch (physics ticks, 0 = off)
// A match that scores stands still for the rest of the step. Resets and written states restart both limits.
BSIM_API int bsim_transition(void* env, const float* controls, int32_t* goal, uint8_t* done, float* final_out,
                             float* state_out, int max_ticks, int no_touch_ticks, void* stream);
// Flight of the ball without cars, from the ball in state_in [n_sims][state_width]. Writes pos(3) vel(3) angvel(3) after
// 0, 1, ..., n_steps steps of tick_skip ticks to out [n_sims][n_steps + 1][9]. Stops at a goal. Does not change the sims.
BSIM_API int bsim_predict_ball(void* env, const float* state_in, float* out, int n_steps, int tick_skip, void* stream);
// Writes the state of all sims to out [n_sims][state_width].
BSIM_API int bsim_export(void* env, float* out, void* stream);
// Sets the car body preset (0..5, default Octane=0) for all cars in env.
BSIM_API int bsim_set_body(void* env, int body_id);
// Writes arbitrary states [n_sims][state_width] (same layout as bsim_export) into sims where mask[i] != 0 (mask == NULL: all sims).
BSIM_API int bsim_set_state(void* env, const float* state_in, const uint8_t* mask, void* stream);
