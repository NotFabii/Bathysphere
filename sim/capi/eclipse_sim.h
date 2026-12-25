// EclipseRL – C interface of the GPU simulator (loaded from Python via ctypes).
// All buffers passed in are CUDA device pointers owned by the caller (e.g. torch tensors).
#pragma once
#include <stdint.h>

#ifdef _WIN32
#define ESIM_API extern "C" __declspec(dllexport)
#else
#define ESIM_API extern "C" __attribute__((visibility("default")))
#endif

// Layout of one sim in the exported state (floats, Unreal units / seconds / radians):
//   ball:  pos(3) vel(3) angvel(3)                                           -> ESIM_BALL_W
//   car c: pos(3) vel(3) angvel(3) forward(3) up(3)
//          boost(0..100) on_ground has_flip is_demoed team touched supersonic -> ESIM_CAR_W
//   pads:  34 values, 1 = available, 0 = on cooldown                          -> ESIM_PADS_W
#define ESIM_BALL_W 9
#define ESIM_CAR_W 22
#define ESIM_PADS_W 34
// Controls per car (floats): throttle steer pitch yaw roll jump boost handbrake
#define ESIM_CTL_W 8

ESIM_API const char* esim_last_error();
ESIM_API int esim_version();

// Loads the Soccar collision meshes (folder with the RocketSim .cmf dumps) and uploads them to the GPU.
ESIM_API void* esim_arena_load(const char* mesh_dir);
ESIM_API void esim_arena_free(void* arena);

// n_cars = 2, 4 or 6 (cars 0..n/2-1 blue, the rest orange). tick_skip = physics ticks per step (120 Hz).
ESIM_API void* esim_create(void* arena, int n_sims, int n_cars, int tick_skip, uint32_t seed);
ESIM_API void esim_free(void* env);
ESIM_API int esim_state_width(int n_cars);

// Body preset IDs (Psyonix exact hitboxes):
//   0 = Octane, 1 = Dominus, 2 = Plank, 3 = Breakout, 4 = Hybrid, 5 = Merc
#define ESIM_BODY_OCTANE   0
#define ESIM_BODY_DOMINUS  1
#define ESIM_BODY_PLANK    2
#define ESIM_BODY_BREAKOUT 3
#define ESIM_BODY_HYBRID   4
#define ESIM_BODY_MERC     5

// Random kickoff for every sim with mask[i] != 0 (mask == NULL: all sims).
ESIM_API int esim_reset(void* env, const uint8_t* mask, void* stream);
// Runs tick_skip ticks with fixed controls [n_sims][n_cars][8]. goal[i] is set to 0 (no goal), 1 (blue scored) or
// 2 (orange scored); a sim with a goal is reset to a new kickoff inside the step.
ESIM_API int esim_step(void* env, const float* controls, int32_t* goal, void* stream);
// Like esim_step, but made for training: also ends episodes on time limits and keeps the last state of an episode.
//   done[i]        0 = running, 1 = goal (terminal), 2 = time limit (truncated)
//   final_out      state at the end of the step, before any reset [n_sims][state_width]
//   state_out      state after matches with done != 0 got a new random kickoff; equal to final_out for the others
//   max_ticks      episode length limit, no_touch_ticks: limit without a ball touch (physics ticks, 0 = off)
// A match that scores stands still for the rest of the step. Resets and written states restart both limits.
ESIM_API int esim_transition(void* env, const float* controls, int32_t* goal, uint8_t* done, float* final_out,
                             float* state_out, int max_ticks, int no_touch_ticks, void* stream);
// Flight of the ball without cars, from the ball in state_in [n_sims][state_width]. Writes pos(3) vel(3) angvel(3) after
// 0, 1, ..., n_steps steps of tick_skip ticks to out [n_sims][n_steps + 1][9]. Stops at a goal. Does not change the sims.
ESIM_API int esim_predict_ball(void* env, const float* state_in, float* out, int n_steps, int tick_skip, void* stream);
// Writes the state of all sims to out [n_sims][state_width].
ESIM_API int esim_export(void* env, float* out, void* stream);
// Sets the car body preset (0..5, default Octane=0) for all cars in env.
ESIM_API int esim_set_body(void* env, int body_id);
// Writes arbitrary states [n_sims][state_width] (same layout as esim_export) into sims where mask[i] != 0 (mask == NULL: all sims).
ESIM_API int esim_set_state(void* env, const float* state_in, const uint8_t* mask, void* stream);
