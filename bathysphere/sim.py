"""Python binding of the Bathysphere GPU simulator (ctypes, zero-copy torch tensors on the GPU)."""
from __future__ import annotations

import ctypes
import os
import sys
from dataclasses import dataclass

import torch

BALL_W = 9
CAR_W = 22
PADS_W = 34
CTL_W = 8
N_PADS = 34

BODY_OCTANE = 0
BODY_DOMINUS = 1
BODY_PLANK = 2
BODY_BREAKOUT = 3
BODY_HYBRID = 4
BODY_MERC = 5

BODIES: dict[str, int] = {
    "octane": BODY_OCTANE,
    "dominus": BODY_DOMINUS,
    "plank": BODY_PLANK,
    "breakout": BODY_BREAKOUT,
    "hybrid": BODY_HYBRID,
    "merc": BODY_MERC,
}

# Boost pad positions in the order the simulator reports them (Unreal units). Big pads first.
PAD_POSITIONS = torch.tensor([
    (-3584, 0, 73), (3584, 0, 73), (-3072, 4096, 73), (3072, 4096, 73), (-3072, -4096, 73), (3072, -4096, 73),
    (0, -4240, 70), (-1792, -4184, 70), (1792, -4184, 70), (-940, -3308, 70), (940, -3308, 70),
    (0, -2816, 70), (-3584, -2484, 70), (3584, -2484, 70), (-1788, -2302, 70), (1788, -2302, 70),
    (-2048, -1036, 70), (0, -1024, 70), (2048, -1036, 70), (-1024, 0, 70), (1024, 0, 70),
    (-2048, 1036, 70), (0, 1024, 70), (2048, 1036, 70), (-1788, 2302, 70), (1788, 2302, 70),
    (-3584, 2484, 70), (3584, 2484, 70), (0, 2816, 70), (-940, 3308, 70), (940, 3308, 70),
    (-1792, 4184, 70), (1792, 4184, 70), (0, 4240, 70)], dtype=torch.float32)


def _load_library() -> ctypes.CDLL:
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib")
    name = "bathysphere_sim.dll" if sys.platform == "win32" else "libbathysphere_sim.so"
    path = os.path.join(here, name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found - build the simulator first (build.ps1 / build.sh)")
    lib = ctypes.CDLL(path)
    vp, i32, u32 = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32
    lib.bsim_last_error.restype = ctypes.c_char_p
    lib.bsim_version.restype = i32
    lib.bsim_arena_load.argtypes = [ctypes.c_char_p]
    lib.bsim_arena_load.restype = vp
    lib.bsim_arena_free.argtypes = [vp]
    lib.bsim_create.argtypes = [vp, i32, i32, i32, u32]
    lib.bsim_create.restype = vp
    lib.bsim_free.argtypes = [vp]
    lib.bsim_state_width.argtypes = [i32]
    lib.bsim_state_width.restype = i32
    for fn in (lib.bsim_reset, lib.bsim_step, lib.bsim_export):
        fn.restype = i32
    lib.bsim_reset.argtypes = [vp, vp, vp]
    lib.bsim_step.argtypes = [vp, vp, vp, vp]
    lib.bsim_export.argtypes = [vp, vp, vp]
    if hasattr(lib, "bsim_set_body"):
        lib.bsim_set_body.argtypes = [vp, i32]
        lib.bsim_set_body.restype = i32
    if hasattr(lib, "bsim_set_state"):
        lib.bsim_set_state.argtypes = [vp, vp, vp, vp]
        lib.bsim_set_state.restype = i32
    return lib


_lib: ctypes.CDLL | None = None
_arenas: dict[str, int] = {}


def _get_lib() -> ctypes.CDLL:
    global _lib
    if _lib is None:
        _lib = _load_library()
    return _lib


def _check(ok: bool):
    if not ok:
        raise RuntimeError("bathysphere_sim: " + _get_lib().bsim_last_error().decode(errors="replace"))


def _arena(mesh_dir: str) -> int:
    """The arena (collision meshes on the GPU) is loaded once per process and shared by all Sim objects."""
    key = os.path.abspath(mesh_dir)
    if key not in _arenas:
        h = _get_lib().bsim_arena_load(key.encode())
        _check(h is not None)
        _arenas[key] = h
    return _arenas[key]


def _resolve_body(body: int | str) -> int:
    if isinstance(body, str):
        key = body.strip().lower()
        if key not in BODIES:
            raise ValueError(f"Unknown body preset {body!r}; expected one of {list(BODIES)}")
        return BODIES[key]
    if not (0 <= int(body) < len(BODIES)):
        raise ValueError(f"body id must be in 0..{len(BODIES) - 1}, got {body}")
    return int(body)


@dataclass
class State:
    """Views into the exported state tensor (Unreal units, seconds, radians). Shapes: [n_sims, ...]."""
    ball_pos: torch.Tensor      # [N, 3]
    ball_vel: torch.Tensor      # [N, 3]
    ball_ang: torch.Tensor      # [N, 3]
    car_pos: torch.Tensor       # [N, C, 3]
    car_vel: torch.Tensor       # [N, C, 3]
    car_ang: torch.Tensor       # [N, C, 3]
    car_forward: torch.Tensor   # [N, C, 3]
    car_up: torch.Tensor        # [N, C, 3]
    boost: torch.Tensor         # [N, C] 0..100
    on_ground: torch.Tensor     # [N, C] 0/1
    has_flip: torch.Tensor      # [N, C] 0/1 (flip or second jump available)
    is_demoed: torch.Tensor     # [N, C] 0/1
    team: torch.Tensor          # [N, C] 0 = blue, 1 = orange
    touched: torch.Tensor       # [N, C] 0/1, touched the ball during the last step
    supersonic: torch.Tensor    # [N, C] 0/1
    pads: torch.Tensor          # [N, 34] 1 = available


class Sim:
    """A batch of independent Soccar matches on the GPU (all 6 Psyonix hitbox presets supported).

    n_cars: 2 (1v1), 4 (2v2) or 6 (3v3). Cars [0, n_cars/2) are blue, the rest orange.
    body: 'octane' (default), 'dominus', 'plank', 'breakout', 'hybrid', or 'merc' (or int 0..5).
    One step = tick_skip physics ticks (120 Hz) with fixed controls.
    Controls per car: throttle, steer, pitch, yaw, roll, jump, boost, handbrake (jump/boost/handbrake > 0.5 = pressed).
    """

    def __init__(self, mesh_dir: str, n_sims: int, n_cars: int = 2, tick_skip: int = 8, seed: int = 0,
                 device: str | torch.device = "cuda", body: int | str = "octane"):
        self.lib = _get_lib()
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("Sim runs on CUDA only")
        with torch.cuda.device(self.device):
            self.handle = self.lib.bsim_create(_arena(mesh_dir), n_sims, n_cars, tick_skip, seed & 0xFFFFFFFF)
        _check(self.handle is not None)
        self.n_sims, self.n_cars, self.tick_skip = n_sims, n_cars, tick_skip
        self.body_id = _resolve_body(body)
        if self.body_id != BODY_OCTANE:
            self.set_body(self.body_id)
        self.width = self.lib.bsim_state_width(n_cars)
        self.state = torch.zeros(n_sims, self.width, device=self.device)
        self.goal = torch.zeros(n_sims, dtype=torch.int32, device=self.device)
        self.controls = torch.zeros(n_sims, n_cars, CTL_W, device=self.device)
        self._mask = torch.zeros(n_sims, dtype=torch.uint8, device=self.device)
        self._state_view = self._build_view()
        self.export()

    def _stream(self):
        return ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)

    def _build_view(self) -> State:
        s, n, c = self.state, self.n_sims, self.n_cars
        cars = s[:, BALL_W:BALL_W + c * CAR_W].view(n, c, CAR_W)
        return State(
            ball_pos=s[:, 0:3], ball_vel=s[:, 3:6], ball_ang=s[:, 6:9],
            car_pos=cars[..., 0:3], car_vel=cars[..., 3:6], car_ang=cars[..., 6:9],
            car_forward=cars[..., 9:12], car_up=cars[..., 12:15],
            boost=cars[..., 15], on_ground=cars[..., 16], has_flip=cars[..., 17], is_demoed=cars[..., 18],
            team=cars[..., 19], touched=cars[..., 20], supersonic=cars[..., 21],
            pads=s[:, BALL_W + c * CAR_W:])

    def set_body(self, body: int | str) -> None:
        """Select one of the 6 official Psyonix car hitbox presets."""
        bid = _resolve_body(body)
        _check(self.lib.bsim_set_body(self.handle, bid) == 0)
        self.body_id = bid

    def reset(self, mask: torch.Tensor | None = None) -> State:
        """New random kickoff for all sims (mask=None) or for the sims where mask is True."""
        ptr = None
        if mask is not None:
            self._mask.copy_(mask.to(torch.uint8))
            ptr = ctypes.c_void_p(self._mask.data_ptr())
        _check(self.lib.bsim_reset(self.handle, ptr, self._stream()) == 0)
        return self.export()

    def set_state(self, state: torch.Tensor, mask: torch.Tensor | None = None) -> State:
        """Write arbitrary states [n_sims, width] (same layout as self.state) into masked sims (or all if mask=None)."""
        src = state.to(device=self.device, dtype=torch.float32).contiguous()
        if src.shape != (self.n_sims, self.width):
            raise ValueError(f"Expected state shape {(self.n_sims, self.width)}, got {tuple(src.shape)}")
        ptr = None
        if mask is not None:
            self._mask.copy_(mask.to(torch.uint8))
            ptr = ctypes.c_void_p(self._mask.data_ptr())
        _check(self.lib.bsim_set_state(self.handle, ctypes.c_void_p(src.data_ptr()), ptr, self._stream()) == 0)
        return self.export()

    def step(self, controls: torch.Tensor) -> torch.Tensor:
        """controls: [n_sims, n_cars, 8]. Returns goal [n_sims] (0 none, 1 blue scored, 2 orange scored).
        A sim with a goal already starts the next kickoff."""
        self.controls.copy_(controls)   # fixed buffer: the CUDA graph inside the library keeps its address
        _check(self.lib.bsim_step(self.handle, ctypes.c_void_p(self.controls.data_ptr()),
                                  ctypes.c_void_p(self.goal.data_ptr()), self._stream()) == 0)
        return self.goal

    def export(self) -> State:
        _check(self.lib.bsim_export(self.handle, ctypes.c_void_p(self.state.data_ptr()), self._stream()) == 0)
        return self._state_view

    def view(self) -> State:
        return self._state_view

    def close(self):
        if getattr(self, "handle", None):
            self.lib.bsim_free(self.handle)
            self.handle = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
