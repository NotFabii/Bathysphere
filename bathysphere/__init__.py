"""Bathysphere: a GPU Rocket League simulator (RocketSim-faithful) with a minimal PPO learner."""
from .sim import Sim, State
from .env import Env, DefaultObs, DefaultReward, LookupTableAction
from .ppo import PPO, PPOConfig

__version__ = "0.1.0"
