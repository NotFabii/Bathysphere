"""Bathysphere: a GPU-native Rocket League simulator with a PPO learner that never leaves the GPU."""
from .sim import Sim, State
from .env import Env, DefaultObs, DefaultReward, LookupTableAction
from .ppo import PPO, PPOConfig

__version__ = "0.1.0"
