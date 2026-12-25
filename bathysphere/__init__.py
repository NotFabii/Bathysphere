"""Bathysphere: a GPU-native Rocket League simulator with a PPO learner that never leaves the GPU."""
from .sim import Sim, State
from .starts import SITUATIONS, Situation, Starts
from .env import Env, DefaultObs, DefaultReward, LookupTableAction
from .ppo import PPO, PPOConfig
from .opponents import OpponentPool, elo, play
from .distributed import Distributed, init_distributed
from .log import TrainLog
from .rlbot_export import export_rlbot
from .tune import find_sims

__version__ = "2.0.0"
