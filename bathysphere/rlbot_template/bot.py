"""RLBot v5 bot with an agent trained in Bathysphere (https://github.com/NotFabii/Bathysphere)."""
import os

from agent import Agent
from rlbot.flat import ControllerState, GamePacket, MatchPhase
from rlbot.managers import Bot

HERE = os.path.dirname(os.path.abspath(__file__))


class BathysphereBot(Bot):
    def initialize(self):
        self.agent = Agent(HERE)
        self.agent.set_field(self.field_info)

    def get_output(self, packet: GamePacket) -> ControllerState:
        if packet.match_info.match_phase not in (MatchPhase.Kickoff, MatchPhase.Active) or not packet.balls:
            self.agent.start()
            return ControllerState()
        throttle, steer, pitch, yaw, roll, jump, boost, handbrake = self.agent.act(packet, self.index).tolist()
        return ControllerState(throttle=throttle, steer=steer, pitch=pitch, yaw=yaw, roll=roll, jump=jump > 0.5,
                               boost=boost > 0.5, handbrake=handbrake > 0.5)


if __name__ == "__main__":
    import json
    with open(os.path.join(HERE, "agent.json"), encoding="utf-8") as f:
        BathysphereBot(json.load(f)["agent_id"]).run(wants_match_communications=False, wants_ball_predictions=False)
