"""The exported bot has to see and do exactly what the agent sees and does in the simulator."""
import importlib.util
import math
import socket
import subprocess
import sys
import threading
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from bathysphere import Env, Starts, export_rlbot
from bathysphere.ppo import ActorCritic
from bathysphere.sim import PAD_POSITIONS


def xyz(v):
    x, y, z = (float(a) for a in v)
    return NS(x=x, y=y, z=z)


def angles(forward, up):
    """Pitch, yaw and roll as RLBot reports them."""
    f, u = np.array(forward, float), np.array(up, float)
    yaw, pitch = math.atan2(f[1], f[0]), math.asin(max(-1.0, min(1.0, f[2])))
    side = np.array((-math.sin(yaw), math.cos(yaw), 0.0))             # up vector at roll 0 is cross(f, side)
    return NS(pitch=pitch, yaw=yaw, roll=math.atan2(u @ side, u @ np.cross(f, side)))


def packet(s, n, pad_order, frame=0):
    """Match n of a State as an RLBot game packet."""
    cars = []
    for c in range(s.boost.shape[1]):
        ground, flip = s.on_ground[n, c] > 0, s.has_flip[n, c] > 0
        cars.append(NS(
            physics=NS(location=xyz(s.car_pos[n, c]), velocity=xyz(s.car_vel[n, c]), angular_velocity=xyz(s.car_ang[n, c]),
                       rotation=angles(s.car_forward[n, c].tolist(), s.car_up[n, c].tolist())),
            air_state="AirState.OnGround" if ground else "AirState.InAir", has_jumped=not ground and c % 2 == 0,
            has_dodged=not ground and not flip, has_double_jumped=False, dodge_timeout=0.5 if flip and not ground else -1.0,
            demolished_timeout=1.5 if s.is_demoed[n, c] > 0 else -1.0, boost=float(s.boost[n, c]), team=int(s.team[n, c])))
    ball = NS(physics=NS(location=xyz(s.ball_pos[n]), velocity=xyz(s.ball_vel[n]), angular_velocity=xyz(s.ball_ang[n])))
    return NS(players=cars, balls=[ball], match_info=NS(frame_num=frame),
              boost_pads=[NS(is_active=bool(s.pads[n, i] > 0)) for i in pad_order])


@pytest.fixture()
def bot_folder(tmp_path):
    torch.manual_seed(5)
    net = ActorCritic(165, 90, (64, 48))
    torch.save({"net": net.state_dict(), "cfg": {"hidden": (64, 48)}}, tmp_path / "c.pt")
    return net, export_rlbot(str(tmp_path / "c.pt"), str(tmp_path / "bot"), name='My "Bot"')


def load_agent(folder):
    spec = importlib.util.spec_from_file_location("exported_agent", f"{folder}/agent.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Agent(folder)


@pytest.mark.parametrize("team", [1, 2, 3])
def test_same_observation_and_action(meshes, bot_folder, team):
    net, folder = bot_folder
    env = Env(meshes, 32, team_size=team, starts=Starts(pool=64, random=1.0))
    obs = env.reset()
    for _ in range(20):
        obs, *_ = env.step(torch.randint(90, (env.n_agents,), device="cuda"))
    env.sim.state[:4, 9 + 18] = 1.0                                # some demolished cars
    obs = env.obs_builder(env.sim.view(), env.prev_action).cpu().numpy()
    want = net.policy(torch.from_numpy(obs)).argmax(-1)
    order = torch.randperm(34, generator=torch.Generator().manual_seed(1)).tolist()
    agent = load_agent(folder)
    agent.set_field(NS(boost_pads=[NS(location=xyz(PAD_POSITIONS[i])) for i in order]))
    for n in range(32):
        p = packet(env.sim.view(), n, order)
        for c in range(2 * team):
            agent.start()
            agent.controls = env.prev_action[n, c].cpu().numpy()
            assert np.abs(agent.observe(p, c) - obs[n * 2 * team + c]).max() < 1e-4
            assert np.array_equal(agent.act(p, c), env.actions.table[want[n * 2 * team + c]].cpu().numpy())


def test_decides_every_tick_skip(meshes, bot_folder):
    env = Env(meshes, 1)
    env.reset()
    agent = load_agent(bot_folder[1])
    agent.set_field(NS(boost_pads=[NS(location=xyz(p)) for p in PAD_POSITIONS]))
    decided = []
    agent.policy = lambda obs: (decided.append(frame), np.zeros(90))[1]
    for frame in [*range(100, 125), 130, 131, 5, 6]:               # skipped frames, and a new match
        agent.act(packet(env.sim.view(), 0, range(34), frame), 0)
    assert decided == [100, 108, 116, 124, 5] or decided == [100, 108, 116, 124, 130, 5]


def test_other_networks_are_refused(tmp_path):
    torch.save({"net": ActorCritic(20, 9, (8,)).state_dict()}, tmp_path / "c.pt")
    with pytest.raises(ValueError, match="not trained with DefaultObs"):
        export_rlbot(str(tmp_path / "c.pt"), str(tmp_path / "bot"))


def test_bot_process_answers_rlbot(meshes, bot_folder):
    """Starts bot.py as RLBot does and plays the server: needs `pip install rlbot`."""
    pytest.importorskip("rlbot")
    from pathlib import Path

    from rlbot import flat
    from rlbot.config import load_player_config

    net, folder = bot_folder
    player = load_player_config(Path(folder) / "bot.toml", 1)
    assert player.variety.name == 'My "Bot"' and player.variety.loadout.car_id == 23
    player.player_id = 7
    env = Env(meshes, 1)
    env.reset()
    fake = packet(env.sim.view(), 0, range(34))

    def vector(v):
        return flat.Vector3(v.x, v.y, v.z)

    def physics(p):
        r = getattr(p, "rotation", NS(pitch=0.0, yaw=0.0, roll=0.0))
        return flat.Physics(vector(p.location), flat.Rotator(r.pitch, r.yaw, r.roll), vector(p.velocity), vector(p.angular_velocity))

    def game(frame, phase):
        cars = [flat.PlayerInfo(physics=physics(c.physics), air_state=flat.AirState.OnGround, team=c.team, boost=c.boost,
                                demolished_timeout=-1.0, dodge_timeout=-1.0) for c in fake.players]
        return flat.GamePacket(players=cars, balls=[flat.BallInfo(physics(fake.balls[0].physics))],
                               boost_pads=[flat.BoostPadState(is_active=p.is_active) for p in fake.boost_pads],
                               match_info=flat.MatchInfo(match_phase=phase, frame_num=frame))

    server = socket.create_server(("127.0.0.1", 0))
    server.settimeout(30)
    import os
    process = subprocess.Popen([sys.executable, "bot.py"], cwd=folder, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               env={**os.environ, "RLBOT_SERVER_PORT": str(server.getsockname()[1]),
                                    "PYTHONPATH": os.pathsep.join(sys.path)})
    killer = threading.Timer(60, process.kill)
    killer.start()
    try:
        link, _ = server.accept()
        link.settimeout(30)

        def send(message):
            data = flat.CorePacket(message).pack()
            link.sendall(len(data).to_bytes(2, "big") + data)

        def receive():
            def read(n):
                data = b""
                while len(data) < n:
                    part = link.recv(n - len(data))
                    assert part, "the bot closed the connection"
                    data += part
                return data
            return flat.InterfacePacket.unpack(read(int.from_bytes(read(2), "big"))).message

        assert receive().agent_id == "bathysphere/my-bot"
        send(flat.MatchConfiguration(player_configurations=[player]))
        send(flat.FieldInfo(boost_pads=[flat.BoostPad(vector(xyz(p))) for p in PAD_POSITIONS]))
        send(flat.ControllableTeamInfo(1, [flat.ControllableInfo(1, 7)]))
        assert isinstance(receive(), flat.InitComplete)

        def answer(frame, phase):
            send(game(frame, phase))
            c = receive()
            assert c.player_index == 1
            c = c.controller_state
            return [float(x) for x in (c.throttle, c.steer, c.pitch, c.yaw, c.roll, c.jump, c.boost, c.handbrake)]

        assert answer(1, flat.MatchPhase.Countdown) == [0.0] * 8
        obs = env.obs_builder(env.sim.view(), env.prev_action).cpu()
        action = int(net.policy(obs[1]).argmax())
        assert answer(2, flat.MatchPhase.Kickoff) == env.actions.table[action].tolist()
        send(flat.DisconnectSignal())
        process.wait(20)
    finally:
        killer.cancel()
        process.kill()
        print(process.stdout.read().decode(errors="replace"))
        server.close()
