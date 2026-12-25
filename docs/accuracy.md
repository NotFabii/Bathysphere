# Accuracy

The reference is the game itself. 306 short scenes were recorded in Rocket League at 120 Hz through RLBot v5, in private
offline matches with two scripted cars. To compare, the simulator gets the first tick of a recording and after that only
the recorded controls. Everything that follows is its own prediction.

## Result

Distance between simulator and game for the worst of ball and both cars, in Unreal units. A car is about 118 uu long. Each
cell shows the median and, after the slash, the value that 90% of the recordings stay below.

After 1 second:

| Scenes | Recordings | Bathysphere | v2.0.0 | RocketSim 2.2.1 |
|---|---:|---:|---:|---:|
| Driving, jumps, flips, landing | 34 | 0.08 / 0.3 | 0.19 / 3.0 | 3.33 / 6.6 |
| Car and ball | 32 | 0.29 / 1.7 | 0.33 / 42.6 | 1.13 / 41.0 |
| Ball alone | 19 | 0.65 / 9.6 | 0.65 / 9.6 | 0.65 / 9.6 |
| Car on its roof | 22 | 1.00 / 6.3 | 21.05 / 99.0 | 21.01 / 99.0 |
| Cars hitting cars | 95 | 0.32 / 55.3 | 4.93 / 260.2 | 22.28 / 283.1 |
| Random controls | 8 | 0.30 / 0.8 | 4.23 / 8.9 | 15.55 / 20.9 |
| The five other bodies | 96 | 0.10 / 1.1 | 0.36 / 4.4 | not measured |

Recordings shorter than a second count with their last tick.

Please keep in mind:

- The rules below were found with these same recordings, so scenes outside of them can be worse. The five other bodies
  were recorded after all rules but the last one had been settled.
- Contacts multiply small differences. In 74% of the recordings the simulator stays within 2 uu until the end, which
  is 0.3 to 4 seconds away. In the others it drifts away after some contact.

## What was measured

Bathysphere follows the game in these points, where RocketSim, version 2.0.0 or both did something else:

- **Order of a tick:** jump, flip, air control and the sticking force use the wheel contacts of the previous tick. The wheels
  are updated after that.
- **Boost in the air** accelerates like boost on the ground (991.7 uu/s²). Holding it also counts as full throttle, which
  adds 66.7 uu/s².
- **Flips:** yaw, roll and damping stay active during a flip, only pitch is locked.
- **Wheels:** the engine and brakes see the velocity before the suspension pushes, sideways grip the one after it. A ball or
  car under a wheel counts as standing still for grip.
- **Suspension:** front and back forces add up to 90 and are split so that their torques cancel. This one rule fits all six
  bodies.
- **Contact points** between a car and the arena or another car are kept for the next tick. A car lying on its roof rests on
  several corners instead of one.
- **Auto-flip** (jumping from the roof) sets the spin to its maximum at once.
- **Bumps** depend on where the other car is: it has to be more than 40 uu ahead of the attacker's centre, further if it is
  above or below. Where the bodies touch does not matter. The same pair cannot bump again for 30 ticks.
- **Ball bounces** have no minimum speed.

## Known differences

- Which corner touches first when a car lands on its roof or almost level is sometimes different.
- A few bumps at the edge of the rule above go the other way: 11 of 157 contacts.
- A car placed at supersonic speed right in front of another one demolishes it here and bumps it in the game.
- The ball in a corner can drift apart by about 10 uu within a second.
- Not compared with the game: demolition respawns, boost pads, and more than two cars.

## Test

`tests/test_accuracy.py` replays all recordings on your GPU and fails if the simulator leaves the game earlier than it does
today. The recordings are in `tests/data/real_game.npz`: start state, controls of every tick, and positions every 10 ticks.

`tools/parity` compares the physics core with RocketSim instead. Differences are expected there.
