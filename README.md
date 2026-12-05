<a href="https://datumwell.io"><img src="assets/datumwell-logo.png" alt="Datumwell" width="174"></a>

# RoboRouter Python SDK

[![Tests](https://github.com/allen-yi-95/roborouter-sdk/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/allen-yi-95/roborouter-sdk/actions/workflows/test.yml)

RoboRouter is [Datumwell](https://datumwell.io)’s open-source Python SDK for robotics inference. Send a task instruction, camera images and robot state to a supported model. The SDK returns predicted actions with their coordinate frame, channel order and units. Requests go directly to the provider using your own API key.

[Quickstart](#use-the-sdk) · [Supported models](#supported-models) · [Local Playground](#run-the-local-playground) · [Changelog](CHANGELOG.md)

## Installation

Requires Python 3.12 or later. Install from the repository to use the examples alongside the SDK.

```sh
git clone https://github.com/allen-yi-95/roborouter-sdk.git
cd roborouter-sdk
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -e .
roborouter models
```

The last command lists the model IDs, hardware profiles and credential names locally. You can also [try the simulator](#run-the-local-playground) before requesting a provider key.

## Use the SDK

Start with a [PokeBot API key](https://api.pokebot.com/). Set it in the same shell and generate a synthetic wrist image and UR5e state for a first request.

```sh
export POKE_API_KEY='your-pokebot-key'
python examples/make_observation.py poke-aurora observation.json
```

If PokeBot lists several models for your account, set `PLATFORM_MODEL` to the provider’s model ID. To check the connection, run **either** of the following examples. Each makes one inference request on your provider account and may incur charges.

**Python**

```python
import json
from pathlib import Path

from roborouter import RoboRouter

observation = json.loads(Path("observation.json").read_text())
prediction = RoboRouter.from_env().infer(
    model="poke-aurora",
    instruction="Hold the current pose.",
    observation=observation,
)
print(prediction.action_spec.channels)
print(prediction.actions[0])
```

**CLI**

```sh
roborouter infer --model poke-aurora \
  --instruction 'Hold the current pose.' \
  --observation observation.json
```

The Poke result contains rows of `x, y, z, qx, qy, qz, qw, gripper`. Inspect `action_spec` for the frame and units. With your own robot, replace the synthetic observation with synchronized camera images and measured state. The SDK returns actions for your application to handle. It does not execute them on hardware or automatically retry inference.

## Supported models

| Model and provider | Hardware profile | Camera inputs (RGB JPEG) | Credential |
| --- | --- | --- | --- |
| [Poke-Aurora](https://api.pokebot.com/) · `poke-aurora` | UR5e · end-effector pose | `wrist` · 640×360 | `POKE_API_KEY` |
| [Dream-1](https://dreamlabs.ai/) · `dream-1` | I²RT YAM · right arm first | `overhead`, `wrist_l`, `wrist_r` · 320×176 | `DREAM1_API_KEY` |
| [DM0.5](https://maas.dexmal.com/) · `dm05` | Dexmal Mirror DOS-W1 · left arm first | `cam_high`, `cam_left_wrist`, `cam_right_wrist` · 448×448 | `DEXMAL_API_KEY` |
| [WALL-OSS-1.0](https://x2robot.com/en/docs/quantax1pro/v1/model-development/wallx-api/api-usage-instruction) · `wall-oss-1.0` | Franka · end-effector pose | `front`, `right_wrist` · 480×360 | `WALLX_API_KEY` |

Generate an example for any model by passing its ID to [make_observation.py](examples/make_observation.py). Images are JPEG data URIs keyed by camera name. Dream-1 also takes both end-effector poses and accepts synchronized frame windows. WALL uses XYZ position, an XYZW quaternion and a normalized gripper value of 0 for open. See the [model contracts](roborouter/contracts.py) for channel order, coordinate frames and units.

## Run the local Playground

The bundled MuJoCo scene pairs a UR5e with a Robotiq 2F-85 gripper. Install the optional dependencies and start the browser UI:

```sh
python -m pip install -e '.[playground]'
roborouter playground
```

Open [the local Playground](http://127.0.0.1:8765). The first launch downloads and verifies pinned MuJoCo Menagerie assets. Later launches reuse the cache. On headless Linux, install Mesa OSMesa and set both `MUJOCO_GL=osmesa` and `PYOPENGL_PLATFORM=osmesa`.

| Mode | What happens when you advance one turn |
| --- | --- |
| **Offline · scripted motion** | The simulator runs a fixed motion locally. No credentials are required. |
| **Poke-Aurora · provider API** | The SDK sends the instruction, wrist image and state to PokeBot, then applies the returned actions in the simulator. Set `POKE_API_KEY` before starting the Playground. |

Switch between wrist and overview cameras or reset to one of ten layouts. To run a single live turn from the terminal:

```sh
roborouter run --mode poke --layout 1 --turns 1 \
  --prompt 'Pick up the red apple and place it on the plate.'
```

<details>
<summary>What was validated in v0.1.0?</summary>

In one live Poke run on layout 1, the model returned 480 actions over 12 turns. The apple moved and finished off the plate. Separately, a synthetic observation sent to each live API returned 48×14 actions for Dream-1, 50×14 for DM0.5 and 32×8 for WALL. Those three adapters are available in Python and the CLI. The bundled scene executes Poke actions.

</details>

## Development

With the Playground extra installed, fetch the simulation assets and run the tests. Provider responses are mocked and the physics tests run locally.

```sh
roborouter assets
python -m unittest discover -s tests -v
```

## License

RoboRouter is licensed under [Apache-2.0](LICENSE). The robot assets retain their [third-party licenses](licenses/). Obtain model access and credentials from each provider.
