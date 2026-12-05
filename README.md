# RoboRouter

<a href="https://datumwell.io"><img src="assets/datumwell-logo.png" alt="Datumwell" width="174"></a>

RoboRouter is an open-source Python client for robotics inference APIs, built and maintained by [Datumwell](https://datumwell.io). Bring a provider key, send an instruction and a camera observation, and get an action chunk with its coordinate frame, channel order and units. Calls go directly from your machine to the selected provider.

| Model ID | Hardware profile | Required cameras | API key |
| --- | --- | --- | --- |
| `poke-aurora` | UR5e · end-effector pose | wrist, 640×360 | `PLATFORM_API_KEY` |
| `dream-1` | I²RT YAM · right arm first | overhead, wrist_l, wrist_r, 320×176 | `DREAM1_API_KEY` |
| `dm05` | Dexmal Mirror DOS-W1 · left arm first | cam_high, cam_left_wrist, cam_right_wrist, 448×448 | `DEXMAL_API_KEY` |
| `wall-oss-1.0` | Franka · end-effector pose | front, right_wrist, 480×360 | `WALLX_API_KEY` |

## Use the SDK

Clone this repository and install from its root with Python 3.12 or later:

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -e .
roborouter models
```

Get credentials from your selected provider and set the environment variable in the table. A request for one model needs only that provider's key. [PokeBot](https://api.pokebot.com/) · [DreamLabs](https://dreamlabs.ai/) · [Dexmal MaaS](https://maas.dexmal.com/) · [WALL API](https://x2robot.com/en/docs/quantax1pro/v1/model-development/wallx-api/api-usage-instruction)

For a first protocol check, generate synthetic images and state locally. The following inference command makes one real request using your provider account and prints JSON. Provider usage fees may apply.

```sh
python examples/make_observation.py dm05 observation.json
roborouter infer --model dm05 --instruction 'Hold the current pose.' --observation observation.json
```

The same request from Python:

```python
import json
from pathlib import Path
from roborouter import RoboRouter

result = RoboRouter.from_env().infer(
    model="dm05",
    instruction="Hold the current pose.",
    observation=json.loads(Path("observation.json").read_text()),
)
print(result.action_spec.channels)
print(result.actions[0])
```

Replace the generated state and images with your own observations. Images are RGB JPEG data URIs keyed by the camera names above. Dream-1 additionally needs both end-effector poses and accepts synchronized frame windows. WALL accepts XYZ and an XYZW quaternion, and its normalized gripper value uses 0 for open. Inspect `action_spec` before consuming any actions. The SDK returns predictions; it does not operate a physical robot. Inference requests are never automatically retried.

## Run the local Playground

```sh
python -m pip install -e '.[playground]'
roborouter playground
```

Open http://127.0.0.1:8765. The first launch fetches pinned MuJoCo Menagerie assets and verifies their hashes. Subsequent launches use the cache. Choose **Offline · scripted motion** to advance a real MuJoCo scene without a key, switch between overview and wrist cameras, or reset one of ten tabletop layouts. On headless Linux, install Mesa OSMesa and set `MUJOCO_GL=osmesa` and `PYOPENGL_PLATFORM=osmesa`.

The interactive scene has a UR5e and Robotiq 2F-85. To try a model in it, set your Poke key before starting the app and select **Poke-Aurora · provider API**. Set `PLATFORM_MODEL` if the provider lists more than one model for your account. Each click requests one turn. The CLI can run the same loop:

```sh
roborouter run --mode poke --layout 1 --turns 12 --prompt 'Pick up the red apple and place it on the plate.'
```

**Validation for v0.1.0.** In one real Poke run on layout 1, the model returned 480 actions over 12 turns. The apple moved but did not finish on the plate. A single run does not establish a success rate. Separately, a synthetic observation sent to each live API returned 48×14 actions for Dream-1, 50×14 for DM0.5, and 32×8 for WALL. Those adapters are available through the SDK and CLI. The bundled tabletop executes Poke actions only.

## Development and licenses

Run `roborouter assets` then `python -m unittest discover -s tests -v` in an environment with the Playground extra. Tests use local physics and controlled provider responses without provider keys.

RoboRouter code is distributed under Apache-2.0. Third-party robot assets retain their own licenses under `licenses/`. Model weights, API keys, and provider access are obtained separately.
