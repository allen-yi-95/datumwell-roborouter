"""Generate a synthetic observation to smoke-test a provider without a robot."""

import argparse
import base64
import io
import json
from pathlib import Path

from PIL import Image
from roborouter.contracts import MODELS


def make_observation(model):
    spec = MODELS[model]
    image = Image.new("RGB", spec.size, "#74858a")
    encoded = io.BytesIO()
    image.save(encoded, "JPEG")
    frame = "data:image/jpeg;base64," + base64.b64encode(encoded.getvalue()).decode()
    pose = (
        [-0.13, -0.46, 0.49, 0, 1, 0, 0, 1]
        if model == "poke-aurora"
        else [0.4, 0, 0.3, 0, 0, 0, 1, 0]
    )
    obs = {
        "state": pose if len(spec.channels) == 8 else [0.0] * 14,
        "images": dict.fromkeys(spec.cameras, frame),
    }
    if model == "dream-1":
        obs["eef"] = {
            side: {"position": [0, 0, 0.25], "rotation_6d": [1, 0, 0, 0, 1, 0]}
            for side in ("right", "left")
        }
    return obs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(make_observation(args.model)) + "\n")
