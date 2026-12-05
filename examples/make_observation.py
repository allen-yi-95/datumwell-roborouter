"""Generate a synthetic observation to smoke-test a provider without a robot."""
import argparse
import json
from pathlib import Path

from roborouter.contracts import MODELS
from roborouter.observations import make_observation


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(make_observation(args.model)) + "\n")
