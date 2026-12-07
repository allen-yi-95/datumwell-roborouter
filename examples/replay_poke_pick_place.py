"""Replay the 400 recorded Poke-Aurora targets from the filmed UR5e run."""
import gzip
import json
from pathlib import Path

from roborouter.playground.install_assets import main as install_assets
from roborouter.playground.simulation import Simulation


def main():
    install_assets()
    sim = Simulation(render=False)
    try:
        with gzip.open(Path(__file__).with_name("poke_pick_place_actions.json.gz"), "rt") as stream:
            actions = json.load(stream)
        peak = sim.d.xpos[sim.block, 2]
        for action in actions:
            sim.action(action)
            peak = max(peak, sim.d.xpos[sim.block, 2])
        for _ in range(600):
            sim._step()
        success = bool(peak > .08 and sim.success() and sim.state()[7] > .6)
        print(json.dumps(dict(steps=len(actions), max_height_m=peak, success=success)))
        return 0 if success else 1
    finally:
        sim.close()


if __name__ == "__main__":
    raise SystemExit(main())
