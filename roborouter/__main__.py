import argparse
import json

from .playground.profiles import HARDWARE


def main():
    parser = argparse.ArgumentParser(prog="roborouter")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("assets", help="Download and verify the robot meshes")
    saved = commands.add_parser("infer-saved", help="Send a saved Playground input in a fresh provider session")
    saved.add_argument("file")
    commands.add_parser("replay-wall", help="Re-execute the filmed Franka Panda grasp locally, without a key")
    web = commands.add_parser("playground", help="Launch the local MuJoCo UI")
    web.add_argument("--hardware", choices=list(HARDWARE), default="ur5e", help="Load this scene at startup")
    web.add_argument("--port", type=int, default=8765)
    run = commands.add_parser("run", help="Run the same scene from the terminal")
    run.add_argument("--mode", choices=["script", "poke", "dream-1", "dm05", "wall-oss-1.0"], default="script")
    run.add_argument("--hardware", choices=list(HARDWARE), default="ur5e")
    run.add_argument("--prompt", help="Override the instruction suggested for the selected objects")
    run.add_argument("--turns", type=int, metavar="N", default=1, help="Number of turns to run (positive integer, default: 1)")
    run.add_argument("--layout", type=int, choices=range(1, 11), default=1)
    run.add_argument("--assets", nargs="*", help="Tabletop asset IDs, e.g. lemon can tray")
    commands.add_parser("models", help="List model IDs and hardware profiles")
    infer = commands.add_parser(
        "infer", help="Request one action chunk from a provider"
    )
    infer.add_argument("--model", required=True)
    infer.add_argument("--instruction", required=True)
    infer.add_argument(
        "--observation", required=True, help="Path to an observation JSON file"
    )
    args = parser.parse_args()
    if args.command == "run" and args.turns < 1:
        run.error("--turns must be a positive integer")
    if args.command == "models":
        from .contracts import MODELS

        for model, spec in MODELS.items():
            print(f"{model}  {spec.hardware}  {spec.env}")
        return
    if args.command == "replay-wall":
        from .playground.wall_replay import replay
        result = replay()
        print(json.dumps(result))
        if not result["success"]:
            raise SystemExit(1)
        return
    if args.command == "infer-saved":
        from dataclasses import asdict
        from pathlib import Path
        import os
        from .http_models import dream_request
        from .sdk import RoboRouter

        saved = json.loads(Path(args.file).read_text())
        if saved.get("format") == "dream-native" and saved["model"] == "dream-1":
            key = os.environ.get("DREAM1_API_KEY")
            if not key:
                parser.error("Set DREAM1_API_KEY")
            actions, cleanup = dream_request(key, saved["observation"], native=True)
            result = dict(actions=actions, session_cleanup=cleanup)
        elif saved.get("format") == "sdk":
            result = asdict(RoboRouter().infer(model=saved["model"], instruction=saved["instruction"],
                                               observation=saved["observation"], provider_model=saved.get("provider_model")))
        else:
            parser.error("Unknown saved input format")
        print(json.dumps(result, allow_nan=False))
        return
    if args.command == "infer":
        from dataclasses import asdict
        from pathlib import Path
        from .sdk import RoboRouter

        result = RoboRouter().infer(
            model=args.model,
            instruction=args.instruction,
            observation=json.loads(Path(args.observation).read_text()),
        )
        print(json.dumps(asdict(result), allow_nan=False))
        return
    from .playground.install_assets import main as install

    if args.command == "assets":
        install()
        return
    if args.command == "playground":
        from .playground.web import serve

        serve(args.port, hardware=args.hardware)
    else:
        from .playground.studio import Studio

        from .playground.props import default_instruction

        bench = Studio(args.hardware, args.layout - 1, args.assets)
        try:
            prompt = args.prompt if args.prompt is not None else default_instruction(bench.assets)
            if not prompt and args.mode != "script":
                run.error("Choose a pick object or supply --prompt")
            for _ in range(args.turns):
                bench.step("poke-aurora" if args.mode == "poke" else args.mode, prompt or "Scripted motion", max_turns=args.turns)
                print(
                    json.dumps(
                        {
                            "mode": args.mode,
                            "turn": bench.turn,
                            "placements": bench.placements,
                        }
                    )
                )
        finally:
            bench.close()


if __name__ == "__main__":
    main()
