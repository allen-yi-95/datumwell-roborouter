"""Fetch licensed Menagerie assets at a pinned commit; verify every SHA-256."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import sys
import json
from pathlib import Path
import os
import httpx

HERE = Path(__file__).resolve().parent
manifest = json.loads((HERE / "assets-manifest.json").read_text())
target = Path(os.environ.get("ROBOROUTER_SIM_DATA", Path.home() / ".cache" / "roborouter")).expanduser().resolve()


def install(entry, revision=None, prefix=target):
    name, expected = entry
    path = prefix / name
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
        return
    relative = name.removeprefix("models/").replace(".original.xml", ".xml")
    url = "https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/" + (revision or manifest["commit"]) + "/" + relative
    with httpx.Client(timeout=60, trust_env=False) as client:
        response = client.get(url)
        response.raise_for_status()
    data = response.content
    if hashlib.sha256(data).hexdigest() != expected:
        raise RuntimeError("Asset digest mismatch: " + name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def verify(files, label, revision=None, prefix=target):
    if sys.stderr.isatty():
        print(f"Checking {label} assets ({len(files)} files)…", file=sys.stderr)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for count, _ in enumerate(pool.map(lambda entry: install(entry, revision, prefix), files.items()), 1):
            if sys.stderr.isatty():
                print(f"\r{label}: {count}/{len(files)} files verified", end="", file=sys.stderr, flush=True)
    if sys.stderr.isatty():
        print(file=sys.stderr)


def main():
    verify(manifest["files"], "UR5e")


def install_hardware(folder):
    groups = json.loads((HERE / "hardware-assets.json").read_text())
    verify(groups[folder], folder)
    return target / "models" / folder


def install_replay_panda():
    archive = json.loads((HERE / "panda-replay-assets.json").read_text())
    prefix = target / archive["commit"]
    verify(archive["files"], "Franka Panda", archive["commit"], prefix)
    return prefix / "models/franka_emika_panda"


if __name__ == "__main__":
    main()
