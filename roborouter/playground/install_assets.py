"""Fetch licensed Menagerie assets at a pinned commit; verify every SHA-256."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import os
import httpx

HERE = Path(__file__).resolve().parent
manifest = json.loads((HERE / "assets-manifest.json").read_text())
target = Path(os.environ.get("ROBOROUTER_SIM_DATA", Path.home() / ".cache" / "roborouter")).expanduser().resolve()


def install(entry):
    name, expected = entry
    path = target / name
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
        return
    relative = name.removeprefix("models/").replace(".original.xml", ".xml")
    url = "https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/" + manifest["commit"] + "/" + relative
    with httpx.Client(timeout=60, trust_env=False) as client:
        response = client.get(url)
        response.raise_for_status()
    data = response.content
    if hashlib.sha256(data).hexdigest() != expected:
        raise RuntimeError("Asset digest mismatch: " + name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def main():
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(install, manifest["files"].items()))
    print("Verified", len(manifest["files"]), "licensed assets at", manifest["commit"])


def install_hardware(folder):
    """Install just the selected arm, using the same pinned Menagerie revision."""
    groups = json.loads((HERE / "hardware-assets.json").read_text())
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(install, groups[folder].items()))
    return target / "models" / folder


if __name__ == "__main__":
    main()
