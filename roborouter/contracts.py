"""Provider-specific observation and action conventions for the common API."""

import base64
from dataclasses import dataclass
import io
import math

from PIL import Image


@dataclass(frozen=True)
class Spec:
    env: str
    hardware: str
    cameras: tuple[str, ...]
    size: tuple[int, int]
    channels: tuple[str, ...]
    frame: str
    units: tuple[str, ...]
    dt_s: float | None


POSE = ("x", "y", "z", "qx", "qy", "qz", "qw", "gripper")
POSE_UNITS = ("m", "m", "m", "1", "1", "1", "1", "normalized")


def joints(first, second):
    return tuple(
        ch
        for arm in (first, second)
        for ch in [*(f"{arm}_joint_{i}" for i in range(1, 7)), f"{arm}_gripper"]
    )


MODELS = {
    "poke-aurora": Spec(
        "PLATFORM_API_KEY",
        "UR5e",
        ("wrist",),
        (640, 360),
        POSE,
        "pokebot_task",
        POSE_UNITS,
        1 / 30,
    ),
    "dream-1": Spec(
        "DREAM1_API_KEY",
        "I²RT YAM",
        ("overhead", "wrist_l", "wrist_r"),
        (320, 176),
        joints("right", "left"),
        "per_arm_base",
        (("rad",) * 6 + ("normalized",)) * 2,
        1 / 30,
    ),
    "dm05": Spec(
        "DEXMAL_API_KEY",
        "Mirror DOS-W1",
        ("cam_high", "cam_left_wrist", "cam_right_wrist"),
        (448, 448),
        joints("left", "right"),
        "dexos_mirror_joint",
        ("native",) * 14,
        None,
    ),
    "wall-oss-1.0": Spec(
        "WALLX_API_KEY",
        "Franka",
        ("front", "right_wrist"),
        (480, 360),
        POSE,
        "robot_base",
        POSE_UNITS,
        1 / 15,
    ),
}


def vector(value, width):
    if (
        not isinstance(value, (tuple, list))
        or len(value) != width
        or not all(type(v) in (int, float) and math.isfinite(v) for v in value)
    ):
        raise ValueError(f"Expected {width} finite numbers")
    return list(value)


def jpeg_bytes(frame, size):
    prefix = "data:image/jpeg;base64,"
    if (
        not isinstance(frame, str)
        or not frame.startswith(prefix)
        or len(frame) > 400_000
    ):
        raise ValueError("Expected a JPEG data URI of up to 300 KB")
    raw = base64.b64decode(frame[len(prefix) :], validate=True)
    with Image.open(io.BytesIO(raw)) as im:
        if im.format != "JPEG" or im.mode != "RGB" or im.size != size:
            raise ValueError(f"Expected RGB JPEG at {size}")
        im.load()
    return raw


def validate(model, prompt, obs):
    spec = MODELS[model]
    if not isinstance(prompt, str) or not 0 < len(prompt.strip()) <= 4096:
        raise ValueError("Provide an instruction (1–4096 characters)")
    if (
        not isinstance(obs, dict)
        or not isinstance(obs.get("images"), dict)
        or set(obs["images"]) != set(spec.cameras)
    ):
        raise ValueError(f"{model} requires images for {', '.join(spec.cameras)}")
    state = vector(obs.get("state"), len(spec.channels))
    if spec.channels == POSE:
        if abs(math.hypot(*state[3:7]) - 1) >= 0.02 or not 0 <= state[7] <= 1:
            raise ValueError("Expected a unit quaternion and a normalized gripper")
    windows = {}
    for role, data in obs["images"].items():
        frames = data if isinstance(data, list) else [data]
        if not 1 <= len(frames) <= (9 if model == "dream-1" else 1):
            raise ValueError("Unexpected number of frames")
        for frame in frames:
            jpeg_bytes(frame, spec.size)
        windows[role] = frames
    if len({len(frames) for frames in windows.values()}) != 1:
        raise ValueError("Camera windows must have equal length")
    if model == "dream-1":
        if not all(0 <= state[i] <= 1 for i in (6, 13)):
            raise ValueError("YAM grippers must be normalized")
        for side in ("right", "left"):
            arm = obs.get("eef", {}).get(side, {})
            vector(arm.get("position"), 3)
            rot = vector(arm.get("rotation_6d"), 6)
            if (
                abs(math.hypot(*rot[:3]) - 1) >= 0.02
                or abs(math.hypot(*rot[3:]) - 1) >= 0.02
                or abs(sum(a * b for a, b in zip(rot[:3], rot[3:]))) >= 0.02
            ):
                raise ValueError("Expected orthonormal rotation columns")
    return state, windows
