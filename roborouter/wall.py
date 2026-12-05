"""Franka WALL-X websocket inference, using binary images and MessagePack arrays."""

import base64
import math
import struct

import msgpack
from websockets.sync.client import connect

from .contracts import vector
from .poke import ProviderError


def rpy(q):
    x, y, z, w = (v / math.hypot(*q) for v in q)
    pitch = 2 * (w * y - z * x)
    if abs(pitch) >= 1 - 1e-12:
        return [0, math.copysign(math.pi / 2, pitch), 2 * math.atan2(z, w)]
    return [
        math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
        math.asin(pitch),
        math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
    ]


def xyzw(angles):
    r, p, y = (a / 2 for a in angles)
    cr, cp, cy = map(math.cos, (r, p, y))
    sr, sp, sy = map(math.sin, (r, p, y))
    return [
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    ]


def unpack(payload):
    if not isinstance(payload, bytes):
        raise ValueError("Expected binary WALL frame")

    def keys(obj):
        return {
            (k.decode("ascii") if isinstance(k, bytes) else k): v
            for k, v in obj.items()
        }

    return msgpack.unpackb(
        payload,
        raw=False,
        object_hook=keys,
        max_array_len=1024,
        max_map_len=256,
        max_str_len=65536,
        max_bin_len=262144,
    )


def tensor(value, width):
    if isinstance(value, dict):
        shape = [32] if width == 1 else [32, width]
        dtype = {"<f4": "f", "<f8": "d"}.get(value.get("type"))
        data = value.get("data")
        if (
            value.get("nd") is not True
            or value.get("shape") != shape
            or not dtype
            or not isinstance(data, bytes)
            or len(data) != 32 * width * struct.calcsize("<" + dtype)
        ):
            raise ValueError("Invalid WALL tensor")
        return [
            vector(row, width) for row in struct.iter_unpack("<" + dtype * width, data)
        ]
    if not isinstance(value, list) or len(value) != 32:
        raise ValueError("Expected a 32-step WALL trajectory")
    return [vector([row] if width == 1 else row, width) for row in value]


def decode_wall(reply):
    if (
        reply.get("embodiment") != "franka"
        or reply.get("output_source", "follow") != "follow"
        or reply.get("valid_rows", 32) != 32
        or set(reply["actions"]) != {"right_ee"}
    ):
        raise ValueError("Unexpected WALL action contract")
    arm = reply["actions"]["right_ee"]
    chunks = zip(
        tensor(arm["position"], 3),
        tensor(arm["rotation_rpy"], 3),
        tensor(arm["gripper"], 1),
        strict=True,
    )
    actions = []
    for pos, rot, grip in chunks:
        if not 0 <= grip[0] <= 1:
            raise ValueError("Invalid WALL gripper value")
        actions.append(pos + xyzw(rot) + grip)
    return actions


def wall(key, prompt, state, images, *, opener=connect):
    pose = {"position": state[:3], "rotation_rpy": rpy(state[3:7]), "gripper": state[7]}
    payload = {
        "embodiment": "franka",
        "instruction": prompt,
        "observation": {
            "state": {"right_ee": pose},
            "images": {
                k: base64.b64decode(v[0].split(",", 1)[1], validate=True)
                for k, v in images.items()
            },
        },
    }
    with opener(
        "wss://maas-api.x2robot.com/v1/vla/wallx",
        additional_headers={"Authorization": "Bearer " + key},
        max_size=262144,
        proxy=None,
        open_timeout=10,
        close_timeout=5,
        compression=None,
    ) as ws:
        hello = unpack(ws.recv(timeout=10))
        if not (
            hello.get("model") == "wall-x"
            or (
                "model" not in hello
                and hello.get("action_horizon") == 32
                and type(hello.get("action_dim")) is int
                and hello["action_dim"] > 0
                and "image_transport" in hello
            )
        ):
            raise ValueError("Unexpected WALL handshake")
        ws.send(msgpack.packb(payload, use_bin_type=True))
        reply = unpack(ws.recv(timeout=60))
        if "error" in reply:
            raise ProviderError(502, "wall_rejected")
        return decode_wall(reply)
