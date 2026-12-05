import json
import math
import struct
import unittest
from unittest.mock import patch
import httpx
import msgpack

from examples.make_observation import make_observation
from roborouter import RoboRouter
from roborouter.contracts import MODELS, validate
from roborouter.http_models import decode_dream, dream, dm05
from roborouter.wall import decode_wall, rpy, wall, xyzw


class AdapterTests(unittest.TestCase):
    def test_dream_wire_and_cleanup(self):
        obs = make_observation("dream-1")
        state, images = validate("dream-1", "hold", obs)
        calls = []

        def provider(req):
            calls.append(req.url.path)
            self.assertEqual(req.url.host, "api.dreamlabs.ai")
            self.assertEqual(req.headers["Authorization"], "Bearer test")
            body = json.loads(req.content)
            if req.url.path.endswith("end_session"):
                self.assertEqual(body["session_id"], "sample")
                return httpx.Response(200, json={"status": {"code": "DA-0000"}})
            self.assertEqual(
                body["observation"]["state.right_eef_rot6"], [1, 0, 0, 0, 1, 0]
            )
            self.assertEqual(len(body["observation"]["video.overhead"]), 1)
            return httpx.Response(
                200,
                json={
                    "session_id": "sample",
                    "status": {"code": "DA-0001"},
                    "actions": {"q_r_chunk": [[1] * 7], "q_l_chunk": [[0] * 7]},
                },
            )

        values, cleanup = dream(
            "test",
            "hold",
            state,
            images,
            obs["eef"],
            transport=httpx.MockTransport(provider),
        )
        self.assertEqual(values, [[1] * 7 + [0] * 7])
        self.assertEqual(cleanup, "closed")
        self.assertEqual(calls, ["/v1/get_action", "/v1/end_session"])

    def test_dream_named_actions_and_invalid_horizon(self):
        parts = {
            "action.right_arm": [[1] * 6],
            "action.left_arm": [[2] * 6],
            "action.right_gripper": [0.8],
            "action.left_grip": [[0.5]],
        }
        self.assertEqual(
            decode_dream({"per_key": parts}), [[1] * 6 + [0.8] + [2] * 6 + [0.5]]
        )
        parts["action.left_arm"] *= 2
        with self.assertRaises(ValueError):
            decode_dream({"per_key": parts})

    def test_dm05_order_and_envelope(self):
        obs = make_observation("dm05")
        state, images = validate("dm05", "hold", obs)

        def provider(req):
            self.assertEqual(req.url.host, "maas.dexmal.com")
            self.assertEqual(req.headers["X-API-Key"], "test")
            body = json.loads(req.content)
            self.assertEqual(body["images"], obs["images"])
            self.assertEqual(body["robot_id"], "mirror")
            return httpx.Response(
                200, json={"code": 2000, "data": {"actions": [list(range(14))]}}
            )

        self.assertEqual(MODELS["dm05"].channels[0], "left_joint_1")
        self.assertEqual(
            dm05(
                "test", "hold", state, images, transport=httpx.MockTransport(provider)
            ),
            [list(range(14))],
        )

    def test_wall_handshake_payload_and_numpy_actions(self):
        obs = make_observation("wall-oss-1.0")
        state, images = validate("wall-oss-1.0", "hold", obs)
        packed = {
            b"nd": True,
            b"type": "<f4",
            b"shape": [32, 3],
            b"data": struct.pack("<96f", *([0.25] * 96)),
        }
        self_test = self

        class Socket:
            sent = False

            def recv(self, timeout):
                reply = (
                    {"model": "wall-x"}
                    if not self.sent
                    else {
                        "embodiment": "franka",
                        "actions": {
                            "right_ee": {
                                "position": packed,
                                "rotation_rpy": [[0] * 3] * 32,
                                "gripper": [1.0] * 32,
                            }
                        },
                    }
                )
                return msgpack.packb(reply, use_bin_type=True)

            def send(self, payload):
                body = msgpack.unpackb(payload, raw=False)
                self_test.assertTrue(
                    body["observation"]["images"]["front"].startswith(b"\xff\xd8")
                )
                self_test.assertEqual(
                    body["observation"]["state"]["right_ee"]["rotation_rpy"], [0, 0, 0]
                )
                self.sent = True

            def __enter__(self):
                return self

            def __exit__(self, *_):
                pass

        def opener(url, **kw):
            self.assertEqual(url, "wss://maas-api.x2robot.com/v1/vla/wallx")
            self.assertEqual(kw["additional_headers"]["Authorization"], "Bearer test")
            return Socket()

        actions = wall("test", "hold", state, images, opener=opener)
        self.assertEqual(actions, [[0.25] * 3 + [0, 0, 0, 1, 1]] * 32)
        for pitch in [-math.pi / 2, 0.3, math.pi / 2]:
            q = xyzw([0.1, pitch, -0.3])
            restored = xyzw(rpy(q))
            self.assertAlmostEqual(abs(sum(a * b for a, b in zip(q, restored))), 1)
        with self.assertRaises(ValueError):
            decode_wall({"embodiment": "franka", "valid_rows": 1})

    def test_poke_uses_provider_specific_key(self):
        observation = make_observation("poke-aurora")
        client = RoboRouter.from_env()
        with patch.dict("os.environ", clear=True), self.assertRaisesRegex(ValueError, "Set POKE_API_KEY"):
            client.infer(model="poke-aurora", instruction="hold", observation=observation)
        with patch.dict("os.environ", {"POKE_API_KEY": "fixture"}, clear=True), patch("roborouter.sdk.PokeSession") as session:
            session.return_value.__enter__.return_value.infer.return_value = [observation["state"]]
            result = client.infer(model="poke-aurora", instruction="hold", observation=observation)
            session.assert_called_once_with("fixture", None)
            self.assertEqual(result.actions, [observation["state"]])

    def test_common_entry_rejects_mismatched_cameras_before_network(self):
        with patch.dict("os.environ", clear=True):
            with self.assertRaisesRegex(ValueError, "requires images"):
                RoboRouter().infer(
                    model="rr/dream-1",
                    instruction="hold",
                    observation=make_observation("dm05"),
                )
            with self.assertRaisesRegex(ValueError, "DEXMAL_API_KEY"):
                RoboRouter().infer(
                    model="dm05",
                    instruction="hold",
                    observation=make_observation("dm05"),
                )
