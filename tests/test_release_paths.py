import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import httpx
import numpy as np

from roborouter.__main__ import main
from roborouter.contracts import MODELS
from roborouter.playground.props import default_instruction
from roborouter.playground.studio import Studio
from roborouter.playground.transfer import Transfer
from roborouter.playground.wall_replay import replay
from roborouter.poke import PokeProvider, ProviderError
from roborouter.sdk import Prediction


class ReleaseTests(unittest.TestCase):
    def test_filmed_panda_replay(self):
        result = replay()
        self.assertEqual(result["steps"], 64)
        self.assertGreater(result["peak_lift_m"], .10)
        self.assertGreater(result["bilateral_hold_s"], 1.)
        self.assertTrue(result["success"])

    def test_fr3_contract_and_saved_input(self):
        with patch("roborouter.playground.install_assets.main", side_effect=AssertionError("unexpected UR5e assets")):
            studio = Studio("fr3", assets=["block"])
        self.addCleanup(studio.close)
        model = "wall-oss-1.0"
        transfer = Transfer(studio.scene, "fr3", model)
        observation = transfer.observation()
        np.testing.assert_allclose(observation["state"][:3], studio.scene.data.site("attachment_site").xpos)
        self.assertLess(observation["state"][7], .05)
        closed = observation["state"][:7] + [1.]
        with patch("roborouter.playground.transfer.RoboRouter") as provider:
            provider.return_value.infer.return_value = Prediction([closed], MODELS[model], "not_needed")
            studio.step(model, "grab", "fixture", max_turns=1)
            self.assertEqual(provider.return_value.infer.call_args.kwargs["observation"], studio.last_input["observation"])
        self.assertEqual(studio.scene.data.actuator("hand_actuator8").ctrl[0], 0)
        self.assertNotIn("fixture", json.dumps(studio.last_input))
        self.assertEqual(studio.view()["default_instruction"], "Pick up the wooden block.")
        with TemporaryDirectory() as folder:
            path = Path(folder) / "input.json"
            path.write_text(json.dumps(studio.last_input))
            with patch("sys.argv", ["roborouter", "infer-saved", str(path)]), patch("roborouter.sdk.RoboRouter.infer") as infer, contextlib.redirect_stdout(io.StringIO()):
                infer.return_value = Prediction([closed], MODELS[model], "not_needed")
                main()
                self.assertEqual(infer.call_args.kwargs["observation"], observation)
        studio.reset("fr3", 0)
        self.assertIsNone(studio.input_id)

    def test_poke_distinguishes_failures(self):
        for status, hint in [(401, "API key"), (429, "rate limit"), (503, "temporarily unavailable")]:
            with self.subTest(status=status):
                p = PokeProvider("fixture", transport=httpx.MockTransport(lambda _: httpx.Response(status)))
                with self.assertRaises(ProviderError) as err:
                    p.setup()
                p.client.close()
                self.assertEqual(err.exception.status, status)
                self.assertIn(hint, str(err.exception))

    def test_prompt_uses_only_selected_props(self):
        self.assertEqual(default_instruction(["lemon", "bowl"]), "Pick up the lemon and place it in the stoneware bowl.")
        self.assertEqual(default_instruction(["tray"]), "")
