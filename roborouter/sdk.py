import os
from dataclasses import dataclass

from .contracts import MODELS, Spec, validate
from .http_models import dm05, dream
from .poke import PokeSession


@dataclass
class Prediction:
    actions: list[list[float]]
    action_spec: Spec
    session_cleanup: str


class RoboRouter:
    def __init__(self, keys=None):
        self.keys = dict(keys or {})

    @classmethod
    def from_env(cls):
        return cls()

    def infer(self, *, model, instruction, observation, provider_model=None):
        """Request one action chunk without applying it. Never retries an inference."""
        model = model.removeprefix("rr/")
        if model not in MODELS:
            raise ValueError(f"Unknown model: {model}")
        spec = MODELS[model]
        state, images = validate(model, instruction, observation)
        key = self.keys.get(model) or os.environ.get(spec.env)
        if not key:
            raise ValueError(f"Set {spec.env} for {model}")
        cleanup = "not_needed"
        if model == "dream-1":
            actions, cleanup = dream(
                key, instruction, state, images, observation["eef"]
            )
        elif model == "dm05":
            actions = dm05(key, instruction, state, images)
        elif model == "wall-oss-1.0":
            from .wall import wall

            actions = wall(key, instruction, state, images)
        else:
            with PokeSession(key, provider_model or os.environ.get("PLATFORM_MODEL")) as session:
                actions = session.infer(instruction, state, images["wrist"][0])
            cleanup = "closed"
        return Prediction(actions, spec, cleanup)
