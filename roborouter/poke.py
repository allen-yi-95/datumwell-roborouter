"""PokeBot observation and action protocol for a direct user-owned session."""
import base64
import io
import json
import math
import re
import time

import httpx
from PIL import Image

MAX_BODY = 2 * 1024 * 1024


class ProviderError(Exception):
    def __init__(self, status, code):
        self.status, self.code = status, code
        super().__init__(code)


def require(ok, code="invalid_request", status=422):
    if not ok:
        raise ProviderError(status, code)


def strict_keys(value, keys, required=()):
    require(isinstance(value, dict) and set(value) <= set(keys) and set(required) <= set(value))


def finite_vector(value, size, gripper_tolerance=0):
    require(isinstance(value, list) and len(value) == size)
    require(all(type(x) in (int, float) and math.isfinite(x) for x in value), "nonfinite_values")
    norm = math.hypot(*value[3:7])
    require(math.isfinite(norm) and norm > 1e-6, "invalid_quaternion")
    require(-gripper_tolerance <= value[7] <= 1 + gripper_tolerance, "invalid_gripper")


def observation(value, schema):
    strict_keys(value, ["instruction", "state", "image"], ["instruction", "state", "image"])
    text = value["instruction"]
    require(isinstance(text, str) and bool(text.strip()) and len(text) <= min(schema.get("text", {}).get("max_chars", 4096), 4096))
    finite_vector(value["state"], 8)
    image = value["image"]
    require(isinstance(image, str) and len(image) <= MAX_BODY, "invalid_image")
    match = re.fullmatch(r"data:image/(png|jpeg);base64,([A-Za-z0-9+/=]+)", image)
    require(match is not None, "invalid_image")
    try:
        raw = base64.b64decode(match[2], validate=True)
        with Image.open(io.BytesIO(raw)) as im:
            require(im.size == (640, 360) and im.mode == "RGB", "image_contract_mismatch")
            require(im.format in schema["image"]["formats"], "image_format_denied")
            require(match[1] == {"PNG": "png", "JPEG": "jpeg"}.get(im.format), "image_mime_mismatch")
            im.verify()
    except ProviderError:
        raise
    except Exception:
        raise ProviderError(422, "invalid_image") from None
    return {"role": "user", "content": [
        {"type": "text", "text": json.dumps({"instruction": text, "state": value["state"]}, allow_nan=False)},
        {"type": "image_url", "image_url": {"url": image}},
    ]}


def decode_actions(body, request_id, upstream_id, turn, schema):
    try:
        choice = body["choices"][0]
        message, meta = choice["message"], body["metadata"]
        calls = message["tool_calls"]
        require(re.fullmatch(r"[0-9a-f]{32}", request_id or "") is not None)
        require(choice["finish_reason"] == "tool_calls" and message["role"] == "assistant" and message.get("content") is None)
        require(len(calls) == 1 and calls[0]["type"] == "function" and calls[0]["id"] == "call_" + request_id)
        require(calls[0]["function"]["name"] == "execute_actions")
        require(all(meta.get(k) == v for k, v in {"session_id": upstream_id, "turn": str(turn), "next_turn": str(turn + 1)}.items()))
        values = json.loads(calls[0]["function"]["arguments"])["output"]
        # Delivered T comes from action_shape, not the raw model output shape.
        require(isinstance(values, list) and 1 <= len(values) <= 512)
        require(json.loads(meta["action_shape"]) == [len(values), 8])
        normalized = []
        for row in values:
            finite_vector(row, 8, gripper_tolerance=.01)
            require(all(abs(row[i] - [-.13, -.46, .49][i]) <= .6 for i in range(3)), "workspace_exceeded")
            norm = math.hypot(*row[3:7])
            normalized.append(row[:3] + [x / norm for x in row[3:7]] + [min(1, max(0, row[7]))])
        return normalized, message
    except (KeyError, TypeError, IndexError, ValueError, ProviderError):
        raise ProviderError(502, "invalid_upstream_actions") from None


class PokeProvider:
    def __init__(self, key, model=None, transport=None):
        require(bool(key), "provider_key_required", 503)
        self.model = model
        self.client = httpx.Client(base_url="https://api.pokebot.com/v1/", headers={"Authorization": "Bearer " + key}, timeout=60, trust_env=False, transport=transport)

    def request(self, method, path, body=None):
        started = time.monotonic()
        try:
            r = self.client.request(method, path, json=body)
        except httpx.RequestError:
            raise ProviderError(502, "Poke connection interrupted. The request may have reached the provider; check usage before retrying.") from None
        if not r.is_success:
            messages = {
                401: "Poke rejected the API key. Check POKE_API_KEY.",
                403: "Poke denied access. Check model access for this key.",
                429: "Poke rate limit reached. Wait before trying again.",
                503: "Poke is temporarily unavailable. Try again later.",
            }
            raise ProviderError(r.status_code, messages.get(r.status_code, f"poke_http_{r.status_code}"))
        try:
            return r.json(), r.headers.get("X-Request-ID"), (time.monotonic() - started) * 1000
        except ValueError:
            raise ProviderError(502, "invalid_upstream_response") from None

    def setup(self):
        models, _, _ = self.request("GET", "models")
        ids = [m["id"] for m in models["data"]]
        selected = self.model or (ids[0] if len(ids) == 1 else None)
        require(selected in ids, "select_available_PLATFORM_MODEL", 409)
        require(re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", selected) is not None)
        schema, _, _ = self.request("GET", f"models/{selected}/schema")
        try:
            state = schema["inputs"]["properties"]["state"]
            require(state["minItems"] == state["maxItems"] == 8)
            require(schema["session"]["supported"] and schema["session"]["output"]["columns"] == 8)
            require("RGB" == schema["image"]["mode"])
        except (KeyError, TypeError, ProviderError):
            raise ProviderError(409, "unsupported_upstream_schema") from None
        return selected, schema


class PokeSession:
    """One provider session. Acknowledge applied actions before requesting another turn."""
    def __init__(self, key, model=None, *, transport=None):
        self.provider = PokeProvider(key, model, transport)
        self.id = None
        self.turn = 1
        self.pending = None
        self.applied = 0
        self.count = 0
        self.uncertain = False

    def __enter__(self):
        try:
            self.model, self.schema = self.provider.setup()
            body, _, _ = self.provider.request("POST", "sessions", {"model": self.model})
            session_id = body.get("id")
            require(isinstance(session_id, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,128}", session_id),
                    "invalid_upstream_session", 502)
            self.id = session_id
            self.turn = body.get("next_turn", 1)
            require(type(self.turn) is int and self.turn >= 1, "invalid_upstream_turn", 502)
            return self
        except Exception:
            self.__exit__(None, None, None)
            raise

    def feedback(self):
        if self.pending is None:
            return []
        receipt = {"executed_steps": self.applied,
                   "status": "completed" if self.applied == self.count else "interrupted"}
        return [self.pending, {"role": "tool", "tool_call_id": self.pending["tool_calls"][0]["id"],
                               "content": json.dumps(receipt)}]

    def infer(self, instruction, state, image):
        require(self.id and not self.uncertain, "session_unavailable", 409)
        formats = self.schema["image"]["formats"]
        if image.startswith("data:image/jpeg;base64,") and "JPEG" not in formats and "PNG" in formats:
            with Image.open(io.BytesIO(base64.b64decode(image.split(",", 1)[1], validate=True))) as frame:
                encoded = io.BytesIO()
                frame.save(encoded, format="PNG")
                image = "data:image/png;base64," + base64.b64encode(encoded.getvalue()).decode()
        message = observation({"instruction": instruction, "state": state, "image": image}, self.schema)
        self.uncertain = True
        body, rid, _ = self.provider.request("POST", "chat/completions", {
            "model": self.model, "metadata": {"session_id": self.id, "turn": str(self.turn)},
            "messages": self.feedback() + [message]})
        actions, self.pending = decode_actions(body, rid, self.id, self.turn, self.schema)
        self.count = len(actions)
        self.applied = 0
        self.turn += 1
        self.uncertain = False
        return actions

    def acknowledge(self, count):
        require(self.pending is not None and type(count) is int and 0 <= count <= self.count,
                "invalid_executed_steps")
        self.applied = count

    def __exit__(self, exc_type, exc, tb):
        try:
            if self.id and not self.uncertain:
                self.provider.request("POST", f"sessions/{self.id}/close",
                                      {"reason": "stopped", "messages": self.feedback()})
        finally:
            self.id = None
            self.provider.client.close()
