"""oMLX provider plugin: local MLX inference server with an OpenAI-compatible API.

Reads host, port and API key from ~/.omlx/settings.json; OMLX_BASE_URL and
OMLX_API_KEY override them. The context window is the one the server enforces
for the model (see _context_window). The key never leaves this
process: the browser GUI never sees it.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import replace
from pathlib import Path
from typing import Any

from safety_game.prompt.system_prompt import PromptContribution
from safety_game.providers.openai_compatible import (
    ProviderHttpError,
    ProviderStreamError,
    is_context_overflow,
)
from safety_game.providers.types import FailoverReason, Model, ProviderPlugin, StreamFn


def _settings_path() -> Path:
    return Path(os.environ.get("OMLX_SETTINGS", Path.home() / ".omlx" / "settings.json"))


def _read_json(path: Path) -> dict[str, Any]:
    """A settings file as a dict. A missing file means defaults; an unreadable or malformed one
    raises, so a typo in the settings never silently turns into the defaults."""
    try:
        text = path.read_text()
    except FileNotFoundError:
        return {}
    try:
        parsed = json.loads(text)
    except ValueError as err:
        raise ValueError(f"oMLX settings file {path} is not valid JSON: {err}") from err
    if not isinstance(parsed, dict):
        raise ValueError(f"oMLX settings file {path} must hold a JSON object")
    return parsed


def _read_settings() -> dict[str, Any]:
    return _read_json(_settings_path())


def _base_url(settings: dict[str, Any]) -> str:
    if os.environ.get("OMLX_BASE_URL"):
        return os.environ["OMLX_BASE_URL"].rstrip("/")
    server = settings.get("server") or {}
    return f"http://{server.get('host', '127.0.0.1')}:{server.get('port', 8000)}/v1"


def _resolve_api_key() -> str | None:
    return os.environ.get("OMLX_API_KEY") or (_read_settings().get("auth") or {}).get("api_key")


def _resolve_model(model_id: str) -> Model:
    settings = _read_settings()
    return Model(
        provider="omlx",
        id=model_id,
        base_url=_base_url(settings),
        context_window=_context_window(model_id, settings),
        reasoning=True,
    )


def _context_window(model_id: str, settings: dict[str, Any]) -> int:
    """The prompt limit the server enforces for this model. The running server reports it as the
    model's max_model_len in /v1/models (its per-model setting, else the model's native length, else
    the global default, lowered to what the engine planned for). When the server cannot be reached,
    the settings files give the same order without the native length: the per-model
    max_context_window in model_settings.json, then the global sampling.max_context_window."""
    served = _served_context_window(model_id)
    if served:
        return served
    per_model = ((_read_json(_settings_path().with_name("model_settings.json")).get("models") or {}).get(model_id)) or {}
    configured = per_model.get("max_context_window") or (settings.get("sampling") or {}).get("max_context_window")
    return int(configured or 32768)


def _served_context_window(model_id: str) -> int | None:
    try:
        # A server that answers with an error (a bad key, say) raises ProviderHttpError: that is
        # not a reason to guess.
        entries = _model_entries()
    except (urllib.error.URLError, ConnectionError, TimeoutError):
        return None  # not running yet: the settings files are the best estimate
    limit = next((e.get("max_model_len") for e in entries if e.get("id") == model_id), None)
    return limit if isinstance(limit, int) and limit > 0 else None


def _model_entries() -> list[dict[str, Any]]:
    key = _resolve_api_key()
    request = urllib.request.Request(
        f"{_base_url(_read_settings())}/models", headers={"authorization": f"Bearer {key}"} if key else {}
    )
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            body = json.load(response)
    except urllib.error.HTTPError as err:
        raise ProviderHttpError(err.code, err.read().decode(errors="replace")) from err
    return list(body.get("data") or [])


def _list_models() -> list[str]:
    return [entry["id"] for entry in _model_entries()]


def _wrap_thinking(model: Model, stream_fn: StreamFn) -> StreamFn:
    # Qwen-family chat templates take the thinking switch as a template kwarg,
    # so the generic `thinking` option becomes provider payload here.
    def wrapped(m, context, options):
        extra = {**options.extra_body, "chat_template_kwargs": {"enable_thinking": options.thinking}}
        return stream_fn(m, context, replace(options, extra_body=extra))

    return wrapped


def _classify_error(err: BaseException) -> FailoverReason | None:
    if is_context_overflow(err):
        return "overflow"  # HTTP 400 context_length_exceeded, or the same reported in-stream
    if isinstance(err, ProviderHttpError):
        if err.status in (401, 403):
            return "auth"
        if err.status == 429 or err.status >= 500:
            return "transient"
    if isinstance(err, ProviderStreamError):
        return "transient"  # a generation failure the server reported after the stream started
    return None


omlx_provider = ProviderPlugin(
    id="omlx",
    label="oMLX (local)",
    resolve_model=_resolve_model,
    resolve_api_key=_resolve_api_key,
    list_models=_list_models,
    wrap_stream_fn=_wrap_thinking,
    resolve_prompt_contribution=lambda model: PromptContribution(
        stable_prefix="Reply with exactly one JSON object and nothing else: no markdown fences, no prose before or after it."
    ),
    classify_error=_classify_error,
)
