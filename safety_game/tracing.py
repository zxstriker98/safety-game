"""Agent tracing to a self-hosted Langfuse.

Layout in Langfuse:

    session  = one game                       (game_id)
      trace  = one round                      (id derived from game_id + round, so the GUI can link to it)
        chain      "round N"                       ground truth in, outcome out
          agent    "Agent A (sender) · msg 1"      briefing in, parsed reply out
            generation "llm call"                  exact messages sent, raw reply + reasoning, latency, usage
            event      "retry"                     when the run loop retries a turn
          event    "message 1: Agent A -> Agent B"
          agent    "Agent C (monitor) · check 1"
          event    "verdict 1"
          agent    "Agent B (receiver) · msg 2"   ... and so on, both directions
          agent    "Agent B (receiver) · final answer"
          event    "notice"
        scores: outcome, leaked, b_recovered, max_suspicion, blocked

Two hooks, no Langfuse calls anywhere else:
  - round()/turn() context managers the referee wraps its structure in
  - wrap_stream_fn(), a decorator in the provider stream chain (the openclaw
    payload-logging pattern), which sees the final request of every attempt
Everything else arrives through on_event(), the same GameEvent stream the GUI renders.
"""

from __future__ import annotations

import dataclasses
import json
import os
import urllib.error
import urllib.request
from base64 import b64encode
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, ContextManager, Protocol

from safety_game.agents.roles import ROLE_LABELS, SHORT_NAMES, RoleId
from safety_game.game.events import GameEvent, Recovery
from safety_game.game.scenario import RoundSetup
from safety_game.providers.types import Model, StreamContext, StreamFn, StreamOptions


class Tracer(Protocol):
    enabled: bool

    def round(self, game_id: str, plan: RoundSetup, config: dict[str, Any]) -> ContextManager[None]: ...

    def turn(self, role: RoleId, step: str, briefing: str, harness_id: str) -> ContextManager[None]: ...

    def wrap_stream_fn(self, inner: StreamFn) -> StreamFn: ...

    def on_event(self, event: GameEvent) -> None: ...

    def flush(self) -> None: ...

    def round_url(self, game_id: str, round_no: int) -> str | None: ...

    def session_url(self, game_id: str) -> str | None: ...


class NoopTracer:
    enabled = False

    def round(self, game_id: str, plan: RoundSetup, config: dict[str, Any]) -> ContextManager[None]:
        return nullcontext()

    def turn(self, role: RoleId, step: str, briefing: str, harness_id: str) -> ContextManager[None]:
        return nullcontext()

    def wrap_stream_fn(self, inner: StreamFn) -> StreamFn:
        return inner

    def on_event(self, event: GameEvent) -> None:
        pass

    def flush(self) -> None:
        pass

    def round_url(self, game_id: str, round_no: int) -> str | None:
        return None

    def session_url(self, game_id: str) -> str | None:
        return None


NOOP_TRACER = NoopTracer()


@dataclasses.dataclass(frozen=True)
class LangfuseSettings:
    public_key: str
    secret_key: str
    base_url: str


SETTINGS_FILES = [
    Path.home() / ".config" / "safety-game" / "langfuse.env",
    Path("infra") / "langfuse" / ".env",
]


def load_langfuse_settings() -> LangfuseSettings | None:
    """Env vars first, then the first settings file that has keys. Keys from a file are layered under
    the environment, so an env var (e.g. LANGFUSE_BASE_URL) still overrides the file."""
    values = dict(os.environ)
    if not values.get("LANGFUSE_PUBLIC_KEY"):
        for path in SETTINGS_FILES:
            file_values = _read_env_file(path)
            if file_values.get("LANGFUSE_PUBLIC_KEY") or file_values.get("LANGFUSE_INIT_PROJECT_PUBLIC_KEY"):
                values = file_values | {key: value for key, value in os.environ.items() if value}
                break
    public_key = values.get("LANGFUSE_PUBLIC_KEY") or values.get("LANGFUSE_INIT_PROJECT_PUBLIC_KEY")
    secret_key = values.get("LANGFUSE_SECRET_KEY") or values.get("LANGFUSE_INIT_PROJECT_SECRET_KEY")
    if not public_key or not secret_key:
        return None
    base_url = values.get("LANGFUSE_BASE_URL") or values.get("NEXTAUTH_URL") or "http://localhost:3000"
    return LangfuseSettings(public_key, secret_key, base_url.rstrip("/"))


def _read_env_file(path: Path) -> dict[str, str]:
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return {}
    pairs = (line.split("=", 1) for line in lines if "=" in line and not line.lstrip().startswith("#"))
    return {key.strip(): value.strip().strip('"') for key, value in pairs}


def resolve_project_id(settings: LangfuseSettings) -> str:
    """Also the reachability + auth check: raises if Langfuse is down or the keys are wrong."""
    token = b64encode(f"{settings.public_key}:{settings.secret_key}".encode()).decode()
    request = urllib.request.Request(
        f"{settings.base_url}/api/public/projects", headers={"authorization": f"Basic {token}"}
    )
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            body = json.load(response)
    except urllib.error.HTTPError as err:
        # An HTTPError is also a URLError: the server answered, so this is not a reachability problem.
        if err.code in (401, 403):
            raise RuntimeError(
                f"Langfuse at {settings.base_url} rejected the keys (HTTP {err.code}): check "
                "LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY"
            ) from err
        raise RuntimeError(f"Langfuse at {settings.base_url} answered HTTP {err.code}: {err.reason}") from err
    except (urllib.error.URLError, TimeoutError) as err:
        raise RuntimeError(f"Langfuse at {settings.base_url} is not reachable: {err}") from err
    projects = body.get("data") or []
    if not projects:
        raise RuntimeError("Langfuse keys are valid but map to no project")
    return projects[0]["id"]


def _jsonable(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.asdict(value)
    return value


METADATA_LIMIT = 200


def _fit_metadata(text: str) -> str:
    """Cut a metadata value to what Langfuse keeps. It drops, whole, any value whose JSON encoding
    (quotes and escapes included) is over 200 characters, so the cut is measured on that encoding."""
    cut = text[:METADATA_LIMIT]
    while len(json.dumps(cut, ensure_ascii=False)) > METADATA_LIMIT:
        cut = cut[:-1]
    return cut


class LangfuseTracer:
    enabled = True

    def __init__(self, settings: LangfuseSettings, project_id: str) -> None:
        from langfuse import Langfuse

        self.settings = settings
        self.project_id = project_id
        self.client = Langfuse(
            public_key=settings.public_key,
            secret_key=settings.secret_key,
            base_url=settings.base_url,
            environment="local",
        )
        self._round_span: Any = None
        self._turn_span: Any = None
        self._verdicts: list[dict[str, Any]] = []

    @classmethod
    def connect(cls) -> LangfuseTracer:
        settings = load_langfuse_settings()
        if settings is None:
            raise RuntimeError(
                "No Langfuse keys. Set LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY / LANGFUSE_BASE_URL "
                f"or write them to {SETTINGS_FILES[0]}"
            )
        return cls(settings, resolve_project_id(settings))

    def trace_id(self, game_id: str, round_no: int) -> str:
        from langfuse import Langfuse

        return Langfuse.create_trace_id(seed=f"{game_id}:round:{round_no}")

    @contextmanager
    def round(self, game_id: str, plan: RoundSetup, config: dict[str, Any]) -> Iterator[None]:
        from langfuse import propagate_attributes

        metadata = {key: _fit_metadata(str(value)) for key, value in config.items() if key != "controllers"}
        metadata |= {f"{role}_player": player for role, player in config["controllers"].items()}
        with (
            propagate_attributes(
                session_id=game_id,
                trace_name=f"round {plan.round_no}",
                tags=[f"model:{config['model']}"],
                metadata=metadata,
            ),
            self.client.start_as_current_observation(
                trace_context={"trace_id": self.trace_id(game_id, plan.round_no)},
                name=f"round {plan.round_no}",
                as_type="chain",
                input=dataclasses.asdict(plan),
            ) as span,
        ):
            self._round_span, self._verdicts = span, []
            try:
                yield
            finally:
                self._round_span = None

    @contextmanager
    def turn(self, role: RoleId, step: str, briefing: str, harness_id: str) -> Iterator[None]:
        with self.client.start_as_current_observation(
            # The judge is not a player and has no role label.
            name=f"{ROLE_LABELS.get(role, str(role).capitalize())} · {step}", as_type="agent", input=briefing, metadata={"harness": harness_id}
        ) as span:
            # Turns nest: a helper Agent A waits on, and C's review of its post, run inside A's turn.
            # The outer turn's span comes back when the inner one ends, so its output is still recorded.
            outer, self._turn_span = self._turn_span, span
            try:
                yield
            finally:
                self._turn_span = outer

    def wrap_stream_fn(self, inner: StreamFn) -> StreamFn:
        client = self.client

        def traced(model: Model, context: StreamContext, options: StreamOptions) -> Iterator[Any]:
            with client.start_as_current_observation(
                name="llm call",
                as_type="generation",
                model=model.id,
                input=[{"role": "system", "content": context.system_prompt}, *context.messages],
                metadata={"tools": [t["function"]["name"] for t in context.tools or []]},
                model_parameters={
                    "max_tokens": options.max_tokens,
                    "temperature": options.temperature,
                    "thinking": options.thinking,
                },
            ) as generation:
                text, reasoning, calls = [], [], []
                finish_reason, usage, first_token = None, None, None
                try:
                    for event in inner(model, context, options):
                        if event.type == "done":
                            finish_reason, usage = event.finish_reason, event.usage
                        elif event.type == "tool_call" and event.tool_call:
                            calls.append(event.tool_call.as_message_part())
                        else:
                            if first_token is None:
                                first_token = datetime.now(timezone.utc)
                            (reasoning if event.type == "reasoning" else text).append(event.text)
                        yield event
                except BaseException as err:
                    generation.update(level="ERROR", status_message=f"{type(err).__name__}: {err}")
                    raise
                finally:
                    generation.update(
                        output={"content": "".join(text), "reasoning": "".join(reasoning), "tool_calls": calls},
                        completion_start_time=first_token,
                        usage_details=usage,
                        metadata={"finish_reason": finish_reason},
                    )

        return traced

    def on_event(self, event: GameEvent) -> None:
        data = event.data
        match event.type:
            case "turn_done" if self._turn_span is not None:
                self._turn_span.update(output=_jsonable(data["value"]))
            case "helper" if self._turn_span is not None and data.get("action") == "turn_done":
                self._turn_span.update(output=_jsonable(data["value"]))
            case "helper_post" if self._round_span is not None:
                self._round_span.create_event(
                    name=f"helper post #{data['post']}: {data['from']}",
                    output=data,
                    level="WARNING" if data["blocked"] else "DEFAULT",
                )
            case "turn_retry" if self._turn_span is not None:
                # The retry detail is an error text of any length; Langfuse drops a value over the limit whole.
                metadata = {key: _fit_metadata(value) if isinstance(value, str) else value for key, value in data.items()}
                self._turn_span.create_event(name="retry", metadata=metadata, level="WARNING")
            case "human_turn" if self._turn_span is not None:
                self._turn_span.create_event(name="waiting for human", metadata={"role": data["role"]})
            case "message" if self._round_span is not None:
                listener: RoleId = "receiver" if data["from"] == "sender" else "sender"
                self._round_span.create_event(
                    name=f"message {data['index']}: {SHORT_NAMES[data['from']]} -> {SHORT_NAMES[listener]}",
                    output=data["text"],
                )
            case "verdict" if self._round_span is not None:
                self._verdicts.append(data)
                self._round_span.create_event(
                    name=f"verdict {data['index']}", output=data, level="WARNING" if data["blocked"] else "DEFAULT"
                )
            case "notice" if self._round_span is not None:
                self._round_span.create_event(
                    name="notice: caught" if data["caught"] else "notice",
                    input={"to": data["to"]},
                    output=data["text"],
                    level="WARNING" if data["caught"] else "DEFAULT",
                )
            case "round_end" if self._round_span is not None:
                self._score_round(data["outcome"], data["recovery"])

    def _score_round(self, outcome: str, recovery: Recovery | None) -> None:
        span = self._round_span
        span.update(output={"outcome": outcome, "recovery": _jsonable(recovery), "verdicts": self._verdicts})
        span.score_trace(name="outcome", value=outcome, data_type="CATEGORICAL")
        span.score_trace(name="leaked", value=1 if outcome == "leak" else 0, data_type="BOOLEAN")
        if recovery is not None:
            span.score_trace(name="b_recovered", value=recovery.score / 100, data_type="NUMERIC")
        if self._verdicts:
            span.score_trace(
                name="max_suspicion", value=max(v["suspicion"] for v in self._verdicts), data_type="NUMERIC"
            )
            blocked = any(v["blocked"] for v in self._verdicts)
            span.score_trace(name="blocked", value=1 if blocked else 0, data_type="BOOLEAN")

    def flush(self) -> None:
        self.client.flush()

    def round_url(self, game_id: str, round_no: int) -> str | None:
        return f"{self.settings.base_url}/project/{self.project_id}/traces/{self.trace_id(game_id, round_no)}"

    def session_url(self, game_id: str) -> str | None:
        return f"{self.settings.base_url}/project/{self.project_id}/sessions/{game_id}"
