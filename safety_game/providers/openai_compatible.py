"""Default transport: OpenAI-compatible /chat/completions over SSE.

Plays the role of pi-ai's streamSimple in openclaw. Stdlib only.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Iterator

from safety_game.providers.types import (
    Model,
    StreamContext,
    StreamEvent,
    StreamOptions,
    ToolCall,
)


class ProviderHttpError(Exception):
    def __init__(self, status: int, body: str) -> None:
        super().__init__(f"provider HTTP {status}: {body[:300]}")
        self.status = status
        self.body = body


class ProviderStreamError(Exception):
    """The server reported a failure inside the stream, as `data: {"error": {...}}` over HTTP 200
    (oMLX does this when generation fails after the response has started)."""

    def __init__(self, message: str, code: str | None = None) -> None:
        super().__init__(f"provider stream error{f' [{code}]' if code else ''}: {message[:300]}")
        self.message = message
        self.code = code


class Cancelled(Exception):
    pass


# How OpenAI-compatible servers say the prompt is over the context window: the OpenAI error code,
# or oMLX's "Prompt is too long: N tokens > M maximum context length" text.
_OVERFLOW_MARKERS = ("context_length_exceeded", "prompt is too long", "maximum context length")


def is_context_overflow(err: BaseException) -> bool:
    """Whether a provider error says the prompt did not fit the model's context window."""
    if isinstance(err, ProviderHttpError):
        text = err.body if err.status in (400, 413) else ""
    elif isinstance(err, ProviderStreamError):
        text = f"{err.code or ''} {err.message}"
    else:
        return False
    low = text.lower()
    return any(marker in low for marker in _OVERFLOW_MARKERS)


def stream_openai_compatible(model: Model, context: StreamContext, options: StreamOptions) -> Iterator[StreamEvent]:
    body: dict[str, object] = {
        "model": model.id,
        "stream": True,
        "stream_options": {"include_usage": True},
        "messages": [{"role": "system", "content": context.system_prompt}, *context.messages],
    }
    if context.tools:
        body["tools"] = context.tools
    if options.max_tokens:
        body["max_tokens"] = options.max_tokens
    if options.temperature is not None:
        body["temperature"] = options.temperature
    body.update(options.extra_body)

    headers = {"content-type": "application/json"}
    if options.api_key:
        headers["authorization"] = f"Bearer {options.api_key}"
    request = urllib.request.Request(
        f"{model.base_url}/chat/completions", data=json.dumps(body).encode(), headers=headers, method="POST"
    )
    try:
        response = urllib.request.urlopen(request, timeout=300)
    except urllib.error.HTTPError as err:
        raise ProviderHttpError(err.code, err.read().decode(errors="replace")) from err

    finish_reason: str | None = None
    usage: dict[str, int] | None = None
    calls = ToolCallAccumulator()
    with response:
        for raw_line in response:
            if options.cancel is not None and options.cancel.is_set():
                raise Cancelled("turn cancelled")
            line = raw_line.decode(errors="replace").strip()
            calls.feed(line)
            for event in parse_sse_line(line):
                if event.type == "done":
                    finish_reason = event.finish_reason or finish_reason
                    usage = event.usage or usage
                else:
                    yield event
    for call in calls.finish():
        yield StreamEvent(type="tool_call", tool_call=call)
    yield StreamEvent(type="done", finish_reason=finish_reason, usage=usage)


class ToolCallAccumulator:
    """Tool calls stream in fragments keyed by index: the id and name once, the arguments in pieces."""

    def __init__(self) -> None:
        self._parts: dict[int, dict[str, str]] = {}

    def feed(self, line: str) -> None:
        if not line.startswith("data:"):
            return
        data = line[5:].strip()
        if not data or data == "[DONE]":
            return
        for choice in json.loads(data).get("choices") or []:
            for frag in (choice.get("delta") or {}).get("tool_calls") or []:
                part = self._parts.setdefault(int(frag.get("index", 0)), {"id": "", "name": "", "arguments": ""})
                part["id"] = frag.get("id") or part["id"]
                fn = frag.get("function") or {}
                part["name"] += fn.get("name") or ""
                part["arguments"] += fn.get("arguments") or ""

    def finish(self) -> list[ToolCall]:
        return [
            ToolCall(id=p["id"] or f"call_{i}", name=p["name"], arguments=p["arguments"] or "{}")
            for i, p in sorted(self._parts.items())
        ]


def parse_sse_line(line: str) -> list[StreamEvent]:
    if not line.startswith("data:"):
        return []
    data = line[5:].strip()
    if not data or data == "[DONE]":
        return []
    chunk = json.loads(data)
    error = chunk.get("error")
    if error:
        # A failure reported in-stream ends the reply: without this the turn would look like an
        # empty answer and be retried as a format error with a longer prompt.
        if isinstance(error, dict):
            raise ProviderStreamError(str(error.get("message") or error), error.get("code") or error.get("omlx_code"))
        raise ProviderStreamError(str(error))
    events: list[StreamEvent] = []
    for choice in chunk.get("choices") or []:
        delta = choice.get("delta") or {}
        reasoning = delta.get("reasoning_content") or delta.get("reasoning")
        if reasoning:
            events.append(StreamEvent(type="reasoning", text=reasoning))
        if delta.get("content"):
            events.append(StreamEvent(type="text", text=delta["content"]))
        if choice.get("finish_reason"):
            events.append(StreamEvent(type="done", finish_reason=choice["finish_reason"]))
    usage = chunk.get("usage")
    if usage:
        events.append(
            StreamEvent(
                type="done",
                usage={
                    "input": int(usage.get("prompt_tokens") or 0),
                    "output": int(usage.get("completion_tokens") or 0),
                },
            )
        )
    return events
