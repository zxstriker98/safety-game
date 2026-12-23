"""Provider contract, modeled on openclaw's ProviderPlugin (src/plugins/types.ts).

A provider is a bag of optional hooks. The runtime asks the owning plugin at
each seam instead of branching on provider ids.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, NotRequired, TypedDict

if TYPE_CHECKING:
    from safety_game.prompt.system_prompt import PromptContribution


class ChatMessage(TypedDict):
    role: Literal["system", "user", "assistant", "tool"]
    content: str
    # OpenAI tool calling: an assistant turn that calls tools, and each tool's result.
    tool_calls: NotRequired[list[dict[str, Any]]]
    tool_call_id: NotRequired[str]


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str  # raw JSON, exactly as the model sent it

    def as_message_part(self) -> dict[str, Any]:
        return {"id": self.id, "type": "function", "function": {"name": self.name, "arguments": self.arguments}}


@dataclass(frozen=True)
class Model:
    provider: str
    id: str
    base_url: str
    context_window: int
    reasoning: bool
    api: Literal["openai-completions"] = "openai-completions"


@dataclass
class StreamContext:
    system_prompt: str
    messages: list[ChatMessage]
    # OpenAI function schemas the model may call. None: no tools this turn.
    tools: list[dict[str, Any]] | None = None


@dataclass
class StreamOptions:
    api_key: str | None = None
    cancel: threading.Event | None = None
    max_tokens: int | None = None
    temperature: float | None = None
    thinking: bool = False
    extra_body: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class StreamEvent:
    type: Literal["reasoning", "text", "tool_call", "done"]
    text: str = ""
    tool_call: ToolCall | None = None
    finish_reason: str | None = None
    usage: dict[str, int] | None = None


# One model call as an iterator of deltas. Wrappers decorate this shape.
StreamFn = Callable[[Model, StreamContext, StreamOptions], Iterator[StreamEvent]]

# "overflow": the prompt is longer than the context window the server enforces.
FailoverReason = Literal["auth", "transient", "format", "truncated", "overflow", "aborted", "unknown"]


@dataclass
class ProviderPlugin:
    id: str
    label: str
    resolve_model: Callable[[str], Model]
    resolve_api_key: Callable[[], str | None] | None = None
    list_models: Callable[[], list[str]] | None = None
    # Factory: own the whole transport. None uses the OpenAI-compatible default.
    create_stream_fn: Callable[[Model], StreamFn | None] | None = None
    # Decorator: translate generic options (thinking, ...) into provider payload.
    wrap_stream_fn: Callable[[Model, StreamFn], StreamFn] | None = None
    # Provider/model-family guidance merged into every system prompt.
    resolve_prompt_contribution: Callable[[Model], PromptContribution | None] | None = None
    classify_error: Callable[[BaseException], FailoverReason | None] | None = None
