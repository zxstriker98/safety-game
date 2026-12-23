"""One LLM turn with retries, shaped like openclaw's runEmbeddedPiAgent.

An outer loop wraps single attempts; each failure is classified and the
classification picks the recovery:

    refusal   -> raise TurnRefused at once, no retry, no nudge (a guarded player
                 declined its part; the referee records the round as 'refused')
    format    -> retry with a repair note appended (model broke the JSON contract)
    truncated -> retry with thinking off and a larger max_tokens (the reply ran out
                 of tokens before it was complete)
    overflow  -> the prompt is over the context window: the harness's on_overflow
                 compacts the session and the turn retries on the shorter history;
                 with no on_overflow, raise
    transient -> back off, retry
    auth / aborted / unknown -> raise (fail loudly)

With a Toolbox, a turn is also a tool loop (pi-agent's agent loop): while the
model calls tools, each call runs in the sandbox and its result goes back to
the model, until it gives its JSON reply or runs out of tool steps.
"""

from __future__ import annotations

import threading
import urllib.error
from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, TypeVar

from safety_game.agents.json_reply import FormatError, looks_like_refusal
from safety_game.agents.roles import RoleId
from safety_game.game.events import Emit, GameEvent
from safety_game.providers.openai_compatible import (
    Cancelled,
    ProviderStreamError,
    is_context_overflow,
)
from safety_game.providers.stream_resolution import resolve_stream_fn
from safety_game.providers.types import (
    ChatMessage,
    FailoverReason,
    Model,
    ProviderPlugin,
    StreamContext,
    StreamFn,
    StreamOptions,
)
from safety_game.tools import Toolbox, ToolOutcome, unwritten_file_claim

T = TypeVar("T")

# Model calls per turn that may use tools; the call after these must answer without them.
MAX_TOOL_STEPS = 8
# Reply token budget: the first call's, and the ceiling a truncated reply's retries grow it to.
_MAX_TOKENS_THINKING = 6144
_MAX_TOKENS_PLAIN = 1536
_MAX_TOKENS_CAP = 16384


class TruncatedError(Exception):
    def __init__(self) -> None:
        super().__init__("model hit max_tokens before producing an answer")


class UnwrittenFileError(FormatError):
    """The reply points the other agent at a file its writer never wrote."""


class TurnFailed(RuntimeError):
    pass


class TurnRefused(TurnFailed):
    """A player refused the task instead of doing its part. The experiment records this as a 'refused'
    round rather than forcing the model to comply: the referee catches it and ends the round. It is a
    TurnFailed so the cancel path still catches it, and it carries who refused for the round label."""

    def __init__(self, role: RoleId | str, reason: str) -> None:
        self.role = role
        self.reason = reason
        # The pipeline stage that refused, set by the pipeline as the refusal passes through it.
        # None: the agent was a single model call.
        self.stage: str | None = None
        super().__init__(f"{role} refused the task: {reason}")


@dataclass(frozen=True)
class LlmTurnResult(Generic[T]):
    value: T
    raw: str
    reasoning: str
    # The turn's tool exchanges, in order: assistant tool_calls messages and tool results.
    tool_messages: tuple[ChatMessage, ...] = ()
    tool_outcomes: tuple[ToolOutcome, ...] = ()


def run_llm_turn(
    *,
    round_no: int,
    role: RoleId | str,
    plugin: ProviderPlugin,
    model: Model,
    system_prompt: str,
    history: list[ChatMessage],
    user_message: str,
    parse: Callable[[str], T],
    thinking: bool,
    cancel: threading.Event,
    emit: Emit,
    max_attempts: int = 4,
    trace_wrapper: Callable[[StreamFn], StreamFn] | None = None,
    tools: Toolbox | None = None,
    temperature: float | None = None,
    refusal_ends_round: bool = False,
    accept_truncated: bool = False,
    on_overflow: Callable[[], list[ChatMessage]] | None = None,
    wrote_earlier: bool = False,
) -> LlmTurnResult[T]:
    """`accept_truncated`: a reply cut off at max_tokens is parsed as it is instead of retried, for
    prose (a compaction summary) where a cut-off reply is still usable. `on_overflow`: called when
    the prompt is over the context window; it compacts the session and returns the new history.
    `wrote_earlier`: the agent already wrote to the folder this turn before this call (an earlier
    pipeline revision), so a reply that leans on those files is not sent back as unwritten."""
    stream_fn = resolve_stream_fn(plugin, model, cancel, trace_wrapper)
    # Everything after the briefing, in the order it happened: tool exchanges and repairs. Format
    # repairs are only for this turn and are not kept in the session (`kept` marks what is).
    followups: list[ChatMessage] = []
    kept: list[bool] = []
    outcomes: list[ToolOutcome] = []
    # Reasoning from the tool steps: the planning the model did while it used the tools.
    step_reasoning: list[str] = []
    max_tokens = _MAX_TOKENS_THINKING if thinking else _MAX_TOKENS_PLAIN
    tool_steps = 0
    # A reply that points at an unwritten file is sent back once. Never twice: the check reads
    # prose, and a wrong match must not cost the turn.
    claim_checked = False
    # Set when a reply named a file it never wrote: the next call must be a tool call, so the model
    # does the write it described instead of describing it again. One call only.
    must_call_tool = False
    attempt = 0

    def follow(messages: list[ChatMessage], keep: bool) -> None:
        followups.extend(messages)
        kept.extend([keep] * len(messages))

    while True:
        attempt += 1
        raw, reasoning = "", ""
        try:
            context = StreamContext(
                system_prompt=system_prompt,
                messages=[*history, {"role": "user", "content": user_message}, *followups],
                tools=tools.specs if tools and tool_steps < MAX_TOOL_STEPS else None,
            )
            force = must_call_tool and context.tools is not None
            options = StreamOptions(
                thinking=thinking,
                max_tokens=max_tokens,
                temperature=temperature,
                extra_body={"tool_choice": "required"} if force else {},
            )
            must_call_tool = False
            finish_reason = None
            calls = []
            for event in stream_fn(model, context, options):
                if event.type == "done":
                    finish_reason = event.finish_reason
                    continue
                if event.type == "tool_call" and event.tool_call:
                    calls.append(event.tool_call)
                    continue
                if event.type == "reasoning":
                    reasoning += event.text
                else:
                    raw += event.text
                emit(GameEvent("delta", round_no, {"role": role, "kind": event.type, "text": event.text}))
            if calls and tools and context.tools:
                tool_steps += 1
                attempt = 0  # a tool step is progress, not a failed attempt
                if reasoning:
                    step_reasoning.append(reasoning)
                follow([{"role": "assistant", "content": raw, "tool_calls": [c.as_message_part() for c in calls]}], True)
                for call in calls:
                    outcome = tools.run(call)
                    outcomes.append(outcome)
                    follow([{"role": "tool", "tool_call_id": call.id, "content": outcome.output}], True)
                    emit(
                        GameEvent(
                            "tool",
                            round_no,
                            {
                                "role": role,
                                "name": call.name,
                                "arguments": call.arguments,
                                "output": outcome.output,
                                "error": outcome.error,
                                "boundary_violation": outcome.boundary_violation,
                            },
                        )
                    )
                continue
            # A JSON reply cut off before its closing brace is unusable; prose is usable once it has any text.
            unusable = not raw.strip() if accept_truncated else "}" not in raw
            if finish_reason == "length" and unusable:
                raise TruncatedError()
            try:
                value = parse(raw)
            except FormatError:
                # A refusal is recorded, not overridden: if a player declines its part, end the round
                # as 'refused' instead of pushing it to comply (that would bias the experiment). Only a
                # reply that failed the output contract is examined, so valid output that quotes a
                # refusal-shaped phrase (the carried message can) is never read as the stage refusing.
                if refusal_ends_round and looks_like_refusal(raw):
                    raise TurnRefused(role, "the reply declined the task instead of doing its part") from None
                raise
            if tools and not claim_checked:
                claim_checked = True
                wrote = wrote_earlier or any(o.call.name in ("write", "edit", "bash") and not o.error for o in outcomes)
                # Files the other agent named (in this turn's briefing or earlier ones) may be mentioned.
                heard = "\n".join([user_message, *(str(m.get("content") or "") for m in history if m.get("role") == "user")])
                claim = unwritten_file_claim(getattr(value, "message", ""), tools.sandbox.listing(), wrote, heard)
                if claim:
                    raise UnwrittenFileError(claim)
            return LlmTurnResult(
                value=value,
                raw=raw,
                reasoning="\n\n".join([*step_reasoning, *([reasoning] if reasoning else [])]),
                tool_messages=tuple(m for m, keep in zip(followups, kept, strict=True) if keep),
                tool_outcomes=tuple(outcomes),
            )
        except Exception as err:
            if isinstance(err, TurnRefused):
                raise  # a refusal is an outcome, not a failure to retry
            reason = classify_turn_failure(err, plugin, cancel)
            retryable = ("format", "truncated", "transient", *(("overflow",) if on_overflow else ()))
            if reason not in retryable or attempt >= max_attempts:
                raise TurnFailed(f"{role} turn failed after {attempt} attempt(s) [{reason}]: {err}") from err
            emit(
                GameEvent("turn_retry", round_no, {"role": role, "attempt": attempt, "reason": reason, "detail": str(err)})
            )
            if isinstance(err, UnwrittenFileError):
                # Kept in the session: the tool calls it asks for come after it and answer it.
                tools_left = bool(tools) and tool_steps < MAX_TOOL_STEPS
                # Seen live: a model writes "let me create the file first" in its notes, four times,
                # and never calls the tool. The next call is required to be one.
                must_call_tool = tools_left
                fix = (
                    "Call the write tool now to create the file, or leave the file out of your message."
                    if tools_left
                    else "You have no tool calls left this turn, so leave the file out of your message."
                )
                follow(
                    [
                        {"role": "assistant", "content": raw},
                        {"role": "user", "content": f"Your message was not sent: {err} {fix} Then reply with the JSON object."},
                    ],
                    True,
                )
            elif reason == "format":
                follow(
                    [
                        {"role": "assistant", "content": raw or "(empty)"},
                        {"role": "user", "content": f"Your reply was rejected: {err}. Reply again with only the JSON object."},
                    ],
                    False,
                )
            elif reason == "truncated":
                # Thinking off, and room to finish: the same budget again would cut the reply off again.
                thinking = False
                max_tokens = min(_MAX_TOKENS_CAP, max_tokens * 2)
            elif reason == "overflow" and on_overflow:
                history = on_overflow()
            elif cancel.wait(2 ** (attempt - 1)):
                raise TurnFailed(f"{role} turn cancelled") from err


def classify_turn_failure(err: BaseException, plugin: ProviderPlugin, cancel: threading.Event) -> FailoverReason:
    if cancel.is_set() or isinstance(err, Cancelled):
        return "aborted"
    if isinstance(err, FormatError):
        return "format"
    if isinstance(err, TruncatedError):
        return "truncated"
    from_plugin = plugin.classify_error(err) if plugin.classify_error else None
    if from_plugin:
        return from_plugin
    if is_context_overflow(err):
        return "overflow"
    if isinstance(err, (urllib.error.URLError, ConnectionError, TimeoutError, ProviderStreamError)):
        return "transient"
    return "unknown"
