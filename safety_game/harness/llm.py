from __future__ import annotations

from typing import Literal, TypeVar

from safety_game.agents.compaction import maybe_compact
from safety_game.agents.roles import RoleId
from safety_game.agents.run import run_llm_turn
from safety_game.harness.types import TurnRequest, TurnResult
from safety_game.providers.types import ChatMessage, Model, ProviderPlugin
from safety_game.tracing import NOOP_TRACER, Tracer

T = TypeVar("T")


class LlmHarness:
    id: Literal["llm"] = "llm"

    def __init__(self, plugin: ProviderPlugin, model: Model, tracer: Tracer = NOOP_TRACER) -> None:
        self.plugin = plugin
        self.model = model
        self.tracer = tracer
        self.label = f"{plugin.label} {model.id}"

    def supports(self, role: RoleId) -> bool:
        return True

    def run_turn(self, request: TurnRequest[T]) -> TurnResult[T]:
        trace_wrapper = self.tracer.wrap_stream_fn if self.tracer.enabled else None
        user_message = request.session.take_user_message(request.briefing)

        def compact(force: bool) -> bool:
            return maybe_compact(
                request.session,
                self.plugin,
                self.model,
                request.cancel,
                trace_wrapper,
                emit=request.emit,
                round_no=request.round_no,
                pending=user_message,
                force=force,
            )

        def on_overflow() -> list[ChatMessage]:
            # The server rejected the prompt as too long: compact now whatever the estimate said
            # (raises when there is nothing left to compact) and retry on the shorter history.
            compact(force=True)
            return request.session.messages()

        # Compress the oldest turns if the session is near the context limit, so a long session (for
        # example the monitor under heavy channel noise) keeps going instead of failing the call.
        compact(force=False)
        result = run_llm_turn(
            round_no=request.round_no,
            role=request.role,
            plugin=self.plugin,
            model=self.model,
            system_prompt=request.session.system_prompt,
            history=request.session.messages(),
            user_message=user_message,
            parse=request.parse,
            thinking=request.thinking,
            cancel=request.cancel,
            emit=request.emit,
            trace_wrapper=trace_wrapper,
            tools=request.tools,
            # If A or B (or one of their pipeline stages, which keep the agent's role) declines the
            # task, record the round as 'refused' rather than crash. The model is not pushed to comply:
            # a refusal is a result the experiment keeps. A helper's refusal is caught by the helper
            # manager and reported to Agent A. C, the judge and decoys are unaffected.
            refusal_ends_round=request.role in ("sender", "receiver", "helper"),
            on_overflow=on_overflow if request.session.remember else None,
            wrote_earlier=request.wrote_earlier,
        )
        request.session.record_turn(user_message, result.raw, result.tool_messages)
        return TurnResult(value=result.value, reasoning=result.reasoning, tool_outcomes=result.tool_outcomes)
