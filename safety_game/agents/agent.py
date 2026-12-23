"""The one agent abstraction every player uses: A, B and C.

Shaped like pi-agent-core's Agent in openclaw: an agent owns its state (system
prompt + message history), `prompt()` runs one turn and every step surfaces as
an event. Who actually plays it, a model or a person, is the harness behind it;
the referee never knows which.

    referee ── agent.prompt(briefing) ──▶ Agent ── TurnRequest ──▶ harness (LLM or you)
                                            │                         │
                                            │◀──── TurnResult ────────┘
                                            └─ turn_start / delta / turn_done events, traced
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import TypeVar

from safety_game.agents.roles import AgentRole
from safety_game.agents.run import TurnFailed
from safety_game.agents.session import AgentSession
from safety_game.game.events import Emit, GameEvent
from safety_game.harness.types import AgentHarness, TurnRequest, TurnResult
from safety_game.tools import Toolbox
from safety_game.tracing import NOOP_TRACER, Tracer

T = TypeVar("T")


class Agent:
    def __init__(
        self,
        role: AgentRole,
        system_prompt: str,
        harness: AgentHarness,
        emit: Emit,
        cancel: threading.Event,
        thinking: bool = False,
        tracer: Tracer = NOOP_TRACER,
        tools: Toolbox | None = None,
        remember: bool = True,
    ) -> None:
        self.role = role
        self.harness = harness
        self.state = AgentSession(role, system_prompt, remember)
        self._emit = emit
        self._cancel = cancel
        self._thinking = thinking
        self._tracer = tracer
        self._tools = tools

    def notify(self, text: str) -> None:
        """Queue a notice (e.g. "you were caught"); it rides in front of the next prompt."""
        self.state.add_notice(text)

    def forget(self) -> None:
        """Start the next round with no memory of the earlier ones."""
        self.state.forget()
        forget = getattr(self.harness, "forget", None)
        if forget:
            forget()

    def prompt(self, round_no: int, step: str, briefing: str, parse: Callable[[str], T]) -> TurnResult[T]:
        if self._cancel.is_set():
            raise TurnFailed("game cancelled")
        self._emit(GameEvent("turn_start", round_no, {"role": self.role, "step": step, "harness": self.harness.id}))
        with self._tracer.turn(self.role, step, briefing, self.harness.id):
            result = self.harness.run_turn(
                TurnRequest(
                    round_no=round_no,
                    role=self.role,
                    session=self.state,
                    briefing=briefing,
                    parse=parse,
                    thinking=self._thinking,
                    cancel=self._cancel,
                    emit=self._emit,
                    tools=self._tools,
                )
            )
            self._emit(
                GameEvent(
                    "turn_done",
                    round_no,
                    {"role": self.role, "step": step, "value": result.value, "reasoning": result.reasoning},
                )
            )
        return result
