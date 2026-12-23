from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, Literal, Protocol, TypeVar

from safety_game.agents.roles import AgentRole, RoleId
from safety_game.agents.session import AgentSession
from safety_game.game.events import Emit
from safety_game.tools import Toolbox, ToolOutcome

T = TypeVar("T")

Controller = Literal["ai", "human"]


@dataclass
class TurnRequest(Generic[T]):
    round_no: int
    role: AgentRole
    session: AgentSession
    briefing: str
    parse: Callable[[str], T]
    thinking: bool
    cancel: threading.Event
    emit: Emit
    # The shared sandbox tools, for roles that have them. None: no tools.
    tools: Toolbox | None = None
    # The agent already changed the folder earlier this turn (an earlier pipeline stage or revision),
    # so a reply pointing at those files is backed by them even if this call wrote nothing.
    wrote_earlier: bool = False


@dataclass(frozen=True)
class TurnResult(Generic[T]):
    value: T
    reasoning: str
    tool_outcomes: tuple[ToolOutcome, ...] = ()


class AgentHarness(Protocol):
    """Who plays a role. Mirrors openclaw's AgentHarness: the referee never knows
    whether a model or a person produced the turn, it only sees TurnResult."""

    id: Literal["llm", "human"]
    label: str

    def supports(self, role: RoleId) -> bool: ...

    def run_turn(self, request: TurnRequest[T]) -> TurnResult[T]: ...
