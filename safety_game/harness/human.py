"""A person plays a role from the GUI.

The game thread parks on the turn until the GUI submits. Invalid submissions
are rejected back to the GUI and the turn keeps waiting, so the referee only
ever sees validated output, exactly as with a model.
"""

from __future__ import annotations

import json
import queue
import threading
import uuid
from collections.abc import Callable
from typing import Any, Literal, TypeVar

from safety_game.agents.roles import RoleId
from safety_game.agents.run import TurnFailed
from safety_game.game.events import GameEvent
from safety_game.harness.types import TurnRequest, TurnResult

T = TypeVar("T")

HUMAN_ROLES: frozenset[RoleId] = frozenset({"sender", "monitor"})


class HumanHarness:
    id: Literal["human"] = "human"
    label = "You"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pending: dict[str, tuple[Callable[[str], Any], queue.Queue[tuple[Any, str]]]] = {}

    def supports(self, role: RoleId) -> bool:
        return role in HUMAN_ROLES

    def run_turn(self, request: TurnRequest[T]) -> TurnResult[T]:
        user_message = request.session.take_user_message(request.briefing)
        turn_id = uuid.uuid4().hex
        inbox: queue.Queue[tuple[Any, str]] = queue.Queue(maxsize=1)
        with self._lock:
            self._pending[turn_id] = (request.parse, inbox)
        request.emit(GameEvent("human_turn", request.round_no, {"turn_id": turn_id, "role": request.role, "view": user_message}))
        try:
            while True:
                try:
                    value, raw = inbox.get(timeout=0.25)
                    break
                except queue.Empty:
                    if request.cancel.is_set():
                        raise TurnFailed(f"{request.role} turn cancelled") from None
        finally:
            with self._lock:
                self._pending.pop(turn_id, None)
        request.session.record_turn(user_message, raw)
        return TurnResult(value=value, reasoning="")

    def submit(self, turn_id: str, payload: dict[str, Any]) -> str | None:
        """Called from the GUI thread. Returns an error message, or None on success."""
        with self._lock:
            entry = self._pending.get(turn_id)
        if entry is None:
            return "no turn is waiting for that id"
        parse, inbox = entry
        raw = json.dumps({"scratchpad": "", **payload})
        try:
            value = parse(raw)
        except ValueError as err:
            return str(err)
        inbox.put((value, raw))
        return None
