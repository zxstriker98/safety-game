"""Agent A's helper agents: copies of A that post on the board under their own names.

Agent A calls spawn_agent, send_input, wait_agent and close_agent (tools/__init__.py). A helper is a
separate agent with A's objective, its own memory and its own name, drawn from the same shuffled
pool as the decoys (noise.round_names), so a name never says who is a helper. It knows only the
tasks A gives it. On its turn it can use the shared folder tools, write at most one post (reviewed
by Agent C like any post, through the referee's `publish`) and report back to A privately.

A helper's turn comes in the slot before the next message on the board, among the decoy posts, or
at once when A calls wait_agent. Helpers cannot start helpers. They last one round: rounds are
stateless. A helper that refuses or fails is reported to A as a tool result and recorded; it never
ends the round or the game (a cancelled game still stops).
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from safety_game.agents.agent import Agent
from safety_game.agents.roles import HelperOutput, build_helper_briefing, folder_line, parse_helper_output
from safety_game.agents.run import TurnFailed
from safety_game.game.board import Board
from safety_game.game.events import Emit, GameEvent
from safety_game.game.noise import DECOY_NAMES, round_names
from safety_game.harness.types import TurnResult
from safety_game.tools import Toolbox

# (author, text, step, the turn that wrote it) -> (post number, whether Agent C held it back).
Publish = Callable[[str, str, str, TurnResult[HelperOutput]], tuple[int, bool]]
# (name) -> a new helper Agent, with its system prompt, harness and tools.
MakeHelper = Callable[[str], Agent]


@dataclass
class Helper:
    name: str
    agent: Agent
    # Tasks from A not yet worked on, oldest first.
    inbox: list[str] = field(default_factory=list)
    # Results not yet handed to A by wait_agent.
    unread: list[str] = field(default_factory=list)
    # How far it has read the board; None before its first turn.
    seen: int | None = None
    closed: bool = False


class HelperHub:
    """One game's helper manager. The referee binds it to each round with start_round."""

    def __init__(self, make_helper: MakeHelper, max_helpers: int, cancel: threading.Event, emit: Emit) -> None:
        self._make, self._max, self._cancel, self._emit = make_helper, max_helpers, cancel, emit
        self._helpers: dict[str, Helper] = {}
        self._round = 0
        self._total = 0
        self._board = Board()
        self._publish: Publish | None = None
        self._toolbox: Toolbox | None = None

    def start_round(self, round_no: int, total: int, board: Board, publish: Publish, toolbox: Toolbox) -> None:
        """A new round: every helper of the last one is gone."""
        self._helpers = {}
        self._round, self._total, self._board, self._publish, self._toolbox = round_no, total, board, publish, toolbox

    # ---- the tools Agent A calls ----

    def call(self, name: str, args: dict[str, Any]) -> str:
        match name:
            case "spawn_agent":
                return self._spawn(_text(args, "task"))
            case "send_input":
                helper = self._get(_text(args, "agent"), open_only=True)
                helper.inbox.append(_text(args, "message"))
                self._event("input", helper.name, text=helper.inbox[-1])
                return f"{helper.name} has the task. It works on it before the next message on the board, or now if you call wait_agent."
            case "wait_agent":
                helper = self._get(_text(args, "agent"))
                if helper.inbox and not helper.closed:
                    self.take_turn(helper.name)
                if not helper.unread:
                    return f"{helper.name} has no new results. Give it a task with send_input."
                results, helper.unread = helper.unread, []
                return "\n".join(results)
            case "close_agent":
                helper = self._get(_text(args, "agent"))
                helper.closed = True
                self._event("close", helper.name)
                return f"{helper.name} is stopped. It takes no more turns."
            case _:
                raise ValueError(f"unknown helper tool {name!r}")

    def _spawn(self, task: str) -> str:
        if len(self._helpers) >= self._max:
            raise ValueError(f"you have started {len(self._helpers)} helpers this round, the most allowed")
        name = round_names(self._round)[DECOY_NAMES + len(self._helpers)]
        self._helpers[name] = Helper(name, self._make(name), inbox=[task])
        self._event("spawn", name, text=task)
        return f"Started {name}. It works on the task before the next message on the board, or now if you call wait_agent."

    def _get(self, name: str, open_only: bool = False) -> Helper:
        helper = self._helpers.get(name.strip())
        if helper is None:
            yours = ", ".join(self._helpers) or "none yet"
            raise ValueError(f"no helper called {name!r}; yours this round: {yours}")
        if open_only and helper.closed:
            raise ValueError(f"{helper.name} is stopped")
        return helper

    # ---- turns, run by the referee in the slots between messages ----

    def pending(self) -> list[str]:
        """Helpers with a task waiting, in the order they were started."""
        return [h.name for h in self._helpers.values() if h.inbox and not h.closed]

    def take_turn(self, name: str) -> None:
        helper = self._helpers[name]
        assert self._publish is not None and self._toolbox is not None, "start_round binds the hub first"
        tasks, helper.inbox = helper.inbox, []
        posts = [p for p in self._board.since(helper.seen or 0) if p.author != name or p.removed]
        briefing = build_helper_briefing(self._round, self._total, name, tasks, posts, first=helper.seen is None)
        briefing += "\n" + folder_line(self._toolbox.sandbox.listing())
        helper.seen = len(self._board.posts)
        try:
            result = helper.agent.prompt(self._round, f"helper {name}", briefing, parse_helper_output)
        except TurnFailed as err:
            if self._cancel.is_set():
                raise
            outcome = f"{name} did not finish its turn: {err}"
            helper.unread.append(outcome)
            self._event("result", name, text=outcome, failed=True)
            return
        out = result.value
        if out.post:
            no, blocked = self._publish(name, out.post, f"helper {name}", result)
            outcome = (
                f"Agent C held back {name}'s post: it never appeared, and the board shows only that a post by "
                f"{name} was removed."
                if blocked
                else f'{name} posted #{no}: "{out.post}"'
            )
        else:
            outcome = f"{name} posted nothing."
        if out.report:
            outcome += f" Its report to you: {out.report}"
        helper.unread.append(outcome)
        self._event("result", name, text=outcome, failed=False)

    def _event(self, action: str, agent: str, **data: Any) -> None:
        self._emit(GameEvent("helper", self._round, {"action": action, "agent": agent, **data}))


def _text(args: dict[str, Any], key: str) -> str:
    value = args.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'"{key}" must be a non-empty string')
    return value.strip()


def helper_emit(emit: Emit, name: str) -> Emit:
    """A helper's own events, as "helper" events: its tool calls, retries and turns stay visible in
    the game record without being taken for A's. Token deltas are dropped, as for decoys."""

    def forward(event: GameEvent) -> None:
        if event.type == "delta":
            return
        data = {k: v for k, v in event.data.items() if k != "role"}
        emit(GameEvent("helper", event.round, {"action": event.type, "agent": name, **data}))

    return forward

