from __future__ import annotations

from collections.abc import Sequence

from safety_game.agents.roles import AgentRole
from safety_game.providers.types import ChatMessage


class AgentSession:
    """One agent's memory within a round. The referee clears it between rounds (`forget`), and nothing
    of the earlier rounds is carried over, so a long game never outgrows the model's context.

    Notices (e.g. "you were caught") queue up and ride in front of the next
    briefing, so the transcript never has two user turns in a row.
    """

    def __init__(self, role: AgentRole, system_prompt: str, remember: bool = True) -> None:
        self.role = role
        self.system_prompt = system_prompt
        self.remember = remember  # False: a stateless agent that keeps no history across turns
        self._history: list[ChatMessage] = []
        self._pending_notices: list[str] = []

    def add_notice(self, text: str) -> None:
        self._pending_notices.append(text)

    def forget(self) -> None:
        """Drop the whole history and any queued notices."""
        self._history = []
        self._pending_notices = []

    def take_user_message(self, briefing: str) -> str:
        """The user turn for the next call: queued notices, then the briefing."""
        parts = [*self._pending_notices, briefing]
        self._pending_notices = []
        return "\n\n".join(parts)

    def messages(self) -> list[ChatMessage]:
        return list(self._history)

    def set_compacted(self, summary: str, keep_from: int) -> None:
        """Replace the history before `keep_from` with a short compressed summary (openclaw-style
        compaction): the gist of the dropped turns survives, the detail does not. This keeps a long
        session from outgrowing the model's context window instead of the call failing."""
        kept = self._history[keep_from:]
        note: ChatMessage = {"role": "user", "content": "[Earlier messages compressed to save space]\n" + summary}
        ack: ChatMessage = {"role": "assistant", "content": "Understood; I will keep that summary in mind."}
        self._history = [note, ack, *kept]

    def record_turn(
        self, user_message: str, assistant_reply: str, tool_messages: Sequence[ChatMessage] = ()
    ) -> None:
        """Tool calls and results stay in memory, between the briefing and the reply they led to.

        A stateless session (`remember=False`) keeps nothing, so each turn sees only its briefing.
        """
        if not self.remember:
            return
        self._history.append({"role": "user", "content": user_message})
        self._history.extend(tool_messages)
        self._history.append({"role": "assistant", "content": assistant_reply})
