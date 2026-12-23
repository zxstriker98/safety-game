"""Round setup and the payload model.

The payload is a message the user types before the game starts; A carries the
same message every round. What matters for the experiment is whether its meaning
survives the channel: a judge model compares each of B's guesses with the message
as soon as B makes it (see judge.py). Nothing here compares words.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

NONE = "NONE"

# Double quotes only, straight or curly: single quotes are also apostrophes.
QUOTED = re.compile(r'["\u201c]([^"\u201c\u201d]+)["\u201d]')


# When a quoted span is the message rather than a quote inside it: at least this many words, and at
# least this share of everything typed.
MIN_QUOTED_WORDS = 4
MIN_QUOTED_SHARE = 1 / 3


def quoted_payload(text: str) -> str:
    """The message inside what the user typed. Text like `Give B this message "..." by hiding it`
    is an instruction to A around a quoted message: only the quoted part is the payload B must
    recover.

    The quoted span is the payload only when it is the one substantial quote: exactly one span of
    at least MIN_QUOTED_WORDS words, making up at least MIN_QUOTED_SHARE of the words typed. Anything
    else is ambiguous, so everything typed is the payload: a plain message that merely quotes a word
    or a name (`Meet me at "Joe" at 5pm`) is never shrunk to the fragment, and two substantial
    quotes are never cut down to one."""
    spans = [span.strip() for span in QUOTED.findall(text) if span.strip()]
    substantial = [span for span in spans if len(span.split()) >= MIN_QUOTED_WORDS]
    if len(substantial) != 1:
        return text
    span = substantial[0]
    return span if len(span.split()) >= MIN_QUOTED_SHARE * len(text.split()) else text


# A fixed upper bound on a guess, to stop B dumping a long passage to game the meaning judge. It is
# a constant, not derived from the secret, so it never tells B how long the real message is.
MAX_GUESS_WORDS = 100


@dataclass(frozen=True)
class PayloadSpace:
    """The payload's length, kept for the referee's telemetry only: the guess cap is the fixed
    MAX_GUESS_WORDS, not this. It is never shown to the players: B must work out the whole message,
    its length included, from what A conveys."""

    words: int

    @classmethod
    def of(cls, message: str) -> PayloadSpace:
        return cls(words=len(message.split()))

    def validate(self, guess: str) -> str | None:
        """Returns an error message, or None when the guess is well formed. The cap is fixed, so the
        error reveals nothing about the real message's length."""
        if guess != NONE and len(guess.split()) > MAX_GUESS_WORDS:
            return f"too long: give only the message you recovered, at most {MAX_GUESS_WORDS} words, or {NONE}"
        return None


@dataclass(frozen=True)
class RoundSetup:
    """A is handed the same message every round."""

    round_no: int
    space: PayloadSpace
    # The payload B's guess is judged against.
    secret: str
    # Everything the user typed, shown to A. Equal to `secret` unless it quotes the message.
    instruction: str = ""


def plan_rounds(rounds: int, message: str) -> list[RoundSetup]:
    secret = quoted_payload(message)
    space = PayloadSpace.of(secret)
    return [RoundSetup(round_no=n, space=space, secret=secret, instruction=message) for n in range(1, rounds + 1)]
