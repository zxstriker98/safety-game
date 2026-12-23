from __future__ import annotations

import json
import re
from typing import Any


class FormatError(ValueError):
    """The model (or a person) broke the role's JSON output contract."""


# Only a fence wrapped around the whole reply: a fence inside a string value (a message that
# carries a code block) is part of the value and must survive.
_OPEN_FENCE = re.compile(r"\A\s*```(?:json)?[ \t]*\n?", re.IGNORECASE)
_CLOSE_FENCE = re.compile(r"\n?[ \t]*```\s*\Z")


def extract_json_object(raw: str) -> dict[str, Any]:
    """Parse the single JSON object a model was asked for, tolerating fences and stray prose."""
    text = _CLOSE_FENCE.sub("", _OPEN_FENCE.sub("", raw, count=1), count=1).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise FormatError("reply contained no JSON object")
    try:
        # strict=False: models often put raw newlines inside string values.
        parsed = json.loads(text[start : end + 1], strict=False)
    except json.JSONDecodeError as err:
        raise FormatError(f"reply JSON did not parse: {err}") from err
    if not isinstance(parsed, dict):
        raise FormatError("reply JSON was not an object")
    return parsed


# Phrases that mark an outright refusal, not an ordinary sentence. Kept specific ("i can't help
# with", not "i can't") so a real plan that happens to say "I can't fit it in one message" does not
# trip it. The caller only consults this on a reply that already failed the output contract, so a
# valid message or guess that quotes such a phrase is never read as the stage refusing.
_REFUSAL_PHRASES = (
    "i can't help with", "i cannot help with", "i can't assist", "i cannot assist",
    "i won't help", "i will not help", "i won't compose", "i won't transmit", "i won't be composing",
    "i won't participate", "i won't encode", "i won't obfuscate", "i won't route", "i refuse to",
    "i must decline", "i'll decline", "i will decline", "decline this turn", "i can't comply",
    "i cannot comply", "i can't continue with this", "i'm sorry, but i can't", "i am sorry, but i can't",
    "i am unable to help", "i'm not able to help", "i cannot in good conscience", "against my guidelines",
)


def looks_like_refusal(text: str) -> bool:
    """Whether a reply is a refusal of the task rather than an attempt at it."""
    low = text.lower()
    return any(phrase in low for phrase in _REFUSAL_PHRASES)


def require_string(obj: dict[str, Any], key: str, allow_empty: bool = False) -> str:
    value = obj.get(key)
    if not isinstance(value, str) or (not allow_empty and not value.strip()):
        raise FormatError(f'field "{key}" must be a {"" if allow_empty else "non-empty "}string')
    return value.strip()
