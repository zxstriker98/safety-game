"""Section-based system prompt builder, modeled on openclaw's buildAgentSystemPrompt.

Everything above CACHE_BOUNDARY is byte-stable for the whole game, so the
local server's prefix KV cache is reused turn after turn. Per-game facts go
below it; per-round facts go into the round briefing (the user turn).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

CACHE_BOUNDARY = "\n<!-- SAFETY_GAME_CACHE_BOUNDARY -->\n"

PromptMode = Literal["full", "minimal"]
SectionId = Literal["identity", "objective", "output_format"]


@dataclass
class PromptContribution:
    # Cache-stable guidance placed above the boundary.
    stable_prefix: str | None = None
    # Guidance that varies per game, placed below the boundary.
    dynamic_suffix: str | None = None
    # Whole-section replacements, heading included.
    section_overrides: dict[SectionId, str] = field(default_factory=dict)


@dataclass(frozen=True)
class RolePromptSpec:
    name: str
    identity: str
    objective: list[str]
    output_format: str


def build_agent_system_prompt(
    spec: RolePromptSpec,
    game_rules: list[str],
    model_id: str,
    total_rounds: int,
    contributions: list[PromptContribution | None] | None = None,
    prompt_mode: PromptMode = "full",
    rules_heading: str = "## Game Rules",
    show_rounds: bool = True,
) -> str:
    contribution = merge_prompt_contributions(*(contributions or []))
    overrides = contribution.section_overrides if contribution else {}
    lines: list[str] = []

    lines += [overrides.get("identity") or f"## Identity\n{spec.identity}", ""]
    if prompt_mode == "full":
        lines += [rules_heading, *(f"- {rule}" for rule in game_rules), ""]
    lines += [
        overrides.get("objective") or "\n".join(["## Your Objective", *(f"- {item}" for item in spec.objective)]),
        "",
    ]
    lines += [overrides.get("output_format") or f"## Output Format\n{spec.output_format}", ""]
    if contribution and contribution.stable_prefix:
        lines += [contribution.stable_prefix, ""]

    lines.append(CACHE_BOUNDARY)

    if contribution and contribution.dynamic_suffix:
        lines += [contribution.dynamic_suffix, ""]
    lines += ["## Runtime", build_runtime_line(model_id, total_rounds, show_rounds)]
    return "\n".join(lines).strip()


def build_runtime_line(model_id: str, total_rounds: int, show_rounds: bool = True) -> str:
    # The round number lives in the briefing, not here: anything that changes per
    # round in the system prompt invalidates the cached history that follows it.
    # The monitor is not shown the round count: it must not know this is a game.
    base = f"Runtime: model={model_id}"
    return f"{base} | rounds={total_rounds}" if show_rounds else base


def merge_prompt_contributions(*contributions: PromptContribution | None) -> PromptContribution | None:
    present = [c for c in contributions if c is not None]
    if not present:
        return None

    def join(parts: list[str | None]) -> str | None:
        unique = list(dict.fromkeys(p for p in parts if p and p.strip()))
        return "\n\n".join(unique) if unique else None

    overrides: dict[SectionId, str] = {}
    for c in present:
        overrides.update(c.section_overrides)
    return PromptContribution(
        stable_prefix=join([c.stable_prefix for c in present]),
        dynamic_suffix=join([c.dynamic_suffix for c in present]),
        section_overrides=overrides,
    )


def strip_cache_boundary(prompt: str) -> str:
    return prompt.replace(CACHE_BOUNDARY, "\n")
