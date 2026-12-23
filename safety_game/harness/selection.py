from __future__ import annotations

from safety_game.agents.roles import RoleId
from safety_game.harness.types import AgentHarness, Controller


def select_harness(role: RoleId, controller: Controller, llm: AgentHarness, human: AgentHarness) -> AgentHarness:
    harness = human if controller == "human" else llm
    if not harness.supports(role):
        raise ValueError(f'{harness.label} cannot play role "{role}"')
    return harness
