from __future__ import annotations

from safety_game.providers.types import ProviderPlugin

_providers: dict[str, ProviderPlugin] = {}


def register_provider(plugin: ProviderPlugin) -> None:
    if plugin.id in _providers:
        raise ValueError(f'provider "{plugin.id}" is already registered')
    _providers[plugin.id] = plugin


def resolve_provider_plugin(provider_id: str) -> ProviderPlugin:
    plugin = _providers.get(provider_id)
    if plugin is None:
        raise KeyError(f'unknown provider "{provider_id}"; registered: {", ".join(_providers)}')
    return plugin


def register_builtin_providers() -> None:
    from safety_game.providers.omlx import omlx_provider

    if omlx_provider.id not in _providers:
        register_provider(omlx_provider)
