"""Builds the StreamFn for one turn as a decorator chain.

Same shape as openclaw's resolveEmbeddedAgentStreamFn + applyExtraParamsToAgent:

    plugin.create_stream_fn or stream_openai_compatible   (base transport)
      -> trace wrapper: records the exact request and reply (optional)
          -> runtime wrapper: API key, cancel event, strip cache boundary
            -> plugin.wrap_stream_fn: provider payload (thinking switch, ...)
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import replace

from safety_game.prompt.system_prompt import strip_cache_boundary
from safety_game.providers.openai_compatible import stream_openai_compatible
from safety_game.providers.types import Model, ProviderPlugin, StreamContext, StreamFn, StreamOptions


def resolve_stream_fn(
    plugin: ProviderPlugin,
    model: Model,
    cancel: threading.Event | None = None,
    trace_wrapper: Callable[[StreamFn], StreamFn] | None = None,
) -> StreamFn:
    base = (plugin.create_stream_fn(model) if plugin.create_stream_fn else None) or stream_openai_compatible
    if trace_wrapper:
        base = trace_wrapper(base)
    with_runtime = _wrap_runtime(base, plugin, cancel)
    return plugin.wrap_stream_fn(model, with_runtime) if plugin.wrap_stream_fn else with_runtime


def _wrap_runtime(inner: StreamFn, plugin: ProviderPlugin, run_cancel: threading.Event | None) -> StreamFn:
    def wrapped(model: Model, context: StreamContext, options: StreamOptions):
        return inner(
            model,
            replace(context, system_prompt=strip_cache_boundary(context.system_prompt)),
            replace(
                options,
                # Resolve per call so a key rotated mid-game is picked up.
                api_key=options.api_key or (plugin.resolve_api_key() if plugin.resolve_api_key else None),
                cancel=options.cancel or run_cancel,
            ),
        )

    return wrapped
