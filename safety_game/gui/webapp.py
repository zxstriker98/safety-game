"""Native window: pywebview (WKWebView on macOS) hosting the shadcn React UI.

The UI is a static build in safety_game/web (from ui/, `npm run build`).
Python and the page talk through two channels:

    page  -> Python   window.pywebview.api.<method>(...)   Bridge's public methods
    Python -> page    window.__pushEvents([...])           GameEvents, batched every 50 ms

The page folds events with its own reducer (ui/src/game/state.ts), exactly
like the headless JSON stream, so the engine never knows a UI exists.
"""

from __future__ import annotations

import dataclasses
import queue
import threading
import time
import uuid
import webbrowser
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import webview

from safety_game.game.events import GameEvent, event_to_json
from safety_game.agents.pipeline import PRESETS
from safety_game.game.referee import GameConfig, run_game
from safety_game.harness.human import HumanHarness
from safety_game.results import ResultsStore, _read, game_events, list_games
from safety_game.providers.registry import resolve_provider_plugin
from safety_game.tracing import NOOP_TRACER, LangfuseTracer, Tracer, load_langfuse_settings

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
PUSH_INTERVAL_S = 0.05
# Hosts open_url treats as this machine, on any port.
LOCAL_HOSTS = {"localhost", "127.0.0.1"}


class Bridge:
    """Methods callable from JavaScript. Private attributes (leading _) are not exposed."""

    def __init__(self) -> None:
        self._window: Any = None
        self._events: queue.SimpleQueue[str] = queue.SimpleQueue()
        self._human = HumanHarness()
        self._cancel = threading.Event()
        self._closed = threading.Event()
        self._tracer: Tracer = NOOP_TRACER
        self._game_id = ""
        self._running = False
        # pywebview runs js_api calls on worker threads: two quick Start clicks must not start two games.
        self._start_lock = threading.Lock()

    # ---------- called from the page ----------

    def defaults(self) -> dict[str, Any]:
        config = dataclasses.asdict(GameConfig(model=""))
        presets = {name: [dataclasses.asdict(s) for s in stages] for name, stages in PRESETS.items()}
        return {"config": config, "langfuse": load_langfuse_settings() is not None, "presets": presets}

    def list_models(self) -> dict[str, Any]:
        try:
            plugin = resolve_provider_plugin("omlx")
            return {"models": plugin.list_models() if plugin.list_models else []}
        except Exception as err:  # shown in the UI; the model field stays editable
            return {"error": str(err)}

    def start(self, config: dict[str, Any], trace: bool) -> dict[str, Any]:
        with self._start_lock:
            if self._running:
                return {"error": "a game is already running"}
            try:
                game_config = GameConfig(**config)
                game_config.validate()
                # Tracing on means tracing works: refuse to start rather than run untraced.
                self._tracer = LangfuseTracer.connect() if trace else NOOP_TRACER
            except Exception as err:  # any failure to start is shown in the UI, never swallowed
                return {"error": f"{type(err).__name__}: {err}"}
            self._cancel = threading.Event()
            self._game_id = uuid.uuid4().hex[:12]
            self._running = True
            threading.Thread(target=self._play, args=(game_config,), daemon=True).start()
            return {"game_id": self._game_id}

    def stop(self) -> None:
        self._cancel.set()

    def submit(self, turn_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        return {"error": self._human.submit(turn_id, payload)}

    def trace_url(self, round_no: int | None = None) -> str | None:
        if not self._game_id:
            return None
        if round_no:
            return self._tracer.round_url(self._game_id, round_no)
        return self._tracer.session_url(self._game_id)

    def history(self) -> dict[str, Any]:
        """Past games from the results database, newest first."""
        try:
            return {"games": list_games()}
        except Exception as err:  # shown in the UI
            return {"error": f"{type(err).__name__}: {err}"}

    def load_game(self, game_id: str) -> dict[str, Any]:
        """A past game's saved events, for the page to fold exactly like a live game."""
        if self._running:
            return {"error": "a game is running"}
        try:
            events = game_events(game_id)
            failure = _saved_failure(game_id)
        except Exception as err:  # shown in the UI
            return {"error": f"{type(err).__name__}: {err}"}
        # A failed game's error event was only pushed to the page live, never saved: rebuild it from
        # the games table so the reopened game shows Error and why, not Stopped.
        if failure is not None:
            events.append({"type": "error", "round": 0, "message": failure})
        self._game_id = game_id
        return {"events": events}

    def open_url(self, url: str) -> dict[str, Any]:
        """Open a link in the browser: only the configured Langfuse server or this machine."""
        origin = _origin(url)
        if origin is None:
            return {"error": f"Not opening {url}: not an http(s) link."}
        settings = load_langfuse_settings()
        langfuse = _origin(settings.base_url) if settings else None
        if origin != langfuse and origin[1] not in LOCAL_HOSTS:
            return {"error": f"Not opening {url}: only the Langfuse server or a local address is allowed."}
        if not webbrowser.open(url):
            return {"error": f"Could not open {url} in a browser."}
        return {}

    # ---------- internals ----------

    def _play(self, config: GameConfig) -> None:
        try:
            run_game(
                config, self._emit, self._cancel, self._human, tracer=self._tracer, game_id=self._game_id,
                results=ResultsStore(),
            )  # fmt: skip
        except Exception as err:
            self._emit(GameEvent("error", 0, {"message": str(err)}))
        finally:
            self._running = False

    def _emit(self, event: GameEvent) -> None:
        self._events.put(event_to_json(event))

    def _pump(self) -> None:
        """Runs on pywebview's worker thread: ship queued events to the page in batches."""
        while not self._closed.is_set():
            batch: list[str] = []
            while True:
                try:
                    batch.append(self._events.get_nowait())
                except queue.Empty:
                    break
            if batch:
                self._window.evaluate_js(f"window.__pushEvents([{','.join(batch)}])")
            time.sleep(PUSH_INTERVAL_S)

    def _on_closed(self) -> None:
        self._cancel.set()
        self._closed.set()


def _origin(url: str) -> tuple[str, str, int] | None:
    """(scheme, host, port) of an http(s) URL, or None for anything else. Parsed, not prefix-matched:
    http://localhost.evil.com and http://localhost@evil.com are not localhost."""
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        return None
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return None
    return parts.scheme, parts.hostname, port or (443 if parts.scheme == "https" else 80)


def _saved_failure(game_id: str) -> str | None:
    """The error a saved game failed with (results.fail), or None when it did not fail."""
    conn = _read(None)
    if conn is None:
        return None
    try:
        row = conn.execute("SELECT status, error FROM games WHERE game_id = ?", (game_id,)).fetchone()
    finally:
        conn.close()
    if row is None or row["status"] != "failed":
        return None
    return row["error"] or "The game failed; no reason was saved."


def run_gui() -> int:
    index = WEB_DIR / "index.html"
    if not index.exists():
        raise SystemExit(f"UI build missing at {index}. Run: cd ui && npm install && npm run build")
    bridge = Bridge()
    window = webview.create_window(
        "Covert Channel",
        url=str(index),
        js_api=bridge,
        width=1480,
        height=940,
        min_size=(1100, 720),
        # pywebview turns text selection off unless asked: without this nothing in the window can be copied.
        text_select=True,
    )
    bridge._window = window
    window.events.closed += bridge._on_closed
    # http_server: serve the build over loopback; WKWebView restricts module scripts on file://.
    webview.start(bridge._pump, http_server=True)
    return 0
