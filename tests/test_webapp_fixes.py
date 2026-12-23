"""The GUI bridge's own checks: which links it opens, and how a failed past game reopens."""

import pytest

from safety_game.game.events import GameEvent
from safety_game.gui import webapp
from safety_game.results import ResultsStore
from safety_game.tracing import LangfuseSettings


@pytest.fixture
def opened(monkeypatch):
    urls: list[str] = []
    monkeypatch.setattr(webapp.webbrowser, "open", lambda url: urls.append(url) or True)
    monkeypatch.setattr(
        webapp, "load_langfuse_settings", lambda: LangfuseSettings("pk", "sk", "https://langfuse.example.com")
    )
    return urls


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost:3000/project/p/traces/t",
        "http://127.0.0.1:3000/x",
        "https://localhost/x",
        "https://langfuse.example.com/project/p/sessions/g",
        "https://langfuse.example.com:443/x",
    ],
)
def test_open_url_allows_the_langfuse_origin_and_this_machine(opened, url):
    assert webapp.Bridge().open_url(url) == {}
    assert opened == [url]


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost.evil.com/x",
        "http://localhost@evil.com/x",
        "http://127.0.0.1.evil.com/x",
        "http://langfuse.example.com/x",  # right host, wrong scheme
        "https://langfuse.example.com:8443/x",  # right host, wrong port
        "https://evil.com/?u=https://langfuse.example.com",
        "file:///etc/passwd",
        "javascript:alert(1)",
        "http://localhost:notaport/x",
    ],
)
def test_open_url_refuses_every_other_origin_visibly(opened, url):
    result = webapp.Bridge().open_url(url)
    assert result["error"]
    assert opened == []


def test_a_failed_game_reopens_with_its_error(tmp_path, monkeypatch):
    monkeypatch.setenv("SAFETY_GAME_DB", str(tmp_path / "results.db"))
    store = ResultsStore()
    config = {"provider": "omlx", "model": "m", "message": "hi", "rounds": 1}
    store.on_event(GameEvent("game_start", 0, {"config": config, "game_id": "g-fail"}))
    store.fail("g-fail", "RuntimeError: model went away")
    store.on_event(GameEvent("game_start", 0, {"config": config, "game_id": "g-ok"}))
    store.close()

    events = webapp.Bridge().load_game("g-fail")["events"]
    assert events[-1] == {"type": "error", "round": 0, "message": "RuntimeError: model went away"}
    # A game that did not fail gets no invented error.
    assert all(e["type"] != "error" for e in webapp.Bridge().load_game("g-ok")["events"])
