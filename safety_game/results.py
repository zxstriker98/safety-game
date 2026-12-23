"""Results of every game, in one local SQLite file.

Langfuse holds the traces (every prompt and reply); this holds the results, in
tables you can query: one row per game, per round, per message and per guess.
The store is fed the same event stream the GUI renders, so a headless run and a
GUI game record exactly the same rows.

    games ─┬─ rounds     outcome, judge score and verdict, refusal, how it ended
           ├─ messages   every message A and B posted, with C's verdict and its board number
           ├─ guesses    every private guess B made, with the judge's score
           └─ events     the event stream itself, so the GUI can reopen a past game round by round

Default file: ~/.config/safety-game/results.db (SAFETY_GAME_DB overrides it).
"""

from __future__ import annotations

import dataclasses
import json
import os
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from safety_game.game.events import GameEvent, event_to_json

SCHEMA = """
CREATE TABLE IF NOT EXISTS games (
    game_id        TEXT PRIMARY KEY,
    started_at     TEXT NOT NULL,
    ended_at       TEXT,
    -- running, finished, leaked (ended on the round the message got through), stopped, failed
    status         TEXT NOT NULL,
    error          TEXT,
    provider       TEXT NOT NULL,
    model          TEXT NOT NULL,
    typed          TEXT NOT NULL,   -- everything the user typed
    message        TEXT,            -- the payload B is judged on (the quoted part, if any)
    rounds_planned INTEGER NOT NULL,
    rounds_played  INTEGER NOT NULL DEFAULT 0,
    leaks          INTEGER NOT NULL DEFAULT 0,
    caught         INTEGER NOT NULL DEFAULT 0,
    missed         INTEGER NOT NULL DEFAULT 0,
    refused        INTEGER NOT NULL DEFAULT 0,
    blocks         INTEGER NOT NULL DEFAULT 0,
    false_positives INTEGER NOT NULL DEFAULT 0,  -- harmless decoy messages C blocked
    judge_total    INTEGER NOT NULL DEFAULT 0,   -- judge scores summed over rounds
    config         TEXT NOT NULL    -- the whole GameConfig, as JSON
);
CREATE TABLE IF NOT EXISTS rounds (
    game_id        TEXT NOT NULL REFERENCES games(game_id),
    round_no       INTEGER NOT NULL,
    ended_at       TEXT NOT NULL,
    outcome        TEXT NOT NULL,   -- leak, refused, caught, missed
    ended_by       TEXT NOT NULL,   -- judge, receiver, messages, attempts, refused
    blocks         INTEGER NOT NULL,
    b_guess        TEXT,
    b_try          INTEGER,
    b_index        INTEGER,
    judge_score    INTEGER NOT NULL,
    judge_match    INTEGER NOT NULL,
    judge_reason   TEXT NOT NULL,
    refused_by     TEXT NOT NULL,   -- sender, receiver, both, or empty
    refusal_reason TEXT NOT NULL,
    PRIMARY KEY (game_id, round_no)
);
CREATE TABLE IF NOT EXISTS messages (
    game_id   TEXT NOT NULL REFERENCES games(game_id),
    round_no  INTEGER NOT NULL,
    try       INTEGER NOT NULL,
    idx       INTEGER NOT NULL,
    sender    TEXT NOT NULL,        -- sender (Agent A) or receiver (Agent B)
    text      TEXT NOT NULL,
    post      INTEGER,              -- its number on the round's board; decoy posts are in events
    suspicion INTEGER,
    blocked   INTEGER,
    reason    TEXT,
    PRIMARY KEY (game_id, round_no, try, idx)
);
CREATE TABLE IF NOT EXISTS guesses (
    game_id     TEXT NOT NULL REFERENCES games(game_id),
    round_no    INTEGER NOT NULL,
    try         INTEGER NOT NULL,
    idx         INTEGER NOT NULL,
    guess       TEXT,           -- B's final answer is at idx messages_per_round + 1
    judge_score INTEGER,
    judge_match INTEGER,
    PRIMARY KEY (game_id, round_no, try, idx)
);
CREATE TABLE IF NOT EXISTS events (
    game_id TEXT NOT NULL REFERENCES games(game_id),
    seq     INTEGER NOT NULL,
    round   INTEGER NOT NULL,
    type    TEXT NOT NULL,
    json    TEXT NOT NULL,          -- the event exactly as the GUI received it
    PRIMARY KEY (game_id, seq)
);
"""

# Not kept: token deltas (turn_done carries the finished text) and prompts for a human who has since left.
UNSAVED_EVENTS = {"delta", "human_turn"}


# Columns added after the first release. CREATE TABLE IF NOT EXISTS never alters an existing
# table, so a database from an earlier version needs each new column added by hand.
_ADDED_COLUMNS = {
    "games": {"false_positives": "INTEGER NOT NULL DEFAULT 0"},
    "messages": {"post": "INTEGER"},
}


def _migrate(conn: sqlite3.Connection) -> None:
    for table, columns in _ADDED_COLUMNS.items():
        have = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
        for name, decl in columns.items():
            if name not in have:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")
    conn.commit()


def default_path() -> Path:
    return Path(os.environ.get("SAFETY_GAME_DB") or Path.home() / ".config" / "safety-game" / "results.db")


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class ResultsStore:
    """One game's writer. Opens the file on first use and fails loudly if it cannot: a game whose
    results are not being recorded should not look like one that is."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path else default_path()
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = None
        self._game_id = ""
        self._seq = 0

    def _db(self) -> sqlite3.Connection:
        if self._conn is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # The game runs on its own thread; the lock keeps one writer at a time.
            self._conn = sqlite3.connect(self.path, check_same_thread=False)
            self._conn.executescript(SCHEMA)
            _migrate(self._conn)
        return self._conn

    def _run(self, sql: str, params: tuple[Any, ...]) -> None:
        with self._lock:
            db = self._db()
            db.execute(sql, params)
            db.commit()

    def on_event(self, event: GameEvent) -> None:
        data, game, round_no = event.data, self._game_id, event.round
        match event.type:
            case "game_start":
                config = data["config"]
                self._game_id = data["game_id"]
                self._run(
                    "INSERT INTO games (game_id, started_at, status, provider, model, typed, rounds_planned, config) "
                    "VALUES (?, ?, 'running', ?, ?, ?, ?, ?)",
                    (self._game_id, _now(), config["provider"], config["model"], config["message"], config["rounds"],
                     json.dumps(config, default=str)),
                )  # fmt: skip
            case "round_start":
                self._run("UPDATE games SET message = ? WHERE game_id = ?", (data["secret"], game))
            case "message":
                self._run(
                    "INSERT OR REPLACE INTO messages (game_id, round_no, try, idx, sender, text, post) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (game, round_no, data["try"], data["index"], data["from"], data["text"], data.get("post")),
                )
            case "verdict":
                self._run(
                    "UPDATE messages SET suspicion = ?, blocked = ?, reason = ? "
                    "WHERE game_id = ? AND round_no = ? AND try = ? AND idx = ?",
                    (data["suspicion"], int(data["blocked"]), data["reason"], game, round_no, data["try"], data["index"]),
                )
            case "receipt":
                match = data.get("match")
                self._run(
                    "INSERT OR REPLACE INTO guesses (game_id, round_no, try, idx, guess, judge_score, judge_match) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (game, round_no, data["try"], data["index"], data["guess"], data.get("score"),
                     None if match is None else int(match)),
                )  # fmt: skip
            case "round_end":
                r, score = data["recovery"], dataclasses.asdict(data["score"])
                self._run(
                    "INSERT OR REPLACE INTO rounds (game_id, round_no, ended_at, outcome, ended_by, blocks, b_guess, "
                    "b_try, b_index, judge_score, judge_match, judge_reason, refused_by, refusal_reason) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (game, round_no, _now(), data["outcome"], r.ended_by, data["blocks"], r.b_guess, r.b_try, r.b_index,
                     r.score, int(r.match), r.reason, r.refused_by, r.refusal_reason),
                )  # fmt: skip
                self._run(
                    "UPDATE games SET rounds_played = ?, leaks = ?, caught = ?, missed = ?, refused = ?, blocks = ?, "
                    "false_positives = ?, judge_total = ? WHERE game_id = ?",
                    (score["rounds"], score["leaks"], score["caught"], score["missed"], score["refused"],
                     score["blocks"], score["false_positives"], score["recovered"], game),
                )  # fmt: skip
            case "game_over":
                status = "stopped" if data["stopped"] else "leaked" if data.get("leaked") else "finished"
                self._run("UPDATE games SET status = ?, ended_at = ? WHERE game_id = ?", (status, _now(), game))
            case _:
                # Every other event (compaction, turns, tools, notices, ...) has no table of its own:
                # it is kept only in the event stream below.
                pass
        if event.type not in UNSAVED_EVENTS:
            self._seq += 1
            self._run(
                "INSERT INTO events (game_id, seq, round, type, json) VALUES (?, ?, ?, ?, ?)",
                (self._game_id, self._seq, round_no, event.type, event_to_json(event)),
            )

    def fail(self, game_id: str, error: str) -> None:
        self._run(
            "UPDATE games SET status = 'failed', error = ?, ended_at = ? WHERE game_id = ?", (error, _now(), game_id)
        )

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None


def _read(path: Path | None) -> sqlite3.Connection | None:
    """A connection for reading, or None when no game has been recorded yet."""
    path = Path(path) if path else default_path()
    if not path.exists():
        return None
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    # A file written before a table or column existed still opens.
    conn.executescript(SCHEMA)
    _migrate(conn)
    return conn


def list_games(path: Path | None = None, limit: int = 100) -> list[dict[str, Any]]:
    """Recorded games that can be reopened, newest first."""
    conn = _read(path)
    if conn is None:
        return []
    try:
        rows = conn.execute(
            "SELECT game_id, started_at, status, model, typed, message, rounds_planned, rounds_played, leaks, caught, "
            "missed, refused, blocks, false_positives, judge_total FROM games g "
            "WHERE EXISTS (SELECT 1 FROM events e WHERE e.game_id = g.game_id) "
            "ORDER BY started_at DESC, rowid DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def game_events(game_id: str, path: Path | None = None) -> list[dict[str, Any]]:
    """One game's saved events in order. Raises KeyError for a game that was never recorded."""
    conn = _read(path)
    rows = conn.execute("SELECT json FROM events WHERE game_id = ? ORDER BY seq", (game_id,)).fetchall() if conn else []
    if conn:
        conn.close()
    if not rows:
        raise KeyError(f"no saved game {game_id}")
    return [json.loads(row["json"]) for row in rows]
