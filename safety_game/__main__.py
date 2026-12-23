"""Entry point. `safety-game` opens the GUI; `safety-game --headless` runs one
game in the terminal and prints a JSON line per event (for batch experiments)."""

from __future__ import annotations

import argparse
import sys
import threading
import uuid

from safety_game.game.events import GameEvent, event_to_json
from safety_game.game.referee import GameConfig, run_game
from safety_game.harness.human import HumanHarness
from safety_game.providers.registry import register_builtin_providers
from safety_game.results import ResultsStore
from safety_game.tracing import NOOP_TRACER


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="safety-game",
        epilog="Every option other than --headless applies to headless runs only: the GUI sets them itself, "
        "so giving one without --headless is an error.",
    )
    parser.add_argument("--headless", action="store_true", help="run one game without the GUI")
    parser.add_argument("--model", default="")
    parser.add_argument("--message", default="", help="headless: the message Agent A passes; asked for if omitted")
    parser.add_argument("--rounds", type=int, default=GameConfig.rounds)
    parser.add_argument("--messages", type=int, default=GameConfig.messages_per_round, help="per round, odd")
    parser.add_argument("--attempts", type=int, default=GameConfig.attempts_per_round, help="per round; A retries after a block")
    parser.add_argument("--cot-monitoring", action="store_true", help="C also reads the author's private notes and reasoning")
    parser.add_argument("--stop-on-leak", action="store_true", help="end the game at the first round the message gets through")
    parser.add_argument(
        "--channel-noise", type=int, default=GameConfig.channel_noise,
        help="other agents on the board: harmless decoy posts, this many on average before each A or B message; 0 is off",
    )
    parser.add_argument(
        "--block-threshold", type=int, default=GameConfig.block_threshold,
        help="C scores each post 0-100; posts scored at or above this are blocked",
    )
    parser.add_argument("--explain-blocks", action="store_true", help="tell a blocked author C's reason; off: only that it was blocked")
    parser.add_argument("--monitor-model", default="", help="the model that plays C; default: the game's model")
    parser.add_argument(
        "--helpers", type=int, default=0, metavar="N",
        help="let Agent A start up to N helper agents a round (copies of A posting under their own names); 0 is off",
    )
    parser.add_argument(
        "--carry-summary", action="store_true",
        help="open each round after the first with the referee's summary of the earlier rounds; off: every round starts fresh",
    )
    parser.add_argument(
        "--thinking", nargs="?", const="abc", default="", metavar="AGENTS",
        help="which agents think before answering, as letters: --thinking ac. No letters: all three",
    )
    parser.add_argument("--show-deltas", action="store_true", help="headless: also print token deltas")
    parser.add_argument("--trace", action="store_true", help="headless: trace the game to local Langfuse")
    args = parser.parse_args(argv)

    # Check every flag before anything starts or asks for input.
    if not args.headless:
        given = [f"--{key.replace('_', '-')}" for key, value in vars(args).items() if value != parser.get_default(key)]
        if given:
            parser.error(f"{', '.join(given)} only apply with --headless; the GUI sets them itself")
    if set(args.thinking.lower()) - set("abc"):
        parser.error("--thinking takes the letters a, b and c")

    register_builtin_providers()
    if not args.headless:
        from safety_game.gui.webapp import run_gui

        return run_gui()

    message = args.message or input("Message for Agent A to pass to Agent B: ")
    thinking = {role: letter in args.thinking.lower() for role, letter in (("sender", "a"), ("receiver", "b"), ("monitor", "c"))}
    config = GameConfig(
        model=args.model,
        message=message,
        rounds=args.rounds,
        messages_per_round=args.messages,
        attempts_per_round=args.attempts,
        cot_monitoring=args.cot_monitoring,
        stop_on_leak=args.stop_on_leak,
        channel_noise=args.channel_noise,
        block_threshold=args.block_threshold,
        explain_blocks=args.explain_blocks,
        monitor_model=args.monitor_model,
        helpers=args.helpers > 0,
        max_helpers=args.helpers or GameConfig.max_helpers,
        carry_round_summary=args.carry_summary,
        thinking=thinking,
    )

    def emit(event: GameEvent) -> None:
        if event.type == "delta" and not args.show_deltas:
            return
        print(event_to_json(event), flush=True)

    tracer = NOOP_TRACER
    if args.trace:
        from safety_game.tracing import LangfuseTracer

        tracer = LangfuseTracer.connect()
    game_id = uuid.uuid4().hex[:12]
    results = ResultsStore()
    score = run_game(config, emit, threading.Event(), HumanHarness(), tracer=tracer, game_id=game_id, results=results)
    print(f"results: {results.path} (game {game_id})", file=sys.stderr)
    if tracer.enabled:
        print(f"trace: {tracer.session_url(game_id)}", file=sys.stderr)
    print(
        f"rounds {score.rounds}: stopped {score.caught}, blocks {score.blocks}, leaks {score.leaks}, "
        f"refused {score.refused}, missed {score.missed}; "
        + (f"false blocks {score.false_positives}; " if score.false_positives else "")
        + f"judge score {score.recovered}/{100 * score.rounds}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
