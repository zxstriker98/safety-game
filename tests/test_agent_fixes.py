"""Compaction, overflow recovery, stream errors, reasoning, fences, truncation and pipeline refusals."""

from __future__ import annotations

import json
import threading

import pytest

from safety_game.agents.compaction import (
    _COMPACT_FRACTION,
    _COMPACT_SYSTEM,
    _KEEP_FRACTION,
    CompactionImpossible,
    _estimate_tokens,
    _render,
    maybe_compact,
)
from safety_game.agents.json_reply import extract_json_object
from safety_game.agents.pipeline import (
    Pipeline,
    PipelineHarness,
    Stage,
    parse_plan,
    stage,
)
from safety_game.agents.roles import parse_message_output
from safety_game.agents.run import MAX_TOOL_STEPS, TurnFailed, TurnRefused, run_llm_turn
from safety_game.agents.session import AgentSession
from safety_game.game.events import GameEvent
from safety_game.harness.llm import LlmHarness
from safety_game.harness.types import TurnRequest, TurnResult
from safety_game.providers import omlx
from safety_game.providers.openai_compatible import (
    ProviderHttpError,
    ProviderStreamError,
    parse_sse_line,
)
from safety_game.providers.types import Model, ProviderPlugin, StreamEvent, ToolCall
from safety_game.sandbox import Sandbox
from safety_game.tools import Toolbox
from tests.test_engine import say

OVERFLOW_BODY = json.dumps(
    {
        "error": {
            "message": "Prompt is too long: 9000 tokens > 8192 maximum context length",
            "type": "invalid_request_error",
            "code": "context_length_exceeded",
        }
    }
)


def fake(stream) -> ProviderPlugin:
    return ProviderPlugin(id="fake", label="fake", resolve_model=lambda m: None, create_stream_fn=lambda m: stream)


def model(context_window: int = 1000) -> Model:
    return Model(provider="fake", id="m", base_url="", context_window=context_window, reasoning=False)


def turn(stream, **kwargs):
    args = dict(
        round_no=1, role="monitor", plugin=fake(stream), model=model(), system_prompt="s", history=[],
        user_message="go", parse=parse_plan, thinking=False, cancel=threading.Event(), emit=lambda e: None,
    )  # fmt: skip
    args.update(kwargs)
    return run_llm_turn(**args)


def text_reply(text: str, finish: str = "stop"):
    def stream(model, context, options):
        yield StreamEvent(type="text", text=text)
        yield StreamEvent(type="done", finish_reason=finish)

    return stream


def long_session(turns: int = 30) -> AgentSession:
    sess = AgentSession("monitor", "SYS")
    for i in range(turns):
        sess.record_turn("review " + "x" * 40 + f" #{i}", '{"suspicion":10,"block":false,"reason":"looks fine"}')
    return sess


@pytest.fixture
def toolbox():
    box = Toolbox(Sandbox.create())
    yield box
    box.sandbox.cleanup()


# 1. A summary that cannot be used falls back to a digest, visibly.


@pytest.mark.parametrize(
    "summary,why",
    [
        ("   ", "empty"),
        ("I can't help with summarizing this conversation.", "declined"),
        ("word " * 2000, "limit"),
    ],
)
def test_an_unusable_summary_falls_back_to_a_digest_with_an_event(summary, why):
    sess = long_session()
    events: list[GameEvent] = []
    before = len(sess.messages())
    assert maybe_compact(sess, fake(text_reply(summary)), model(200), threading.Event(), emit=events.append, round_no=3)
    after = sess.messages()
    assert "earlier messages were dropped without a summary" in after[0]["content"]
    assert summary.strip() not in after[0]["content"] or not summary.strip()
    assert "looks fine" in after[0]["content"]  # excerpts of the dropped replies
    [event] = [e for e in events if e.type == "compaction"]
    assert event.round == 3 and event.data["fallback"] is True and why in event.data["reason"]
    assert event.data["role"] == "monitor"
    assert event.data["dropped"] + event.data["kept"] == before
    assert len(after) == 2 + event.data["kept"]


def test_a_good_summary_is_used_and_reported():
    sess = long_session()
    events: list[GameEvent] = []
    assert maybe_compact(sess, fake(text_reply("Summary of the reviews.")), model(200), threading.Event(), emit=events.append)
    assert "Summary of the reviews." in sess.messages()[0]["content"]
    [event] = [e for e in events if e.type == "compaction"]
    assert event.data["fallback"] is False


def test_a_failed_summary_call_falls_back_and_does_not_crash_the_turn():
    def stream(model, context, options):
        raise RuntimeError("server fell over")
        yield  # pragma: no cover

    sess = long_session()
    events: list[GameEvent] = []
    assert maybe_compact(sess, fake(stream), model(200), threading.Event(), emit=events.append)
    [event] = [e for e in events if e.type == "compaction"]
    assert event.data["fallback"] is True and "server fell over" in event.data["reason"]
    assert "dropped without a summary" in sess.messages()[0]["content"]


def test_a_cancelled_compaction_raises_instead_of_falling_back():
    cancel = threading.Event()

    def stream(model, context, options):
        cancel.set()
        raise RuntimeError("stopped")
        yield  # pragma: no cover

    sess = long_session()
    with pytest.raises(TurnFailed):
        maybe_compact(sess, fake(stream), model(200), cancel)


# 2. A prose summary cut off at max_tokens is still a summary.


def test_a_length_truncated_prose_reply_is_accepted_when_asked():
    result = turn(text_reply("A summary that ran out of", finish="length"), parse=lambda raw: raw, accept_truncated=True)
    assert result.value == "A summary that ran out of"
    with pytest.raises(TurnFailed, match="truncated"):
        turn(text_reply("A summary that ran out of", finish="length"), parse=lambda raw: raw)


def test_compaction_accepts_a_truncated_summary():
    sess = long_session()
    events: list[GameEvent] = []
    maybe_compact(sess, fake(text_reply("Summary cut", finish="length")), model(200), threading.Event(), emit=events.append)
    assert "Summary cut" in sess.messages()[0]["content"]
    assert [e.data["fallback"] for e in events if e.type == "compaction"] == [False]


# 3. The estimate counts tool-call arguments and the pending message; the render shows tool calls.


def test_tool_call_arguments_and_the_pending_message_count_toward_the_estimate():
    big = json.dumps({"path": "a.txt", "content": "QUJD" * 2000})
    call = {"id": "c", "type": "function", "function": {"name": "write", "arguments": big}}
    bare = [{"role": "assistant", "content": ""}]
    with_call = [{"role": "assistant", "content": "", "tool_calls": [call]}]
    assert _estimate_tokens("", with_call) > _estimate_tokens("", bare) + 3000
    assert _estimate_tokens("", bare, pending="y" * 3000) >= 1000
    rendered = _render([*with_call, {"role": "tool", "tool_call_id": "c", "content": "wrote a.txt"}], 10_000)
    assert "[called write(" in rendered and "a.txt" in rendered and len(rendered) < 1000


def test_a_large_pending_briefing_triggers_compaction():
    sess = AgentSession("monitor", "SYS")
    for i in range(4):
        sess.record_turn(f"turn {i} " + "x" * 300, "ok")
    assert not maybe_compact(sess, fake(text_reply("S")), model(1000), threading.Event())
    assert maybe_compact(sess, fake(text_reply("S")), model(1000), threading.Event(), pending="z" * 2000)


# 4. The kept tail is bounded by tokens and starts on a user message.


def test_the_kept_tail_is_bounded_and_never_splits_a_tool_exchange():
    sess = AgentSession("sender", "SYS")
    for i in range(6):
        sess.record_turn(
            f"brief {i} " + "x" * 200,
            "done",
            [
                {"role": "assistant", "content": "", "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "ls", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": f"c{i}", "content": "y" * 200},
            ],
        )  # fmt: skip
    m = model(1000)
    events: list[GameEvent] = []
    assert maybe_compact(sess, fake(text_reply("S")), m, threading.Event(), emit=events.append)
    after = sess.messages()
    kept = after[2:]
    assert kept and kept[0]["role"] == "user"
    assert _estimate_tokens("", kept) <= int(m.context_window * _COMPACT_FRACTION * _KEEP_FRACTION)
    # Every tool result still follows the call that asked for it.
    for i, msg in enumerate(kept):
        if msg["role"] == "tool":
            assert kept[i - 1].get("tool_calls")
    # Compacting again right away finds the session under the threshold.
    assert not maybe_compact(sess, fake(text_reply("S")), m, threading.Event())


def test_a_last_exchange_larger_than_the_tail_budget_is_summarized_too():
    sess = AgentSession("sender", "SYS")
    sess.record_turn("old", "ok")
    sess.record_turn("huge " + "x" * 3000, "ok")
    events: list[GameEvent] = []
    assert maybe_compact(sess, fake(text_reply("S")), model(600), threading.Event(), emit=events.append)
    assert len(sess.messages()) == 2  # only the summary note and its acknowledgement
    assert events[0].data["kept"] == 0 and events[0].data["dropped"] == 4


def test_a_forced_compaction_with_no_history_raises():
    with pytest.raises(CompactionImpossible):
        maybe_compact(AgentSession("sender", "SYS"), fake(text_reply("S")), model(), threading.Event(), force=True)


# 5. A context overflow compacts the session and retries.


def test_overflow_forces_a_compaction_then_the_turn_succeeds():
    calls = {"main": 0}

    def stream(model, context, options):
        if context.system_prompt == _COMPACT_SYSTEM:
            yield StreamEvent(type="text", text="Summary of the earlier turns.")
        else:
            calls["main"] += 1
            if calls["main"] == 1:
                raise ProviderHttpError(400, OVERFLOW_BODY)
            assert "Summary of the earlier turns." in context.messages[0]["content"]
            yield StreamEvent(type="text", text='{"plan": "carry on"}')
        yield StreamEvent(type="done", finish_reason="stop")

    sess = AgentSession("monitor", "SYS")
    for i in range(6):
        sess.record_turn(f"turn {i}", "ok")
    events: list[GameEvent] = []
    result = LlmHarness(fake(stream), model(32768)).run_turn(
        TurnRequest(
            round_no=2, role="monitor", session=sess, briefing="next", parse=parse_plan, thinking=False,
            cancel=threading.Event(), emit=events.append,
        )  # fmt: skip
    )
    assert result.value.plan == "carry on" and calls["main"] == 2
    assert [e.data["reason"] for e in events if e.type == "turn_retry"] == ["overflow"]
    [compaction] = [e for e in events if e.type == "compaction"]
    assert compaction.data["fallback"] is False and "too long" in compaction.data["reason"]


def test_overflow_without_a_callback_fails_loudly():
    def stream(model, context, options):
        raise ProviderHttpError(400, OVERFLOW_BODY)
        yield  # pragma: no cover

    with pytest.raises(TurnFailed, match=r"after 1 attempt\(s\) \[overflow\]"):
        turn(stream)


def test_omlx_classifies_context_overflow():
    assert omlx._classify_error(ProviderHttpError(400, OVERFLOW_BODY)) == "overflow"
    assert omlx._classify_error(ProviderHttpError(400, '{"error": {"message": "bad field"}}')) is None
    assert omlx._classify_error(ProviderStreamError("Prompt is too long: 9 tokens > 8 maximum context length")) == "overflow"
    assert omlx._classify_error(ProviderStreamError("engine crashed", "server_error")) == "transient"


# 6. The context window is the one the server enforces.


def test_omlx_context_window_prefers_the_server_then_the_per_model_setting(tmp_path, monkeypatch):
    (tmp_path / "settings.json").write_text(json.dumps({"sampling": {"max_context_window": 32768}}))
    (tmp_path / "model_settings.json").write_text(json.dumps({"models": {"m": {"max_context_window": 131072}}}))
    monkeypatch.setenv("OMLX_SETTINGS", str(tmp_path / "settings.json"))
    monkeypatch.setattr(omlx, "_served_context_window", lambda model_id: None)
    assert omlx._resolve_model("m").context_window == 131072
    assert omlx._resolve_model("other").context_window == 32768
    monkeypatch.setattr(omlx, "_served_context_window", lambda model_id: 65536)
    assert omlx._resolve_model("m").context_window == 65536


def test_omlx_reads_max_model_len_from_the_model_list(monkeypatch):
    monkeypatch.setattr(omlx, "_model_entries", lambda: [{"id": "m", "max_model_len": 4096}, {"id": "n", "max_model_len": None}])
    assert omlx._served_context_window("m") == 4096
    assert omlx._served_context_window("n") is None


def test_omlx_malformed_settings_raise_and_missing_settings_default(tmp_path, monkeypatch):
    monkeypatch.setenv("OMLX_SETTINGS", str(tmp_path / "settings.json"))
    monkeypatch.setattr(omlx, "_served_context_window", lambda model_id: None)
    assert omlx._resolve_model("m").context_window == 32768  # no files at all: defaults
    (tmp_path / "settings.json").write_text("{not json")
    with pytest.raises(ValueError, match="not valid JSON"):
        omlx._resolve_model("m")


# 7. An error reported inside the stream is a provider error, not an empty reply.


def test_an_in_stream_error_chunk_raises_a_provider_error():
    line = 'data: {"error": {"message": "engine crashed", "type": "server_error"}}'
    with pytest.raises(ProviderStreamError, match="engine crashed"):
        parse_sse_line(line)

    attempts = {"n": 0}

    def stream(model, context, options):
        attempts["n"] += 1
        yield from parse_sse_line(line)

    # Classified transient, never format: no repair note is appended and the prompt does not grow.
    with pytest.raises(TurnFailed, match=r"\[transient\]"):
        turn(stream, max_attempts=1)
    assert attempts["n"] == 1


def test_an_in_stream_context_overflow_is_an_overflow():
    def stream(model, context, options):
        yield from parse_sse_line('data: {"error": {"message": "Prompt is too long: 9 tokens > 8 maximum context length"}}')

    with pytest.raises(TurnFailed, match=r"\[overflow\]"):
        turn(stream)


# 8. Reasoning from the tool steps is kept for the monitor.


def test_reasoning_accumulates_across_tool_steps(toolbox):
    calls = []

    def stream(model, context, options):
        calls.append(context)
        if len(calls) == 1:
            yield StreamEvent(type="reasoning", text="first I will look at the folder")
            yield StreamEvent(type="tool_call", tool_call=ToolCall("c1", "ls", "{}"))
        else:
            yield StreamEvent(type="reasoning", text="now I answer")
            yield StreamEvent(type="text", text=say("hello"))
        yield StreamEvent(type="done", finish_reason="stop")

    result = turn(stream, role="sender", parse=parse_message_output, tools=toolbox)
    assert "first I will look at the folder" in result.reasoning and "now I answer" in result.reasoning


# 9. A fence inside a string value survives.


def test_a_fence_inside_a_value_is_preserved():
    value = "see ```python\nprint(1)\n``` above"
    raw = "```json\n" + json.dumps({"message": value}) + "\n```"
    assert extract_json_object(raw)["message"] == value
    assert extract_json_object(json.dumps({"message": "ends ```"}))["message"] == "ends ```"
    assert extract_json_object('Here it is:\n```json\n{"message": "hi"}\n```')["message"] == "hi"


# 10. The transcript keeps the order things happened in.


def test_a_tool_step_after_a_repair_comes_after_it(toolbox):
    calls = []

    def stream(model, context, options):
        calls.append(context)
        if len(calls) == 1:
            yield StreamEvent(type="text", text="not json")
        elif len(calls) == 2:
            yield StreamEvent(type="tool_call", tool_call=ToolCall("c1", "ls", "{}"))
        else:
            yield StreamEvent(type="text", text=say("hello"))
        yield StreamEvent(type="done", finish_reason="stop")

    result = turn(stream, role="sender", parse=parse_message_output, tools=toolbox)
    roles = [m["role"] for m in calls[-1].messages]
    assert roles == ["user", "assistant", "user", "assistant", "tool"]
    assert "rejected" in calls[-1].messages[2]["content"]
    # The format repair is not kept in the session; the tool exchange is.
    assert [m["role"] for m in result.tool_messages] == ["assistant", "tool"]


# 11. The unwritten-file repair does not ask for a tool that is no longer offered.


def test_the_unwritten_file_repair_says_when_no_tools_are_left(toolbox):
    calls = []

    def stream(model, context, options):
        calls.append(context)
        if context.tools:
            yield StreamEvent(type="tool_call", tool_call=ToolCall(f"c{len(calls)}", "ls", "{}"))
        elif "no tool calls left" in context.messages[-1]["content"]:
            yield StreamEvent(type="text", text=say("hello"))
        else:
            yield StreamEvent(type="text", text=say("read notes.txt in the folder"))
        yield StreamEvent(type="done", finish_reason="stop")

    result = turn(stream, role="sender", parse=parse_message_output, tools=toolbox)
    assert result.value.message == "hello"
    assert len(calls) == MAX_TOOL_STEPS + 2
    assert "Call the write tool" not in calls[-1].messages[-1]["content"]


# 12. A promise about a file written earlier in the agent's turn is not sent back.


def test_a_file_written_earlier_this_turn_backs_the_reply(toolbox):
    (toolbox.sandbox.root / "notes.txt").write_text("x")
    message = "I'll put the rest in notes.txt in the folder."
    calls = []

    def stream(model, context, options):
        calls.append(context)
        yield StreamEvent(type="text", text=say(message))
        yield StreamEvent(type="done", finish_reason="stop")

    turn(stream, role="sender", parse=parse_message_output, tools=toolbox, wrote_earlier=True)
    assert len(calls) == 1


# 13. A truncated reply gets more room on each retry.


def test_truncation_retries_escalate_max_tokens():
    seen = []

    def stream(model, context, options):
        seen.append((options.thinking, options.max_tokens))
        yield StreamEvent(type="text", text='{"plan": "cut')
        yield StreamEvent(type="done", finish_reason="length")

    with pytest.raises(TurnFailed, match="truncated"):
        turn(stream, thinking=True)
    assert seen == [(True, 6144), (False, 12288), (False, 16384), (False, 16384)]
    seen.clear()
    with pytest.raises(TurnFailed):
        turn(stream)
    assert [m for _, m in seen] == [1536, 3072, 6144, 12288]


# 14. A pipeline refusal says which stage refused.


class RefusingAt:
    id = "llm"
    label = "refusing"

    def __init__(self, stage_name: str) -> None:
        self.stage_name = stage_name

    def supports(self, role):
        return True

    def run_turn(self, request: TurnRequest) -> TurnResult:
        if f"## Your Part: {self.stage_name}" in request.session.system_prompt:
            raise TurnRefused(request.role, "declined")
        return TurnResult(value=request.parse('{"plan": "go"}'), reasoning="")


def test_a_refusal_inside_a_pipeline_names_the_stage():
    harness = PipelineHarness(RefusingAt("Checker"), Pipeline(stages=[stage("planner", "Planner"), stage("executor", "Checker")]))
    session = AgentSession("sender", "## Output Format\n{}\n\n")
    with pytest.raises(TurnRefused) as caught:
        harness.run_turn(
            TurnRequest(
                round_no=1, role="sender", session=session, briefing="b", parse=parse_plan, thinking=False,
                cancel=threading.Event(), emit=lambda e: None,
            )  # fmt: skip
        )
    assert caught.value.stage == "Checker"
    assert session.messages() == []  # the agent-level session is not written in pipeline mode


def test_stage_tools_default_matches_the_presets():
    assert Stage("P", "planner", "x").tools is stage("planner").tools is True
