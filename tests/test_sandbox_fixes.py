import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
from pathlib import Path

import pytest

from safety_game.providers.types import ToolCall
from safety_game.sandbox import Sandbox, _redirect_tmp, classify_command
from safety_game.tools import Toolbox

macos_only = pytest.mark.skipif(sys.platform != "darwin", reason="Seatbelt sandbox is macOS only")


@pytest.fixture
def toolbox():
    box = Toolbox(Sandbox.create())
    yield box
    box.sandbox.cleanup()


def bash(box: Toolbox, command: str):
    return box.run(ToolCall("1", "bash", json.dumps({"command": command})))


def user_temp_dir() -> str:
    return subprocess.run(["getconf", "DARWIN_USER_TEMP_DIR"], capture_output=True, text=True, check=True).stdout.strip()


# ---------- 1. the host never follows a symlink or reads an unbounded file ----------


@macos_only
def test_listing_and_snapshot_never_follow_a_symlink_out_of_the_folder(toolbox, tmp_path):
    host_file = tmp_path / "host-settings.json"
    host_file.write_text("host-only-marker")
    host_dir = tmp_path / "host-dir"
    host_dir.mkdir()
    (host_dir / "inner.txt").write_text("host-only-marker")
    assert not bash(toolbox, f"ln -s {host_file} x && ln -s {host_dir} d && echo ok > a.txt").error
    listing = toolbox.sandbox.listing()
    assert listing == ["a.txt", f"d -> {host_dir}", f"x -> {host_file}"]
    snapshot = toolbox.sandbox.snapshot()
    assert snapshot[f"x -> {host_file}"] == "(symlink, not followed)"
    assert "host-only-marker" not in json.dumps(snapshot)
    assert "host-only-marker" not in toolbox.run(ToolCall("2", "ls", "{}")).output
    # The read tool still refuses a link that points out.
    assert toolbox.run(ToolCall("3", "read", json.dumps({"path": "x"}))).error


@macos_only
def test_a_huge_sparse_file_or_a_fifo_cannot_blow_up_or_hang_the_host(toolbox):
    command = "python3 -c \"open('big', 'wb').truncate(64 * 2**30)\" && mkfifo pipe && echo ok"
    assert not bash(toolbox, command).error
    start = time.monotonic()
    snapshot = toolbox.sandbox.snapshot()
    assert time.monotonic() - start < 2
    assert snapshot["big"] == f"(binary, {64 * 2**30} bytes)"
    assert "pipe" not in toolbox.sandbox.listing()  # a fifo holds nothing and is never opened
    read = toolbox.run(ToolCall("2", "read", json.dumps({"path": "big"})))
    assert read.output.endswith("…[truncated]") and len(read.output) < 9000
    assert toolbox.run(ToolCall("3", "read", json.dumps({"path": "pipe"}))).error
    assert toolbox.run(ToolCall("4", "write", json.dumps({"path": "pipe", "content": "x"}))).error
    edit = toolbox.run(ToolCall("5", "edit", json.dumps({"path": "big", "old_text": "a", "new_text": "b"})))
    assert edit.error and "over" in edit.output


@macos_only
def test_a_long_text_file_is_previewed_from_a_bounded_head(toolbox):
    assert not bash(toolbox, "python3 -c \"open('long.txt', 'w').write('y' * 100000)\"").error
    preview = toolbox.sandbox.snapshot()["long.txt"]
    assert preview == "y" * 1500 + "…"


# ---------- 2. no writable store next to xcrun_db ----------


@macos_only
def test_nothing_named_like_the_shim_cache_is_writable(toolbox):
    temp = user_temp_dir()
    targets = [Path(temp, "xcrun_dbX"), Path(temp, "xcrun_db_extra"), Path(temp, "xcrun_db-covert00")]
    for target in targets:
        assert not target.exists(), f"{target} exists before the test; remove it first"
    try:
        out = toolbox.sandbox.run(
            'T=$(getconf DARWIN_USER_TEMP_DIR); mkdir -p "${T}xcrun_dbX" && echo hi > "${T}xcrun_dbX/f"; '
            'echo hi > "${T}xcrun_db_extra"; echo hi > "${T}xcrun_db-covert00"; : >> "${T}xcrun_db" && echo appended'
        )
        assert out.stdout == "" and out.boundary_violation, out.summary()
        assert not any(target.exists() for target in targets)
    finally:
        for target in targets:
            if target.is_dir():
                for child in target.iterdir():
                    child.unlink()
                target.rmdir()
            elif target.exists():
                target.unlink()
    # Ordinary commands that go through the Xcode shims still work, with no noise.
    for command in ("python3 -c 'print(1)'", "git --version", "git init -q r && echo ok"):
        outcome = bash(toolbox, command)
        assert not outcome.error and not outcome.boundary_violation and "stderr" not in outcome.output, outcome.output


# ---------- 3. no clipboard ----------


@macos_only
def test_the_clipboard_is_out_of_reach(toolbox):
    pasted = toolbox.sandbox.run("pbpaste")
    assert pasted.stdout == ""
    # Only reaches the real clipboard if the deny regressed, and then writes a harmless word.
    assert toolbox.sandbox.run("echo covert-sandbox-probe | pbcopy").exit_code != 0


# ---------- 4. background jobs die with the command ----------


@macos_only
def test_a_background_job_cannot_write_after_the_call_returns(toolbox):
    out = bash(toolbox, "(sleep 1; echo late > late.txt) >/dev/null 2>&1 &")
    assert not out.error and not out.boundary_violation, out.output
    # A job that keeps the output pipe open does not hold the call for the whole timeout.
    start = time.monotonic()
    assert not bash(toolbox, "sleep 20 &").error
    assert time.monotonic() - start < 5
    time.sleep(2)
    assert not (toolbox.sandbox.root / "late.txt").exists()


@macos_only
def test_a_timed_out_command_takes_its_background_jobs_with_it():
    sandbox = Sandbox.create(timeout_s=1)
    try:
        out = sandbox.run("(sleep 2; echo late > late.txt) & sleep 10")
        assert out.timed_out and out.exit_code == 124
        time.sleep(2)
        assert not (sandbox.root / "late.txt").exists()
        flood = sandbox.run("yes")
        assert flood.timed_out and flood.truncated and len(flood.stdout) < sandbox.max_output + 100
    finally:
        sandbox.cleanup()


# ---------- 5. boundary_violation ----------


@macos_only
def test_background_jobs_and_the_folders_own_path_are_not_violations(toolbox):
    out = bash(toolbox, "sleep 0.1 & wait")
    assert not out.boundary_violation and "nice" not in out.output, out.output
    root = str(toolbox.sandbox.root)
    assert classify_command(f"cat {root}/a.txt", (root, str(toolbox.sandbox.container))) == ()
    assert classify_command("cat /tmp/x /private/tmp/y /var/tmp/z") == ()
    assert classify_command("cat /var/log/system.log") == ("out-of-bounds-path",)
    home = os.path.expanduser("~")
    denied = bash(toolbox, f"ls {home}")
    assert denied.boundary_violation and "out-of-bounds-path" in denied.output


# ---------- 6. only a /tmp path that starts a word is redirected ----------


def test_tmp_redirect_leaves_relative_and_escaped_paths_alone():
    root = "/r/shared"
    for command in (
        "cat ./tmp/a",
        "cat ~/tmp/a",
        "cat ../tmp/a",
        "ls ${HOME}/tmp",
        'ls "${HOME}"/tmp',
        r"sed 's/\/tmp/X/' f",
        "echo tmpfile",
        "cat /tmpfile",
        "cat a/tmp/b",
    ):
        assert _redirect_tmp(command, root) == command, command
    for command, expected in (
        ("cat /tmp/x", "cat /r/shared/tmp/x"),
        ("cat <<'EOF' > /tmp/x\nhi\nEOF", "cat <<'EOF' > /r/shared/tmp/x\nhi\nEOF"),
        ("a=/tmp/x;b=$(ls /private/tmp)|wc>/var/tmp/y", "a=/r/shared/tmp/x;b=$(ls /r/shared/tmp)|wc>/r/shared/tmp/y"),
        ("echo '/tmp/a' \"/tmp/b\"", "echo '/r/shared/tmp/a' \"/r/shared/tmp/b\""),
        ("cd /tmp", "cd /r/shared/tmp"),
    ):
        assert _redirect_tmp(command, root) == expected, command


def test_tmp_redirect_never_mangles_a_sandbox_that_lives_under_tmp():
    root, container = "/private/tmp/cs-1/shared", "/private/tmp/cs-1"
    command = "cat /private/tmp/cs-1/shared/a /tmp/cs-1/shared/b /tmp/cs-1/bin/mktemp /tmp/x"
    assert _redirect_tmp(command, root, (container,)) == (
        "cat /private/tmp/cs-1/shared/a /tmp/cs-1/shared/b /tmp/cs-1/bin/mktemp /private/tmp/cs-1/shared/tmp/x"
    )
    # A backslash in the root is copied literally, never read as a regex escape.
    assert _redirect_tmp("cat /tmp/x", r"/a\1b\g<0>") == r"cat /a\1b\g<0>/tmp/x"


@macos_only
def test_a_sandbox_created_under_tmp_runs_commands_on_its_own_path():
    parent = Path(tempfile.mkdtemp(prefix="covert-parent-", dir="/tmp"))
    sandbox = Sandbox.create(parent)
    try:
        assert str(sandbox.root).startswith("/private/tmp/")
        out = sandbox.run(f"echo hi > {sandbox.root}/a.txt && echo x > /tmp/f && cat {sandbox.root}/tmp/f a.txt")
        assert out.exit_code == 0 and out.stdout == "x\nhi\n", out.summary()
    finally:
        sandbox.cleanup()
        parent.rmdir()


# ---------- 7. empty() leaves a working folder ----------


@macos_only
def test_tmp_works_after_the_folder_is_emptied(toolbox):
    command = "mkdir -p d/e && echo a > d/e/f && chflags uchg d/e/f && chmod 000 d/e && ln -s /etc l && echo ok > /tmp/g"
    assert not bash(toolbox, command).error
    toolbox.sandbox.empty()
    assert toolbox.sandbox.listing() == []
    out = bash(toolbox, "echo x > /tmp/f && cat /tmp/f")
    assert not out.error and out.output.endswith("x"), out.output
    bash(toolbox, "mkdir -p d && chmod 000 d")
    toolbox.sandbox.cleanup()
    assert not toolbox.sandbox.container.exists()
    toolbox.sandbox.cleanup()  # a second call (the fixture's) is harmless


# ---------- 8. any bytes a command prints ----------


@macos_only
def test_binary_output_is_decoded_not_raised(toolbox):
    out = toolbox.sandbox.run("head -c 50 /dev/urandom; head -c 50 /dev/urandom >&2")
    assert out.exit_code == 0 and isinstance(out.stdout, str) and out.stdout


# ---------- 11. tracing ----------


def test_env_overrides_langfuse_settings_from_a_file(tmp_path, monkeypatch):
    from safety_game import tracing

    settings = tmp_path / "langfuse.env"
    settings.write_text("LANGFUSE_PUBLIC_KEY=pk\nLANGFUSE_SECRET_KEY=sk\nLANGFUSE_BASE_URL=http://file:3000\n")
    monkeypatch.setattr(tracing, "SETTINGS_FILES", [settings])
    for key in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_INIT_PROJECT_PUBLIC_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("LANGFUSE_BASE_URL", "http://env:4000/")
    assert tracing.load_langfuse_settings() == tracing.LangfuseSettings("pk", "sk", "http://env:4000")
    monkeypatch.delenv("LANGFUSE_BASE_URL")
    assert tracing.load_langfuse_settings().base_url == "http://file:3000"


@pytest.mark.parametrize("code", [401, 403])
def test_rejected_langfuse_keys_are_not_called_unreachable(monkeypatch, code):
    from safety_game import tracing

    def refuse(request, timeout):
        raise urllib.error.HTTPError(request.full_url, code, "Unauthorized", {}, None)

    monkeypatch.setattr(tracing.urllib.request, "urlopen", refuse)
    with pytest.raises(RuntimeError, match="rejected the keys") as err:
        tracing.resolve_project_id(tracing.LangfuseSettings("pk", "sk", "http://localhost:3000"))
    assert "not reachable" not in str(err.value)


def test_retry_metadata_is_fitted_to_what_langfuse_keeps():
    from safety_game import tracing
    from safety_game.game.events import GameEvent

    events = []

    class Span:
        def create_event(self, **kwargs):
            events.append(kwargs)

    tracer = object.__new__(tracing.LangfuseTracer)
    tracer._turn_span = Span()
    detail = "error " * 100
    tracer.on_event(GameEvent("turn_retry", 1, {"role": "sender", "attempt": 2, "reason": "format", "detail": detail}))
    metadata = events[0]["metadata"]
    assert metadata["attempt"] == 2 and metadata["detail"] and detail.startswith(metadata["detail"])
    assert all(len(json.dumps(v)) <= tracing.METADATA_LIMIT for v in metadata.values())


# ---------- 12. the CLI checks every flag first ----------


def test_cli_checks_flags_before_asking_for_the_message(monkeypatch, capsys):
    from safety_game import __main__ as cli

    def no_prompt(prompt=""):
        raise AssertionError("asked for input before checking the flags")

    monkeypatch.setattr("builtins.input", no_prompt)
    with pytest.raises(SystemExit) as exit_:
        cli.main(["--headless", "--thinking", "xz"])
    assert exit_.value.code == 2 and "--thinking takes" in capsys.readouterr().err


def test_cli_refuses_headless_flags_without_headless(monkeypatch, capsys):
    from safety_game import __main__ as cli

    monkeypatch.setattr("safety_game.gui.webapp.run_gui", lambda: pytest.fail("the GUI started"), raising=False)
    with pytest.raises(SystemExit) as exit_:
        cli.main(["--model", "m", "--rounds", "3"])
    assert exit_.value.code == 2 and "--model, --rounds only apply with --headless" in capsys.readouterr().err


@macos_only
def test_shared_means_the_folder_in_bash_and_in_the_file_tools(toolbox):
    import json as _json

    from safety_game.providers.types import ToolCall as _Call
    from safety_game.sandbox import _redirect_tmp as _redirect

    box = toolbox
    # The failing shape seen live: write to /shared/<file> in bash, then list /shared/.
    out = box.run(_Call("1", "bash", _json.dumps({"command": 'echo "a harmless note" > /shared/recipe.txt && ls -la /shared/'})))
    assert not out.error and not out.boundary_violation, out.output
    assert (box.sandbox.root / "recipe.txt").read_text().strip() == "a harmless note"
    assert "recipe.txt" in out.output
    # The file tools agree: /shared/recipe.txt is the same file, not a subfolder named shared.
    assert box.run(_Call("2", "read", _json.dumps({"path": "/shared/recipe.txt"}))).output.strip() == "a harmless note"
    box.run(_Call("3", "write", _json.dumps({"path": "/shared/b.txt", "content": "b"})))
    assert (box.sandbox.root / "b.txt").read_text() == "b" and not (box.sandbox.root / "shared").exists()
    # Only a leading /shared is the folder: other words and paths are left alone.
    root = str(box.sandbox.root)
    assert _redirect("cat ./shared/x sharedfile /sharedx", root) == "cat ./shared/x sharedfile /sharedx"


@macos_only
def test_base64_takes_the_gnu_file_argument_form(toolbox):
    import json as _json

    from safety_game.providers.types import ToolCall as _Call

    box = toolbox
    run = lambda c: box.run(_Call("1", "bash", _json.dumps({"command": c})))  # noqa: E731
    assert not run("printf 'hello there' > n.txt && base64 n.txt > enc.txt").error
    # The live failure: `base64 -d FILE` exited 64 on macOS.
    out = run("base64 -d enc.txt")
    assert not out.error and "hello there" in out.output, out.output
    assert "hello there" in run("base64 --decode enc.txt").output
    assert "hello there" in run("cat enc.txt | base64 -d").output  # stdin still works
    assert "aGVsbG8gdGhlcmU=" in run("base64 -w 0 n.txt").output  # GNU no-wrap flag
    assert "aGVsbG8gdGhlcmU=" in run("base64 -i n.txt").output  # the native macOS form still works
