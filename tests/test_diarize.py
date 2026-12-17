"""`call diarize`, the diarize sidecar stage, and `call show` with speaker labels.

The speaker-labelling script itself is never run: subprocess.run is replaced
by a fake that writes what the script would.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from calls import cli, sidecar
from calls.config import Config
from calls.pipeline import PipelineError

BASE = "[Ariel]_[0501111111]_2026-09-15_11-09-23"
OTHER = "[Dana]_[0502222222]_2026-09-16_10-00-00"


@pytest.fixture
def call(config: Config, make_call):
    def _add(base: str = BASE) -> Path:
        recording = make_call(base, transcript="text")
        sidecar.write(
            sidecar.sidecar_path_for(recording), sidecar.refresh(recording, config)
        )
        return recording

    return _add


def _run(config: Config, argv: list[str]) -> int:
    args = cli.build_parser(config).parse_args(argv)
    return args.handler(args, config)


def _fake_script(monkeypatch, config: Config, seen: list[list[str]], margin=0.3):
    """Stand in for calldiarize: write its two output files for each recording."""
    real_run = subprocess.run

    def fake_run(command, **kwargs):
        if command[0] != config.diarize_command:
            return real_run(command, **kwargs)
        seen.append(command)
        for raw in command[1:]:
            if raw == "-q":
                continue
            recording = Path(raw)
            sidecar.speakers_path_for(recording).write_text(
                f"# {recording.stem}\n\n[00:00] Me: hi\n", encoding="utf-8"
            )
            sidecar.speakers_json_path_for(recording).write_text(
                json.dumps({"pipeline": "pyannote/x", "me_margin": margin}),
                encoding="utf-8",
            )
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr("calls.pipeline.subprocess.run", fake_run)


class TestDiarizeCommand:
    def test_runs_the_script_once_and_records_the_stage(
        self, config: Config, call, monkeypatch
    ):
        a, b = call(BASE), call(OTHER)
        seen: list[list[str]] = []
        _fake_script(monkeypatch, config, seen)

        assert _run(config, ["diarize", str(a), str(b), "-q"]) == 0

        assert seen == [[config.diarize_command, "-q", str(a), str(b)]]
        stage = sidecar.read(sidecar.sidecar_path_for(a))["stages"]["diarize"]
        assert stage["status"] == "ok"
        assert stage["model"] == "pyannote/x"
        assert stage["me_margin"] == 0.3

    def test_undiarized_skips_calls_already_done(
        self, config: Config, call, monkeypatch
    ):
        done, pending = call(BASE), call(OTHER)
        sidecar.speakers_path_for(done).write_text("x", encoding="utf-8")
        sidecar.record_diarization(done, "m", 0.2)
        seen: list[list[str]] = []
        _fake_script(monkeypatch, config, seen)

        assert _run(config, ["diarize", "--undiarized", "-q"]) == 0

        assert seen == [[config.diarize_command, "-q", str(pending)]]

    @pytest.mark.parametrize(
        ("flags", "expected"),
        [
            (["--last"], "dana_done"),
            (["--last", "--undiarized"], "ariel_new"),
            (["--last", "--contact", "Ariel"], "ariel_done"),
            (["--last", "--contact", "Ariel", "--undiarized"], "ariel_new"),
        ],
    )
    def test_last_is_the_newest_call_matching_the_filters(
        self, config: Config, call, monkeypatch, flags: list[str], expected: str
    ):
        calls = {
            "ariel_old": call("[Ariel]_[0501111111]_2026-09-13_11-00-00"),
            "ariel_new": call("[Ariel]_[0501111111]_2026-09-14_11-00-00"),
            "ariel_done": call(BASE),
            "dana_done": call(OTHER),
        }
        for name in ("ariel_done", "dana_done"):
            sidecar.speakers_path_for(calls[name]).write_text("x", encoding="utf-8")
            sidecar.record_diarization(calls[name], "m", 0.2)
        assert _run(config, ["index", "-q"]) == 0
        seen: list[list[str]] = []
        _fake_script(monkeypatch, config, seen)

        assert _run(config, ["diarize", *flags, "-q"]) == 0

        assert seen == [[config.diarize_command, "-q", str(calls[expected])]]

    def test_last_takes_a_count(self, config: Config, call, monkeypatch):
        call("[Ariel]_[0501111111]_2026-09-14_11-00-00")
        newest = [call(BASE), call(OTHER)]
        seen: list[list[str]] = []
        _fake_script(monkeypatch, config, seen)

        assert _run(config, ["diarize", "--last", "2", "-q"]) == 0

        assert seen == [[config.diarize_command, "-q", *map(str, newest)]]

    @pytest.mark.parametrize("value", ["0", "-1", "abc123"])
    def test_last_rejects_anything_but_a_positive_number(
        self, config: Config, capsys, value: str
    ):
        with pytest.raises(SystemExit):
            _run(config, ["diarize", "--last", value])
        assert "--last" in capsys.readouterr().err

    @pytest.mark.parametrize("command", ["translate", "summarize"])
    def test_last_narrows_contact_in_the_other_commands(
        self, config: Config, call, capsys, command: str
    ):
        call("[Ariel]_[0501111111]_2026-09-14_11-00-00")
        call(BASE)
        call(OTHER)
        assert _run(config, ["index", "-q"]) == 0
        capsys.readouterr()

        argv = [command, "--contact", "Ariel", "--last", "--list"]
        assert _run(config, argv) == 0

        lines = capsys.readouterr().out.splitlines()
        assert len(lines) == 1
        assert lines[0].startswith(BASE)

    def test_last_narrows_untagged(self, config: Config, call):
        call("[Ariel]_[0501111111]_2026-09-14_11-00-00")
        newest = call(BASE)
        args = cli.build_parser(config).parse_args(["topic", "--last", "--untagged"])
        assert cli._select_recordings(args, config, "topic", pending_only=True) == [
            newest
        ]

    def test_a_stale_result_is_not_recorded(self, config: Config, call, monkeypatch):
        recording = call()
        # Left over from an earlier run; this run's script writes nothing.
        sidecar.speakers_json_path_for(recording).write_text("{}", encoding="utf-8")

        def failing_run(command, **kwargs):
            return subprocess.CompletedProcess(command, 1)

        monkeypatch.setattr("calls.pipeline.subprocess.run", failing_run)
        assert _run(config, ["diarize", str(recording), "-q"]) == 1
        data = sidecar.read(sidecar.sidecar_path_for(recording))
        assert data["stages"]["diarize"]["status"] == "missing"

    def test_list_does_not_run_anything(
        self, config: Config, call, monkeypatch, capsys
    ):
        recording = call()
        monkeypatch.setattr(
            "calls.pipeline.subprocess.run",
            lambda *a, **k: pytest.fail("should not run"),
        )
        assert _run(config, ["diarize", str(recording), "--list"]) == 0
        assert "[diarize: missing]" in capsys.readouterr().out

    def test_missing_tool_is_a_clear_error(self, config: Config, call):
        recording = call()
        config.diarize_command = "calldiarize-not-installed"
        with pytest.raises(PipelineError, match="speaker-labelling tool not found"):
            _run(config, ["diarize", str(recording), "-q"])

    def test_nothing_selected(self, config: Config, capsys):
        assert _run(config, ["diarize"]) == 1
        assert "give a recording" in capsys.readouterr().err


class TestSidecarStage:
    def test_refresh_derives_status_from_the_file(self, config: Config, call):
        recording = call()
        data = sidecar.refresh(recording, config)
        assert data["stages"]["diarize"]["status"] == "missing"
        assert data["transcript_speakers"] is None

        sidecar.speakers_path_for(recording).write_text("labels", encoding="utf-8")
        sidecar.record_diarization(recording, "m", 0.25)
        data = sidecar.refresh(recording, config)
        assert data["stages"]["diarize"]["status"] == "ok"
        assert data["stages"]["diarize"]["me_margin"] == 0.25  # provenance kept
        assert data["transcript_speakers"] == f"{BASE}.speakers.txt"

    def test_retranscribing_drops_the_labels(self, config: Config, call):
        recording = call()
        sidecar.speakers_path_for(recording).write_text("labels", encoding="utf-8")
        sidecar.speakers_json_path_for(recording).write_text("{}", encoding="utf-8")
        sidecar.record_diarization(recording, "m", 0.25)

        sidecar.clear_for_retranscribe(recording)

        assert not sidecar.speakers_path_for(recording).exists()
        assert not sidecar.speakers_json_path_for(recording).exists()
        data = sidecar.read(sidecar.sidecar_path_for(recording))
        assert "diarize" not in data["stages"]
        assert "transcript_speakers" not in data


class TestShow:
    def test_prefers_the_labelled_transcript(self, config: Config, call, capsys):
        recording = call()
        sidecar.speakers_path_for(recording).write_text(
            f"# {BASE}\n\n[00:00] Me: hi\n", encoding="utf-8"
        )
        assert _run(config, ["show", BASE, "-q"]) == 0
        assert capsys.readouterr().out == "[00:00] Me: hi\n"

    def test_plain_prints_the_transcript(self, config: Config, call, capsys):
        recording = call()
        sidecar.speakers_path_for(recording).write_text("labels\n", encoding="utf-8")
        assert _run(config, ["show", BASE, "-q", "--plain"]) == 0
        assert capsys.readouterr().out == "text"

    def test_translation_still_wins_in_auto(self, config: Config, call, capsys):
        recording = call()
        sidecar.speakers_path_for(recording).write_text("labels\n", encoding="utf-8")
        sidecar.translation_path_for(recording).write_text("english", encoding="utf-8")
        assert _run(config, ["show", BASE, "-q"]) == 0
        assert capsys.readouterr().out == "english"


def test_transcription_asks_for_timestamps(config: Config, call, monkeypatch):
    from calls import pipeline

    recording = call()
    seen: list[list[str]] = []
    monkeypatch.setattr(
        "calls.pipeline.subprocess.run", lambda command, **k: seen.append(command)
    )
    pipeline.transcribe(recording, config, quiet=True)
    assert seen[0][-2:] == ["--srt", str(recording)]
