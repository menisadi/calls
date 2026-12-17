from __future__ import annotations

import subprocess
from datetime import date, timedelta

import pytest

from calls import cli, index, sidecar
from calls.config import Config


@pytest.fixture
def indexed_call(config: Config, make_call):
    """Create a call with a transcript and a refreshed sidecar, ready to filter."""

    def _add(base: str, transcript: str = "text", direction: str = "in"):
        recording = make_call(base, transcript=transcript)
        data = sidecar.refresh(recording, config, direction=direction)
        sidecar.write(sidecar.sidecar_path_for(recording), data)
        return recording

    return _add


def _rm(config: Config, argv: list[str]):
    parser = cli.build_parser(config)
    args = parser.parse_args(["rm", *argv])
    return args.handler(args, config)


class TestRecordingOnly:
    def test_removes_only_the_audio(self, config: Config, indexed_call):
        base = "[A]_[0501111111]_2026-08-30_20-22-21"
        recording = indexed_call(base)

        result = _rm(config, [base, "--recording-only", "--permanent", "--force"])

        assert result == 0
        assert not recording.is_file()
        assert recording.with_suffix(".txt").is_file()
        assert sidecar.sidecar_path_for(recording).is_file()

    def test_clears_the_recording_field_but_nothing_else(
        self, config: Config, indexed_call
    ):
        base = "[A]_[0501111111]_2026-08-30_20-22-21"
        recording = indexed_call(base)
        sidecar.record_tag(recording, sidecar.Tag(general="x"), "m", "he")

        _rm(config, [base, "--recording-only", "--permanent", "--force"])

        data = sidecar.read(sidecar.sidecar_path_for(recording))
        assert data["recording"] is None
        assert data["stages"]["recording"] == {
            "status": "removed",
            "at": data["stages"]["recording"]["at"],
        }
        assert data["tag"]["general"] == "x"

    def test_a_call_with_no_recording_left_is_skipped_not_fatal(
        self, config: Config, indexed_call
    ):
        base = "[A]_[0501111111]_2026-08-30_20-22-21"
        recording = indexed_call(base)
        recording.unlink()

        result = _rm(config, [base, "--recording-only", "--permanent", "--force"])

        assert result == 0
        assert sidecar.sidecar_path_for(recording).is_file()

    def test_full_removal_still_deletes_everything(self, config: Config, indexed_call):
        base = "[A]_[0501111111]_2026-08-30_20-22-21"
        recording = indexed_call(base)

        _rm(config, [base, "--permanent", "--force"])

        assert not recording.is_file()
        assert not recording.with_suffix(".txt").is_file()
        assert not sidecar.sidecar_path_for(recording).is_file()

    @pytest.mark.parametrize("given", ["base", "translation"])
    def test_full_removal_includes_translation_and_speaker_labels(
        self, config: Config, indexed_call, given: str
    ):
        base = "[A]_[0501111111]_2026-08-30_20-22-21"
        recording = indexed_call(base)
        derived = [
            sidecar.translation_path_for(recording),
            sidecar.speakers_path_for(recording),
            sidecar.speakers_json_path_for(recording),
        ]
        for path in derived:
            path.write_text("x", encoding="utf-8")

        name = base if given == "base" else derived[0].name
        assert _rm(config, [name, "--permanent", "--force"]) == 0

        assert not recording.is_file()
        assert not any(path.exists() for path in derived)


class TestDateFilters:
    def test_older_than_selects_only_calls_past_the_cutoff(
        self, config: Config, indexed_call
    ):
        old_date = (date.today() - timedelta(days=100)).isoformat()
        new_date = (date.today() - timedelta(days=1)).isoformat()
        old_base = f"[Old]_[0501111111]_{old_date}_10-00-00"
        new_base = f"[New]_[0502222222]_{new_date}_10-00-00"
        old_recording = indexed_call(old_base)
        new_recording = indexed_call(new_base)
        index.build(config)

        result = _rm(
            config, ["--older-than", "30", "--recording-only", "--permanent", "--force"]
        )

        assert result == 0
        assert not old_recording.is_file()
        assert new_recording.is_file()

    def test_since_and_until_combine_like_index_dash_l(
        self, config: Config, indexed_call
    ):
        keep = indexed_call("[Keep]_[0501111111]_2026-01-01_10-00-00")
        drop = indexed_call("[Drop]_[0502222222]_2026-06-15_10-00-00")
        index.build(config)

        result = _rm(
            config,
            [
                "--since",
                "2026-06-01",
                "--until",
                "2026-06-30",
                "--recording-only",
                "--permanent",
                "--force",
            ],
        )

        assert result == 0
        assert keep.is_file()
        assert not drop.is_file()

    def test_until_and_older_than_are_mutually_exclusive(self, config: Config):
        parser = cli.build_parser(config)
        with pytest.raises(SystemExit):
            parser.parse_args(["rm", "--until", "2026-01-01", "--older-than", "5"])

    def test_no_matches_is_reported_and_not_an_error(self, config: Config):
        index.build(config)
        result = _rm(config, ["--older-than", "9999"])
        assert result == 1


class TestBatchConfirmation:
    def test_declining_the_batch_prompt_skips_everything(
        self, config: Config, indexed_call, monkeypatch
    ):
        first = indexed_call("[A]_[0501111111]_2026-08-01_10-00-00")
        second = indexed_call("[B]_[0502222222]_2026-08-02_10-00-00")
        index.build(config)

        monkeypatch.setattr("builtins.input", lambda _prompt: "n")
        result = _rm(config, ["--contact", "050", "--recording-only", "--permanent"])

        assert result == 0
        assert first.is_file()
        assert second.is_file()

    def test_accepting_the_batch_prompt_removes_everything(
        self, config: Config, indexed_call, monkeypatch
    ):
        first = indexed_call("[A]_[0501111111]_2026-08-01_10-00-00")
        second = indexed_call("[B]_[0502222222]_2026-08-02_10-00-00")
        index.build(config)

        monkeypatch.setattr("builtins.input", lambda _prompt: "y")
        result = _rm(config, ["--contact", "050", "--recording-only", "--permanent"])

        assert result == 0
        assert not first.is_file()
        assert not second.is_file()

    def test_explicit_names_still_prompt_one_at_a_time(
        self, config: Config, indexed_call, monkeypatch
    ):
        first = indexed_call("[A]_[0501111111]_2026-08-01_10-00-00")
        second = indexed_call("[B]_[0502222222]_2026-08-02_10-00-00")

        replies = iter(["y", "n"])
        monkeypatch.setattr("builtins.input", lambda _prompt: next(replies))
        result = _rm(
            config,
            [first.stem, second.stem, "--recording-only", "--permanent"],
        )

        assert result == 0
        assert not first.is_file()
        assert second.is_file()


class TestTranscribe:
    def _run(self, config: Config, argv: list[str]):
        parser = cli.build_parser(config)
        args = parser.parse_args(["transcribe", *argv])
        return args.handler(args, config)

    def test_passes_language_and_model_through(
        self, config: Config, indexed_call, monkeypatch
    ):
        recording = indexed_call("[A]_[0501111111]_2026-08-30_20-22-21")
        seen: list[list[str]] = []

        real_run = subprocess.run

        def fake_run(command, **kwargs):
            if command[0] != config.scribe_command:
                return real_run(command, **kwargs)
            seen.append(command)
            recording.with_suffix(".txt").write_text("new text", encoding="utf-8")

        monkeypatch.setattr("calls.pipeline.subprocess.run", fake_run)
        result = self._run(
            config, [str(recording), "-l", "en", "-m", "m.bin", "-f", "--no-index"]
        )

        assert result == 0
        assert seen[0][-1] == str(recording)
        assert seen[0][1:5] == ["-l", "en", "-m", "m.bin"]

    def test_clears_what_was_derived_from_the_old_transcript(
        self, config: Config, indexed_call, monkeypatch
    ):
        recording = indexed_call("[A]_[0501111111]_2026-08-30_20-22-21")
        sidecar.record_tag(recording, sidecar.Tag(general="x"), "m", "he")
        sidecar.record_translation(recording, "old english", "m")
        sidecar.record_summary(recording, "old summary", "m")

        real_run = subprocess.run

        def fake_run(command, **kwargs):
            if command[0] != config.scribe_command:
                return real_run(command, **kwargs)
            recording.with_suffix(".txt").write_text("new text", encoding="utf-8")

        monkeypatch.setattr("calls.pipeline.subprocess.run", fake_run)
        assert self._run(config, [str(recording), "-f", "--no-index"]) == 0

        data = sidecar.read(sidecar.sidecar_path_for(recording))
        assert not sidecar.translation_path_for(recording).exists()
        assert "tag" not in data
        assert "summary" not in data
        for stage in ("topic", "translate", "summarize"):
            assert sidecar.stage_status(data, stage) == "missing"
        assert sidecar.stage_status(data, "scribe") == "ok"

    def test_a_failed_run_keeps_the_old_data(
        self, config: Config, indexed_call, monkeypatch
    ):
        recording = indexed_call("[A]_[0501111111]_2026-08-30_20-22-21")
        sidecar.record_translation(recording, "old english", "m")
        # The fixture's scribe command is not installed, so this fails.
        with pytest.raises(cli.pipeline.PipelineError):
            self._run(config, [str(recording), "-f", "--no-index"])
        assert sidecar.translation_path_for(recording).is_file()


class TestImportSelection:
    BASE = "[A]_[0501111111]_2026-08-30_20-22-21"

    def _import(self, config: Config, argv: list[str]):
        parser = cli.build_parser(config)
        args = parser.parse_args(["import", *argv])
        return args.handler(args, config)

    def test_only_the_named_call_is_acted_on(
        self, config: Config, make_call, make_original, monkeypatch
    ):
        chosen = make_call(self.BASE)
        other = make_call("[B]_[0502222222]_2026-08-31_10-00-00")
        make_original("[C]_[0503333333]_2026-09-01_10-00-00", "incoming")
        transcribed: list[str] = []

        def fake_transcribe(recording, config, quiet, lang=None, model=None):
            transcribed.append(f"{recording.stem}:{lang}")
            recording.with_suffix(".txt").write_text("text", encoding="utf-8")

        monkeypatch.setattr("calls.pipeline.transcribe", fake_transcribe)
        monkeypatch.setattr("calls.pipeline.sidecar.record_tag", lambda *a, **k: None)
        monkeypatch.setattr("calls.topic.Tagger.load", lambda *a, **k: _NoTagger())

        self._import(config, [str(chosen), "-l", "en", "--no-index"])

        assert transcribed == [f"{chosen.stem}:en"]
        assert not other.with_suffix(".txt").exists()
        # Nothing new was copied from the recorder.
        assert not (
            config.calls_dir / "[C]_[0503333333]_2026-09-01_10-00-00.opus"
        ).exists()

    def test_an_unknown_call_is_an_error(self, config: Config):
        assert self._import(config, [str(config.calls_dir / "nope.opus")]) == 1

    def test_match_copies_and_finishes_only_matching_recordings(
        self, config: Config, make_call, make_original, monkeypatch
    ):
        outstanding = make_call(self.BASE)
        make_original("[Dana]_[0503333333]_2026-09-01_10-00-00", "incoming")
        make_original("[Other]_[0504444444]_2026-09-02_10-00-00", "outgoing")
        transcribed: list[str] = []

        def fake_transcribe(recording, config, quiet, lang=None, model=None):
            transcribed.append(recording.stem)
            recording.with_suffix(".txt").write_text("text", encoding="utf-8")

        monkeypatch.setattr("calls.pipeline.transcribe", fake_transcribe)
        monkeypatch.setattr("calls.pipeline.sidecar.record_tag", lambda *a, **k: None)
        monkeypatch.setattr("calls.topic.Tagger.load", lambda *a, **k: _NoTagger())

        self._import(config, ["--match", "dana", "--no-index"])

        assert transcribed == ["[Dana]_[0503333333]_2026-09-01_10-00-00"]
        assert not (
            config.calls_dir / "[Other]_[0504444444]_2026-09-02_10-00-00.opus"
        ).exists()
        assert not outstanding.with_suffix(".txt").exists()

    def test_match_with_named_calls_is_an_error(self, config: Config):
        assert self._import(config, [str(config.calls_dir), "--match", "x"]) == 1


class _NoTagger:
    model_path = "m"

    def tag(self, text: str, lang: str):
        return sidecar.Tag(general="x")


class TestTopicAcceptsHash:
    def test_a_hash_prefix_resolves_to_the_call(
        self, config: Config, indexed_call, monkeypatch
    ):
        recording = indexed_call("[A]_[0501111111]_2026-08-30_20-22-21")
        index.build(config)
        hash_id = index.listing(config, index.Filters(), limit=1)[0]["hash"]
        seen: list[str] = []

        class FakeTagger:
            model_path = "m"

            def tag(self, text: str, lang: str):
                seen.append(text)
                return sidecar.Tag(general="x")

        monkeypatch.setattr("calls.topic.Tagger.load", lambda *a, **k: FakeTagger())
        parser = cli.build_parser(config)
        args = parser.parse_args(["topic", hash_id[:4]])

        assert args.handler(args, config) == 0
        assert seen == ["text"]
        assert (
            sidecar.stage_status(
                sidecar.read(sidecar.sidecar_path_for(recording)), "topic"
            )
            == "ok"
        )


class TestIndexRebuildsOnly:
    def test_rebuilds_without_printing_a_listing(
        self, config: Config, indexed_call, capsys
    ):
        indexed_call("[A]_[0501111111]_2026-08-30_20-22-21")
        parser = cli.build_parser(config)
        args = parser.parse_args(["index", "-q"])

        assert args.handler(args, config) == 0
        assert capsys.readouterr().out == ""
        assert len(index.listing(config, index.Filters(), 10)) == 1

    def test_no_longer_takes_query_flags(self, config: Config):
        with pytest.raises(SystemExit):
            cli.build_parser(config).parse_args(["index", "-l"])


class TestLsIds:
    def _run(self, config: Config, argv: list[str]):
        parser = cli.build_parser(config)
        args = parser.parse_args(["ls", *argv])
        return args.handler(args, config)

    def test_prints_only_hashes_of_the_matches(
        self, config: Config, indexed_call, capsys
    ):
        indexed_call("[A]_[0501111111]_2026-08-30_20-22-21", transcript="לוגים")
        claude = indexed_call(
            "[B]_[0502222222]_2026-08-29_20-22-21", transcript="לוגים"
        )
        indexed_call("[C]_[0503333333]_2026-08-28_20-22-21", transcript="משהו אחר")
        sidecar.record_translation(claude, "logs", "claude:sonnet")
        index.build(config)

        assert (
            self._run(config, ["-s", "לוגים", "--translation", "none,local", "--ids"])
            == 0
        )

        assert capsys.readouterr().out.split() == [
            index.call_hash("[A]_[0501111111]_2026-08-30_20-22-21")
        ]

    def test_ids_are_not_cut_at_the_display_limit(
        self, config: Config, indexed_call, capsys
    ):
        for day in range(1, 4):
            indexed_call(f"[A]_[0501111111]_2026-08-0{day}_20-22-21")
        index.build(config)

        assert self._run(config, ["--ids"]) == 0
        assert len(capsys.readouterr().out.split()) == 3

        assert self._run(config, ["--ids", "--limit", "2"]) == 0
        assert len(capsys.readouterr().out.split()) == 2

    def test_rejects_an_unknown_translation_state(self, config: Config):
        with pytest.raises(SystemExit):
            self._run(config, ["--translation", "none,openai"])


class TestListShowsEngine:
    def _run(self, config: Config, argv: list[str]):
        parser = cli.build_parser(config)
        args = parser.parse_args(argv)
        return args.handler(args, config)

    def test_translate_and_summarize_list_name_the_engine(
        self, config: Config, indexed_call, capsys
    ):
        local = indexed_call("[A]_[0501111111]_2026-08-30_20-22-21")
        claude = indexed_call("[B]_[0502222222]_2026-08-29_20-22-21")
        missing = indexed_call("[C]_[0503333333]_2026-08-28_20-22-21")
        sidecar.record_translation(local, "hi", "mlx-model")
        sidecar.record_translation(claude, "hi", "claude:sonnet")
        sidecar.record_summary(claude, "short", "claude:sonnet")
        paths = [str(local), str(claude), str(missing)]

        assert self._run(config, ["translate", "--list", *paths]) == 0
        assert capsys.readouterr().out.splitlines() == [
            f"{local.stem}  [translate: ok (local)]",
            f"{claude.stem}  [translate: ok (claude)]",
            f"{missing.stem}  [translate: missing]",
        ]

        assert self._run(config, ["summarize", "--list", *paths]) == 0
        assert capsys.readouterr().out.splitlines() == [
            f"{local.stem}  [summarize: missing]",
            f"{claude.stem}  [summarize: ok (claude)]",
            f"{missing.stem}  [summarize: missing]",
        ]


class TestListingTranslationMark:
    def test_marks_who_translated_each_call(self, config: Config, indexed_call, capsys):
        claude = indexed_call("[A]_[0501111111]_2026-08-30_20-22-21")
        local = indexed_call("[B]_[0502222222]_2026-08-29_20-22-21")
        indexed_call("[C]_[0503333333]_2026-08-28_20-22-21")
        sidecar.record_translation(claude, "hi", "claude:sonnet")
        sidecar.record_translation(local, "hi", "mlx-model")
        index.build(config)

        parser = cli.build_parser(config)
        args = parser.parse_args(["ls", "--color", "never"])
        assert args.handler(args, config) == 0

        lines = capsys.readouterr().out.splitlines()
        assert lines[0].endswith("  ✦ #" + index.call_hash(claude.stem))
        assert lines[1].endswith("  · #" + index.call_hash(local.stem))
        assert lines[2].endswith(
            "  #" + index.call_hash("[C]_[0503333333]_2026-08-28_20-22-21")
        )
