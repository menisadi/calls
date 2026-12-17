"""The `call` command: subcommands over one call archive.

Transcription itself stays a shell script (`scripts/callscribe`): it is an
ffmpeg/whisper-cli/awk pipeline with real portability workarounds, and it is
useful on arbitrary audio with no knowledge of this archive. `call import`
invokes it for new calls, and `call transcribe` re-runs it on existing ones.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import time
from datetime import date, timedelta
from pathlib import Path

from . import index, pipeline, sidecar
from .config import Config
from .index import Filters, format_duration
from .pipeline import ImportReport
from .sidecar import TRANSLATION_STATES

PROGRAM_NAME = "call"

_RESET = "\033[0m"
_BOLD = "\033[1m"
_DIM = "\033[2m"
_CYAN = "\033[36m"
_YELLOW = "\033[33m"
_BLUE = "\033[34m"
_RED = "\033[31m"

# The snippet() call in index.search() marks matches with these control
# characters rather than literal brackets, so they can't collide with
# punctuation that actually appears in a transcript.
_MATCH_START = "\x01"
_MATCH_END = "\x02"


def _warn(message: str) -> None:
    print(message, file=sys.stderr)


_COLOR_MODE = "auto"


def _use_color() -> bool:
    if _COLOR_MODE == "always":
        return True
    if _COLOR_MODE == "never":
        return False
    return sys.stdout.isatty() and "NO_COLOR" not in os.environ


def _style(text: str, *codes: str) -> str:
    if not text or not _use_color():
        return text
    return "".join(codes) + text + _RESET


def _render_snippet(snippet: str) -> str:
    text = " ".join(snippet.split())
    highlight = (_BOLD, _YELLOW) if _use_color() else ()
    start = "".join(highlight)
    end = _RESET if highlight else ""
    return text.replace(_MATCH_START, start).replace(_MATCH_END, end)


def _reporter(quiet: bool):
    def notify(message: str) -> None:
        if not quiet:
            _warn(message)

    return notify


_ARROW_STYLE = {"in": (_BLUE, _BOLD), "out": (_RED, _BOLD)}

# Shown before the hash in listings: who translated the call. Untranslated
# calls get nothing, so the common case stays uncluttered.
_TRANSLATION_MARK = {"claude": ("✦",), "local": ("·", _DIM)}


def _translation_mark(row: sqlite3.Row) -> str:
    # An index built before the column existed simply shows no marker.
    if "translation" not in row.keys():
        return ""
    mark = _TRANSLATION_MARK.get(row["translation"])
    if mark is None:
        return ""
    return _style(*mark) + " "


def _print_rows(
    rows: list[sqlite3.Row], show_snippet: bool, verbose: bool = False
) -> None:
    if not rows:
        _warn("no matching calls")
        return
    for row in rows:
        arrow = {"in": "<-", "out": "->"}.get(row["direction"], " ?")
        contact = row["contact"] or row["phone_raw"] or "?"
        print(
            f"{_style(row['date'] + ' ' + row['time'][:5], _DIM)} "
            f"{_style(arrow, *_ARROW_STYLE.get(row['direction'], (_DIM,)))} "
            f"{_style(contact, _BOLD, _CYAN)} "
            f"({format_duration(row['duration_seconds'])})  "
            f"{_style(row['tag'], _YELLOW)}  "
            f"{_translation_mark(row)}"
            f"{_style('#' + row['hash'], _DIM)}"
        )
        if verbose:
            print(_style(f"    {row['base']}", _DIM))
        if show_snippet and row["snippet"]:
            print(f"    {_render_snippet(row['snippet'])}")


def _rebuild(config: Config, notify) -> None:
    report = index.build(config)
    notify(f"indexed {report.indexed} calls into {config.db_path}")
    if report.without_transcript:
        notify(f"  {report.without_transcript} without a transcript")
    if report.without_tag:
        notify(f"  {report.without_tag} without a topic tag")
    for name in report.skipped:
        _warn(f"{PROGRAM_NAME}: skipped {name}: not a call sidecar")


def _report_import(report: ImportReport, notify) -> int:
    notify(f"copied {len(report.copied)} new recording(s)")
    if report.transcribed:
        notify(f"transcribed {len(report.transcribed)}")
    if report.tagged:
        notify(f"tagged {len(report.tagged)}")
    if report.failures:
        _warn(f"failed ({len(report.failures)}):")
        for name in report.failures:
            _warn(f"  {name}")
        return 1
    return 0


def cmd_import(args: argparse.Namespace, config: Config) -> int:
    notify = _reporter(args.quiet)
    report = ImportReport()

    if args.inputs and args.match:
        _warn(f"{PROGRAM_NAME} import: give calls or --match, not both")
        return 1
    if args.inputs:
        # Naming calls means acting on those calls only: nothing new is
        # copied from the recorder, and nothing else in the archive is touched.
        recordings = []
        for raw in args.inputs:
            resolved = _resolve_recording(raw, config)
            if resolved is None:
                return 1
            if not resolved.is_file() or (
                resolved.suffix.lower() not in config.audio_suffixes
            ):
                _warn(f"{PROGRAM_NAME}: no recording found for '{raw}'")
                return 1
            recordings.append(resolved)
    elif args.match:
        # Matching acts on the matching calls only, like naming them does.
        considered = pipeline.copy_new(config, report, args.dry_run, notify, args.match)
        recordings = [path for path in considered if path.is_file()]
    else:
        pipeline.copy_new(config, report, args.dry_run, notify)
        recordings = sidecar.all_recordings(config)
    plans = [
        pipeline.plan_for(recording, config, refresh=not args.dry_run)
        for recording in recordings
    ]
    complete = sum(1 for plan in plans if plan.is_complete)
    notify(f"{complete}/{len(plans)} calls already up to date")

    pipeline.finish(
        plans,
        config,
        args.lang,
        args.model,
        args.dry_run,
        args.quiet,
        notify,
        report,
    )

    if args.dry_run:
        return 0
    if not args.no_index:
        _rebuild(config, notify)
    return _report_import(report, notify)


def cmd_meta(args: argparse.Namespace, config: Config) -> int:
    notify = _reporter(args.quiet)

    recordings = [sidecar.resolve_input(raw, config) for raw in args.inputs]
    if args.all:
        recordings.extend(sidecar.all_recordings(config))
    if not recordings:
        _warn(f"{PROGRAM_NAME} meta: give a recording, or --all")
        return 1

    failures = 0
    for recording in recordings:
        if not recording.is_file():
            _warn(f"{PROGRAM_NAME}: no such recording: {recording}")
            failures += 1
            continue
        path = sidecar.sidecar_path_for(recording)
        existing = sidecar.read(path)
        data = sidecar.refresh(recording, config, args.direction, existing)
        if args.dry_run:
            print(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True))
            continue
        if data == existing:
            notify(f"{recording.stem}: unchanged")
            continue
        sidecar.write(path, data)
        stages = data["stages"]
        notify(
            f"{recording.stem}: scribe={stages['scribe']['status']} "
            f"topic={stages['topic']['status']} wrote {path.name}"
        )
    return 1 if failures else 0


def cmd_topic(args: argparse.Namespace, config: Config) -> int:
    from .topic import Tagger

    notify = _reporter(args.quiet)

    recordings = []
    for raw in args.inputs:
        resolved = _resolve_recording(raw, config)
        if resolved is None:
            return 1
        recordings.append(resolved)
    if args.last:
        recordings.extend(sidecar.all_recordings(config)[-1:])
    if args.untagged:
        recordings.extend(
            recording
            for recording in sidecar.all_recordings(config)
            if sidecar.stage_status(
                sidecar.read(sidecar.sidecar_path_for(recording)), "topic"
            )
            != "ok"
        )
    if not recordings:
        _warn(f"{PROGRAM_NAME} topic: give a transcript, or --last / --untagged")
        return 1

    notify(f"loading model: {args.model or config.model_for_lang(args.lang)}")
    tagger = Tagger.load(config, args.lang, args.model)

    failures = 0
    for recording in recordings:
        transcript = recording.with_suffix(".txt")
        if not transcript.is_file():
            _warn(f"{PROGRAM_NAME}: no transcript for {recording.name}")
            failures += 1
            continue
        notify(f"{recording.stem}: generating topic tag")
        tag = tagger.tag(transcript.read_text(encoding="utf-8"), args.lang)
        if not tag.is_present():
            _warn(f"{PROGRAM_NAME}: model produced no output for {transcript.name}")
            failures += 1
            continue
        if args.dry_run:
            print(tag.render())
            continue
        sidecar.record_tag(recording, tag, tagger.model_path, args.lang)
        notify(f"{recording.stem}: {tag.render()}")
    return 1 if failures else 0


def _resolve_hash(raw: str, config: Config) -> list[str]:
    """Base names matching `raw` as a hash prefix, or [] if the index can't say."""
    try:
        return index.resolve_hash(config, raw)
    except index.ArchiveIndexError:
        return []


def _resolve_recording(raw: str, config: Config) -> Path | None:
    """A transcript/sidecar/recording path, or a hash prefix from `call ls`.

    Shared by translate/summarize, and resolves the same way `call rm`/`call
    show` do: `raw` as a path first, then as a hash prefix. Returns None
    (having already warned) only when `raw` looks like a hash and matches
    more than one call; a path that simply doesn't exist yet is still
    returned as-is, so the caller's own "no transcript for X" error names the
    right call instead of a resolver-internal one.
    """
    resolved = sidecar.resolve_input(raw, config)
    if resolved.is_file():
        return resolved
    matches = _resolve_hash(raw, config)
    if len(matches) > 1:
        _warn(f"{PROGRAM_NAME}: '{raw}' matches multiple calls:")
        for match in matches:
            _warn(f"  {match}")
        return None
    if matches:
        found = sidecar.find_recording(
            config.calls_dir / matches[0], config.audio_suffixes
        )
        if found is not None:
            return found
    return resolved


def _contact_recordings(contact: str, config: Config) -> list[Path]:
    """Every recording matching a --contact filter, resolved to its audio file.

    Shared by translate/summarize (and mirrors `call rm --contact`): relies on
    the SQLite index for the contact/phone matching, so - like `rm --contact`
    - it needs a reasonably fresh `call index` to find everything.
    """
    filters = Filters(contact=contact, country_code=config.country_code)
    matches = index.listing(config, filters, limit=sys.maxsize)
    recordings = []
    for row in matches:
        recording = sidecar.find_recording(
            config.calls_dir / row["base"], config.audio_suffixes
        )
        if recording is not None:
            recordings.append(recording)
    return recordings


def _stage_line(recording: Path, stage: str) -> str:
    """One --list line: the call, the stage's status and, once done, its engine."""
    data = sidecar.read(sidecar.sidecar_path_for(recording))
    status = sidecar.stage_status(data, stage)
    if status == "ok":
        status = f"ok ({sidecar.stage_engine(data, stage)})"
    return f"{recording.stem}  [{stage}: {status}]"


def _load_backend(
    args: argparse.Namespace, config: Config, count: int, local_name: str, load_local
):
    """The engine for translate/summarize: local MLX, or the claude CLI.

    `load_local` loads the local model, named `local_name` in the progress
    line. For claude, announce that transcripts are sent out, and ask first
    when the run would start more than config.claude_confirm_above processes.
    Returns None if declined or unavailable.
    """
    from .claude import ClaudeBackend, ClaudeError

    if args.engine != "claude":
        _reporter(args.quiet)(f"loading model: {args.model or local_name}")
        return load_local(config, args.model)
    try:
        backend = ClaudeBackend.load(args.model or config.claude_model)
    except ClaudeError as exc:
        _warn(f"{PROGRAM_NAME}: {exc}")
        return None
    _reporter(args.quiet)(
        f"engine: {backend.model_path} (transcripts are sent to Claude)"
    )
    if count > config.claude_confirm_above and not args.yes:
        try:
            reply = input(
                f"This will start {count} claude processes "
                f"(limit {config.claude_confirm_above}, counts against your "
                "subscription usage). Continue? [y/N] "
            )
        except EOFError:
            reply = ""
        if reply.strip().lower() != "y":
            _reporter(args.quiet)("skipped")
            return None
    return backend


def cmd_translate(args: argparse.Namespace, config: Config) -> int:
    from .claude import ClaudeError
    from .translate import Translator

    notify = _reporter(args.quiet)

    recordings = []
    for raw in args.inputs:
        resolved = _resolve_recording(raw, config)
        if resolved is None:
            return 1
        recordings.append(resolved)
    if args.last:
        recordings.extend(sidecar.all_recordings(config)[-1:])
    if args.contact:
        matches = _contact_recordings(args.contact, config)
        if not matches:
            _warn(f"{PROGRAM_NAME}: no calls match contact '{args.contact}'")
            return 1
        if args.untranslated:
            matches = [
                recording
                for recording in matches
                if sidecar.stage_status(
                    sidecar.read(sidecar.sidecar_path_for(recording)), "translate"
                )
                != "ok"
            ]
        recordings.extend(matches)
    elif args.untranslated:
        recordings.extend(
            recording
            for recording in sidecar.all_recordings(config)
            if sidecar.stage_status(
                sidecar.read(sidecar.sidecar_path_for(recording)), "translate"
            )
            != "ok"
        )
    if not recordings:
        _warn(
            f"{PROGRAM_NAME} translate: give a transcript, or "
            "--last / --untranslated / --contact"
        )
        return 1
    if args.list:
        for recording in recordings:
            print(_stage_line(recording, "translate"))
        return 0

    translator = _load_backend(
        args, config, len(recordings), config.model_translate, Translator.load
    )
    if translator is None:
        return 1

    failures = 0
    for recording in recordings:
        transcript = recording.with_suffix(".txt")
        if not transcript.is_file():
            _warn(f"{PROGRAM_NAME}: no transcript for {recording.name}")
            failures += 1
            continue
        notify(f"{recording.stem}: translating")
        try:
            text = translator.translate(transcript.read_text(encoding="utf-8"))
        except ClaudeError as exc:
            _warn(f"{PROGRAM_NAME}: {exc}")
            failures += 1
            continue
        if not text:
            _warn(f"{PROGRAM_NAME}: model produced no output for {transcript.name}")
            failures += 1
            continue
        if args.dry_run:
            print(text)
            continue
        sidecar.record_translation(recording, text, translator.model_path)
        notify(
            f"{recording.stem}: wrote {sidecar.translation_path_for(recording).name}"
        )
    return 1 if failures else 0


def _pending(recording: Path, stage: str) -> bool:
    data = sidecar.read(sidecar.sidecar_path_for(recording))
    return sidecar.stage_status(data, stage) != "ok"


def cmd_diarize(args: argparse.Namespace, config: Config) -> int:
    notify = _reporter(args.quiet)

    recordings = []
    for raw in args.inputs:
        resolved = _resolve_recording(raw, config)
        if resolved is None:
            return 1
        if resolved.suffix.lower() not in config.audio_suffixes:
            _warn(f"{PROGRAM_NAME}: no recording found for '{raw}'")
            return 1
        recordings.append(resolved)
    if args.last:
        recordings.extend(sidecar.all_recordings(config)[-1:])
    if args.contact:
        matches = _contact_recordings(args.contact, config)
        if not matches:
            _warn(f"{PROGRAM_NAME}: no calls match contact '{args.contact}'")
            return 1
        if args.undiarized:
            matches = [r for r in matches if _pending(r, "diarize")]
        recordings.extend(matches)
    elif args.undiarized:
        recordings.extend(
            r for r in sidecar.all_recordings(config) if _pending(r, "diarize")
        )
    if not recordings:
        _warn(
            f"{PROGRAM_NAME} diarize: give a recording, or "
            "--last / --undiarized / --contact"
        )
        return 1
    if args.list:
        for recording in recordings:
            print(_stage_line(recording, "diarize"))
        return 0

    notify(f"labelling speakers in {len(recordings)} call(s)")
    # Only results written by this run count: a stale .speakers.json from an
    # earlier run must not be recorded as this run's success.
    started = time.time()
    status = pipeline.diarize(recordings, config, args.quiet)
    for recording in recordings:
        result = sidecar.speakers_json_path_for(recording)
        if not result.is_file() or result.stat().st_mtime < started:
            continue
        data = json.loads(result.read_text(encoding="utf-8"))
        sidecar.record_diarization(
            recording, str(data.get("pipeline") or ""), data.get("me_margin")
        )
    return 1 if status else 0


def cmd_summarize(args: argparse.Namespace, config: Config) -> int:
    from .claude import ClaudeError
    from .summarize import Summarizer

    notify = _reporter(args.quiet)

    recordings = []
    for raw in args.inputs:
        resolved = _resolve_recording(raw, config)
        if resolved is None:
            return 1
        recordings.append(resolved)
    if args.last:
        recordings.extend(sidecar.all_recordings(config)[-1:])
    if args.contact:
        matches = _contact_recordings(args.contact, config)
        if not matches:
            _warn(f"{PROGRAM_NAME}: no calls match contact '{args.contact}'")
            return 1
        if args.unsummarized:
            matches = [
                recording
                for recording in matches
                if sidecar.stage_status(
                    sidecar.read(sidecar.sidecar_path_for(recording)), "summarize"
                )
                != "ok"
            ]
        recordings.extend(matches)
    elif args.unsummarized:
        recordings.extend(
            recording
            for recording in sidecar.all_recordings(config)
            if sidecar.stage_status(
                sidecar.read(sidecar.sidecar_path_for(recording)), "summarize"
            )
            != "ok"
        )
    if not recordings:
        _warn(
            f"{PROGRAM_NAME} summarize: give a transcript, or "
            "--last / --unsummarized / --contact"
        )
        return 1
    if args.list:
        for recording in recordings:
            print(_stage_line(recording, "summarize"))
        return 0

    summarizer = _load_backend(
        args, config, len(recordings), config.model_summarize, Summarizer.load
    )
    if summarizer is None:
        return 1

    failures = 0
    for recording in recordings:
        translation = sidecar.translation_path_for(recording)
        if not translation.is_file():
            _warn(
                f"{PROGRAM_NAME}: no English translation for {recording.name} "
                f"(run `{PROGRAM_NAME} translate` first)"
            )
            failures += 1
            continue
        notify(f"{recording.stem}: summarizing")
        try:
            summary = summarizer.summarize(translation.read_text(encoding="utf-8"))
        except ClaudeError as exc:
            _warn(f"{PROGRAM_NAME}: {exc}")
            failures += 1
            continue
        if not summary:
            _warn(f"{PROGRAM_NAME}: model produced no output for {translation.name}")
            failures += 1
            continue
        if args.dry_run:
            print(summary)
            continue
        sidecar.record_summary(recording, summary, summarizer.model_path)
        notify(f"{recording.stem}: {summary}")
    return 1 if failures else 0


def cmd_index(args: argparse.Namespace, config: Config) -> int:
    _rebuild(config, _reporter(args.quiet))
    return 0


def cmd_ls(args: argparse.Namespace, config: Config) -> int:
    global _COLOR_MODE
    _COLOR_MODE = args.color
    filters = Filters(
        contact=args.contact,
        direction=args.direction,
        since=args.since,
        until=args.until,
        untagged=args.untagged,
        translation=args.translation,
        country_code=config.country_code,
    )
    # --ids feeds other commands, so a silent cut at the display default
    # would drop calls; it only stops early when --limit is given.
    limit = args.limit
    if limit is None:
        limit = sys.maxsize if args.ids else 50

    if args.search:
        rows = index.search(config, args.search, filters, limit)
    else:
        rows = index.listing(config, filters, limit)
    if args.ids:
        if not rows:
            _warn("no matching calls")
        for row in rows:
            print(row["hash"])
    else:
        _print_rows(rows, show_snippet=bool(args.search), verbose=args.verbose)
    return 0


def cmd_rm(args: argparse.Namespace, config: Config) -> int:
    notify = _reporter(args.quiet)

    names = list(args.names)
    # A filter-based selection can match many calls at once, so it gets one
    # confirmation for the whole batch below rather than the per-call prompt
    # that fits a short, explicit list of names.
    bulk = bool(args.contact or args.since or args.until or args.older_than is not None)
    if bulk:
        until = args.until
        if args.older_than is not None:
            until = (date.today() - timedelta(days=args.older_than)).isoformat()
        filters = Filters(
            contact=args.contact,
            since=args.since,
            until=until,
            country_code=config.country_code,
        )
        matches = index.listing(config, filters, limit=sys.maxsize)
        if not matches:
            _warn(f"{PROGRAM_NAME}: no calls match the given filters")
            return 1
        names.extend(row["base"] for row in matches)
    if not names:
        _warn(f"{PROGRAM_NAME}: nothing to remove")
        return 1

    # Resolve every name to its files up front, so a batch confirmation can
    # show the whole plan before anything is touched.
    plan: list[tuple[str, list[Path]]] = []
    for raw in names:
        base_name = pipeline.base_name_of(Path(raw).name)
        files = pipeline.matching_files(base_name, config)
        if not files:
            matches = _resolve_hash(raw, config)
            if len(matches) > 1:
                _warn(f"{PROGRAM_NAME}: '{raw}' matches multiple calls:")
                for match in matches:
                    _warn(f"  {match}")
                return 1
            if matches:
                base_name = matches[0]
                files = pipeline.matching_files(base_name, config)
        if not files:
            _warn(f"{PROGRAM_NAME}: nothing found for '{base_name}'")
            return 1

        if args.recording_only:
            files = [p for p in files if p.suffix.lower() in config.audio_suffixes]
            if not files:
                notify(f"{base_name}: no recording file (already removed?)")
                continue

        plan.append((base_name, files))

    if not plan:
        return 0

    for base_name, files in plan:
        tag = pipeline.call_tag(base_name, config)
        notify(f"{base_name}:")
        if tag:
            notify(f"  topic: {tag}")
        for path in files:
            notify(f"  file:  {path}")

    if args.dry_run:
        return 0

    if not args.force and bulk:
        reply = input(f"Remove the above {len(plan)} call(s)? [y/N] ").strip().lower()
        if reply != "y":
            notify("skipped")
            return 0

    removed = 0
    for base_name, files in plan:
        if not args.force and not bulk:
            reply = input(f"Remove {base_name}? [y/N] ").strip().lower()
            if reply != "y":
                notify(f"skipped {base_name}")
                continue
        pipeline.remove(files, args.permanent)
        if args.recording_only:
            for path in files:
                sidecar.record_recording_removed(path)
        notify(f"removed {base_name}")
        removed += 1

    if removed and not args.no_index:
        _rebuild(config, notify)
    return 0


def cmd_show(args: argparse.Namespace, config: Config) -> int:
    global _COLOR_MODE
    _COLOR_MODE = args.color

    raw = args.name
    base_name = pipeline.base_name_of(Path(raw).name)
    if not pipeline.matching_files(base_name, config):
        matches = _resolve_hash(raw, config)
        if len(matches) > 1:
            _warn(f"{PROGRAM_NAME}: '{raw}' matches multiple calls:")
            for match in matches:
                _warn(f"  {match}")
            return 1
        if matches:
            base_name = matches[0]

    transcript = config.calls_dir / f"{base_name}.txt"
    translation = config.calls_dir / f"{base_name}.en.txt"

    # "auto" prefers the English translation - the whole point of translating
    # is to make a call easier to read - but only where one actually exists,
    # so most of the archive (nothing translated yet) is unaffected.
    speakers = config.calls_dir / f"{base_name}.speakers.txt"
    showing_speakers = False
    if args.lang == "en" or (args.lang == "auto" and translation.is_file()):
        path, showing_en = translation, True
    elif speakers.is_file() and not args.plain:
        path, showing_en, showing_speakers = speakers, False, True
    else:
        path, showing_en = transcript, False

    if not path.is_file():
        kind = "translation" if showing_en else "transcript"
        _warn(f"{PROGRAM_NAME}: no {kind} for '{raw}'")
        return 1

    if not args.quiet:
        tag = pipeline.call_tag(base_name, config)
        header = _style(base_name, _BOLD, _CYAN)
        if showing_en:
            header += _style(" [en]", _DIM)
        if showing_speakers:
            header += _style(" [speakers]", _DIM)
        print(header)
        if tag:
            print(_style(tag, _YELLOW))
    text = path.read_text(encoding="utf-8")
    if showing_speakers:
        # The file starts with its own "# <base>" line, which the header
        # above already shows (and which is noise with --quiet).
        first, _, rest = text.partition("\n")
        if first == f"# {base_name}":
            text = rest.lstrip("\n")
    print(text, end="")
    return 0


def cmd_transcribe(args: argparse.Namespace, config: Config) -> int:
    notify = _reporter(args.quiet)

    recordings = []
    for raw in args.inputs:
        resolved = _resolve_recording(raw, config)
        if resolved is None:
            return 1
        if resolved.suffix.lower() not in config.audio_suffixes:
            _warn(f"{PROGRAM_NAME}: no recording found for '{raw}'")
            return 1
        recordings.append(resolved)

    done = 0
    for recording in recordings:
        if not args.force and recording.with_suffix(".txt").is_file():
            reply = (
                input(
                    f"Retranscribe {recording.stem}? Its tag, translation and "
                    "summary will be cleared. [y/N] "
                )
                .strip()
                .lower()
            )
            if reply != "y":
                notify(f"skipped {recording.stem}")
                continue
        notify(f"transcribing ({args.lang}): {recording.stem}")
        # Transcribe first: a failure must not clear a good transcript's
        # derived data.
        pipeline.transcribe(recording, config, args.quiet, args.lang, args.model)
        sidecar.clear_for_retranscribe(recording)
        refreshed = sidecar.refresh(recording, config)
        sidecar.write(sidecar.sidecar_path_for(recording), refreshed)
        if sidecar.stage_status(refreshed, "scribe") != "ok":
            _warn(f"{PROGRAM_NAME}: no usable transcript for {recording.stem}")
            return 1
        done += 1

    if done and not args.no_index:
        _rebuild(config, notify)
    return 0


def _add_lang_options(parser: argparse.ArgumentParser, config: Config) -> None:
    parser.add_argument(
        "-l",
        "--lang",
        choices=["he", "en"],
        default=config.lang,
        help="transcript/tag language (default: %(default)s)",
    )
    parser.add_argument(
        "-m", "--model", help="MLX model to use (overrides the language's default)"
    )


def _translation_states(value: str) -> list[str]:
    """Parse --translation's comma-separated list of states."""
    states = [part.strip() for part in value.split(",") if part.strip()]
    unknown = [state for state in states if state not in TRANSLATION_STATES]
    if not states or unknown:
        raise argparse.ArgumentTypeError(
            f"expected a comma-separated list of {', '.join(TRANSLATION_STATES)}"
        )
    return states


def build_parser(config: Config) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROGRAM_NAME,
        description="Import, transcribe, tag and search a phone call archive.",
        epilog=(
            "Environment:\n"
            f"  CALLS_DIR            Archive directory (default: {config.calls_dir})\n"
            f"  CALLS_PHONEREC_DIR   Recorder folder (default: {config.phonerec_dir})\n"
            f"  CALLS_DB             Index database (default: {config.db_path})\n"
            "  CALLS_SCRIBE         Transcription tool "
            f"(default: {config.scribe_command})\n"
            "  CALLS_DIARIZE        Speaker-labelling tool "
            f"(default: {config.diarize_command})\n"
            "  CALLS_MODEL_HE       MLX model for --lang he\n"
            "  CALLS_MODEL_EN       MLX model for --lang en\n"
            "  CALLS_MODEL_TRANSLATE  MLX model for `translate` "
            f"(default: CALLS_MODEL_HE)\n"
            "  CALLS_MODEL_SUMMARIZE  MLX model for `summarize` "
            f"(default: CALLS_MODEL_EN)\n"
            f"  CALLS_LANG           Default language (default: {config.lang})\n"
            f"  CALLS_MAX_TOKENS     Generation budget (default: {config.max_tokens})\n"
            "  CALLS_TRANSLATE_MAX_TOKENS  Translation generation ceiling "
            f"(default: {config.translate_max_tokens})\n"
            "  CALLS_SUMMARIZE_MAX_TOKENS  Summary generation ceiling "
            f"(default: {config.summarize_max_tokens})\n"
            f"  CALLS_ENGINE         translate/summarize engine: local or claude "
            f"(default: {config.engine})\n"
            "  CALLS_CLAUDE_MODEL   Model alias for --engine claude "
            f"(default: {config.claude_model})\n"
            "  CALLS_CLAUDE_CONFIRM_ABOVE  Ask before a claude run over this "
            f"many calls (default: {config.claude_confirm_above})\n"
            f"  CALLS_COUNTRY_CODE   Country code for local numbers "
            f"(default: {config.country_code})"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "-q", "--quiet", action="store_true", help="suppress progress messages"
    )

    # Accept -q on either side of the subcommand, since both read naturally.
    # The subparser copy defaults to SUPPRESS rather than False: a plain
    # default would overwrite `call -q index` back to False, which is the
    # standard argparse trap with shared parent options.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        default=argparse.SUPPRESS,
        help="suppress progress messages",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    importer = subparsers.add_parser(
        "import",
        parents=[common],
        help="copy new recordings, then transcribe, tag and index what's outstanding",
        description=(
            "Copy each new recording out of the recorder's incoming/outgoing "
            "folders, then bring every call in the archive up to date. Each "
            "stage is skipped only when the call's sidecar says it already "
            "succeeded, so re-running is safe and a call left half-finished by "
            "an earlier failure is retried rather than abandoned. -l sets the "
            "spoken language for transcription as well as the tag language."
        ),
    )
    importer.add_argument(
        "inputs",
        nargs="*",
        help=(
            "only bring these calls up to date (recording, transcript or "
            "sidecar path, or the hash id shown by `call ls`), without "
            "copying anything new from the recorder"
        ),
    )
    importer.add_argument(
        "--match",
        action="append",
        metavar="TEXT",
        help=(
            "only copy and bring up to date recorder files whose name contains "
            "TEXT (case-insensitive; repeat to match any of several)"
        ),
    )
    importer.add_argument(
        "--dry-run", action="store_true", help="show what would be copied and run"
    )
    importer.add_argument(
        "--no-index", action="store_true", help="skip the final index rebuild"
    )
    _add_lang_options(importer, config)
    importer.set_defaults(handler=cmd_import)

    meta = subparsers.add_parser(
        "meta",
        parents=[common],
        help="create or refresh call metadata sidecars",
        description=(
            "Create or refresh the JSON sidecar holding a call's metadata and "
            "pipeline stage status. Safe to re-run: every derived field is "
            "recomputed from the filename, ffprobe and the transcript on disk, "
            "while the topic tag is preserved."
        ),
    )
    meta.add_argument("inputs", nargs="*", help="recording, transcript or sidecar path")
    meta.add_argument(
        "--all", action="store_true", help="refresh every recording in the archive"
    )
    meta.add_argument(
        "--direction",
        choices=["in", "out", "unknown"],
        help="record this direction instead of inferring it",
    )
    meta.add_argument(
        "--dry-run", action="store_true", help="print the sidecar without writing it"
    )
    meta.set_defaults(handler=cmd_meta)

    topic = subparsers.add_parser(
        "topic",
        parents=[common],
        help="generate a topic tag for a transcript",
        description=(
            "Generate a short topic tag (one general category plus one or two "
            "specific subjects) with a local model, and record it in the "
            "call's sidecar."
        ),
    )
    topic.add_argument("inputs", nargs="*", help="transcript or recording path")
    topic.add_argument(
        "--last", action="store_true", help="use the newest recording in the archive"
    )
    topic.add_argument(
        "--untagged", action="store_true", help="tag every call that has no tag yet"
    )
    topic.add_argument(
        "--dry-run", action="store_true", help="print the tag without writing it"
    )
    _add_lang_options(topic, config)
    topic.set_defaults(handler=cmd_topic)

    transcriber = subparsers.add_parser(
        "transcribe",
        parents=[common],
        help="(re)transcribe calls, e.g. in a different language",
        description=(
            "Run the transcription tool on existing calls, replacing their "
            "transcript. The tag, English translation and summary describe the "
            "old transcript, so they are cleared; run `call import` to tag "
            "again (pass -l to match the new language, since tagging otherwise "
            "uses CALLS_LANG)."
        ),
    )
    transcriber.add_argument(
        "inputs",
        nargs="+",
        help=(
            "recording, transcript or sidecar path, or the hash id shown by "
            "`call ls` (a unique prefix of it is enough)"
        ),
    )
    transcriber.add_argument(
        "-l",
        "--lang",
        choices=["he", "en", "auto"],
        default=config.lang,
        help="spoken language (default: %(default)s)",
    )
    transcriber.add_argument(
        "-m", "--model", help="whisper ggml model path (overrides the tool's default)"
    )
    transcriber.add_argument(
        "-f", "--force", action="store_true", help="do not ask for confirmation"
    )
    transcriber.add_argument(
        "--no-index", action="store_true", help="skip the index rebuild"
    )
    transcriber.set_defaults(handler=cmd_transcribe)

    translator = subparsers.add_parser(
        "translate",
        parents=[common],
        help="translate a transcript to English",
        description=(
            "Translate a Hebrew call transcript to English with a local "
            "model, writing it as '<base>.en.txt' next to the transcript."
        ),
    )
    translator.add_argument(
        "inputs",
        nargs="*",
        help=(
            "transcript or recording path, or the hash id shown by "
            "`call ls` (a unique prefix of it is enough)"
        ),
    )
    translator.add_argument(
        "--last", action="store_true", help="use the newest recording in the archive"
    )
    translator.add_argument(
        "--untranslated",
        action="store_true",
        help="translate every call with no English translation yet",
    )
    translator.add_argument(
        "--contact",
        help=(
            "translate every call matching this contact name or phone "
            "substring, regardless of whether it's already translated "
            "(combine with --untranslated to only pick up its pending calls)"
        ),
    )
    translator.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "generate the translation - same cost as a real run - and print "
            "it instead of writing it"
        ),
    )
    translator.add_argument(
        "--list",
        action="store_true",
        help=(
            "print which calls would be translated and their current "
            "status, without loading the model"
        ),
    )
    translator.add_argument(
        "-m",
        "--model",
        help="model to use for the chosen engine (MLX path, or claude alias)",
    )
    translator.add_argument(
        "--engine",
        choices=("local", "claude"),
        default=config.engine,
        help=(
            "local MLX model, or the `claude` CLI (opt-in: sends transcripts "
            f"to Claude; default: {config.engine})"
        ),
    )
    translator.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help=(
            "with --engine claude, don't ask for confirmation when the run "
            "exceeds CALLS_CLAUDE_CONFIRM_ABOVE calls"
        ),
    )
    translator.set_defaults(handler=cmd_translate)

    summarizer = subparsers.add_parser(
        "summarize",
        parents=[common],
        help="generate a short English summary of a call",
        description=(
            "Generate a short (a few sentences) English summary of a call "
            "from its translation, and record it in the call's sidecar. "
            "Requires `call translate` to have already produced an English "
            "version."
        ),
    )
    summarizer.add_argument(
        "inputs",
        nargs="*",
        help=(
            "transcript or recording path, or the hash id shown by "
            "`call ls` (a unique prefix of it is enough)"
        ),
    )
    summarizer.add_argument(
        "--last", action="store_true", help="use the newest recording in the archive"
    )
    summarizer.add_argument(
        "--unsummarized",
        action="store_true",
        help="summarize every call with no summary yet",
    )
    summarizer.add_argument(
        "--contact",
        help=(
            "summarize every call matching this contact name or phone "
            "substring, regardless of whether it's already summarized "
            "(combine with --unsummarized to only pick up its pending calls)"
        ),
    )
    summarizer.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "generate the summary - same cost as a real run - and print it "
            "instead of writing it"
        ),
    )
    summarizer.add_argument(
        "--list",
        action="store_true",
        help=(
            "print which calls would be summarized and their current "
            "status, without loading the model"
        ),
    )
    summarizer.add_argument(
        "-m",
        "--model",
        help="model to use for the chosen engine (MLX path, or claude alias)",
    )
    summarizer.add_argument(
        "--engine",
        choices=("local", "claude"),
        default=config.engine,
        help=(
            "local MLX model, or the `claude` CLI (opt-in: sends transcripts "
            f"to Claude; default: {config.engine})"
        ),
    )
    summarizer.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help=(
            "with --engine claude, don't ask for confirmation when the run "
            "exceeds CALLS_CLAUDE_CONFIRM_ABOVE calls"
        ),
    )
    summarizer.set_defaults(handler=cmd_summarize)

    diarizer = subparsers.add_parser(
        "diarize",
        parents=[common],
        help="label who speaks when (you or the other person)",
        description=(
            "Label each transcript segment with its speaker - you, the "
            "contact, both, or unclear - writing '<base>.speakers.txt' next to "
            "the transcript. Runs the external speaker-labelling script "
            "(CALLS_DIARIZE), which needs your voiceprint and a few minutes "
            "per call; `call show` then prints the labelled version."
        ),
    )
    diarizer.add_argument(
        "inputs",
        nargs="*",
        help=(
            "recording, transcript or sidecar path, or the hash id shown by "
            "`call ls` (a unique prefix of it is enough)"
        ),
    )
    diarizer.add_argument(
        "--last", action="store_true", help="use the newest recording in the archive"
    )
    diarizer.add_argument(
        "--undiarized",
        action="store_true",
        help="label every call that has no speaker labels yet",
    )
    diarizer.add_argument(
        "--contact",
        help=(
            "label every call matching this contact name or phone substring, "
            "regardless of whether it's already labelled (combine with "
            "--undiarized to only pick up its pending calls)"
        ),
    )
    diarizer.add_argument(
        "--list",
        action="store_true",
        help="print which calls would be labelled and their current status",
    )
    diarizer.set_defaults(handler=cmd_diarize)

    idx = subparsers.add_parser(
        "index",
        parents=[common],
        help="rebuild the index from the sidecars",
        description="Rebuild the SQLite index from the sidecars.",
    )
    idx.set_defaults(handler=cmd_index)

    lister = subparsers.add_parser(
        "ls",
        parents=[common],
        help="list or search calls",
        description=(
            "List calls from the index, newest first, or search their "
            "transcripts with -s. Search is substring-based (FTS5 trigram), so "
            "queries need at least 3 characters and Hebrew prefixes do not "
            "hide matches."
        ),
        epilog=(
            "Examples:\n"
            "  call ls -s 'תקלה במערכת'          search the transcripts\n"
            "  call ls --contact 0525252145     list one contact's calls\n"
            "  call ls --untagged               find calls with no tag\n"
            "  call translate --engine claude $(call ls -s 'לוגים' "
            "--translation none,local --ids)\n"
            "                                    translate matches Claude "
            "hasn't done yet\n"
            "  call ls --color=always | less -RS\n"
            "                                    page with color, no wrapping\n"
            "\n"
            "In listings, a mark before the hash shows who translated the call:\n"
            "  ✦ Claude   · local model   (none) not translated"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    lister.add_argument("-s", "--search", help="full-text search across transcripts")
    lister.add_argument("--contact", help="filter by contact name or phone substring")
    lister.add_argument(
        "--direction", choices=["in", "out", "unknown"], help="filter by direction"
    )
    lister.add_argument("--since", help="only calls on or after YYYY-MM-DD")
    lister.add_argument("--until", help="only calls on or before YYYY-MM-DD")
    lister.add_argument(
        "--untagged", action="store_true", help="only calls with no topic tag"
    )
    lister.add_argument(
        "--translation",
        type=_translation_states,
        metavar="STATES",
        help=(
            "only calls whose translation is in this comma-separated list of "
            "none, local, claude (e.g. none,local = not translated by Claude)"
        ),
    )
    lister.add_argument(
        "--ids",
        action="store_true",
        help=(
            "print only the hash id of each matching call, one per line, for "
            "passing to other commands; lists every match unless --limit is given"
        ),
    )
    lister.add_argument(
        "--limit",
        type=int,
        default=None,
        help="maximum rows to show (default: 50, or no limit with --ids)",
    )
    lister.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="also show each call's base name",
    )
    lister.add_argument(
        "-C",
        "--color",
        choices=["auto", "always", "never"],
        default="auto",
        help="colorize output (default: %(default)s; use 'always' with less -R)",
    )
    lister.set_defaults(handler=cmd_ls)

    remover = subparsers.add_parser(
        "rm",
        parents=[common],
        help="remove a call's recording, transcript and sidecar together",
        description=(
            "Remove a call's recording, transcript, .srt (if any) and sidecar "
            "together, then rebuild the index. Files are moved to the trash "
            "unless --permanent is given. --recording-only deletes just the "
            "audio, keeping the transcript, translation, summary and tag."
        ),
    )
    remover.add_argument(
        "names",
        nargs="*",
        help=(
            "call base name, any of its files, or the hash id shown by "
            "`call ls` (a unique prefix of it is enough)"
        ),
    )
    remover.add_argument(
        "--contact",
        help="remove every call matching this contact name or phone substring",
    )
    remover.add_argument("--since", help="only calls on or after YYYY-MM-DD")
    date_bound = remover.add_mutually_exclusive_group()
    date_bound.add_argument("--until", help="only calls on or before YYYY-MM-DD")
    date_bound.add_argument(
        "--older-than",
        type=int,
        metavar="DAYS",
        help="only calls more than DAYS days old",
    )
    remover.add_argument(
        "--recording-only",
        action="store_true",
        help="delete only the audio file, keeping the transcript and sidecar",
    )
    remover.add_argument(
        "--permanent", action="store_true", help="delete outright instead of trashing"
    )
    remover.add_argument(
        "-f", "--force", action="store_true", help="do not ask for confirmation"
    )
    remover.add_argument(
        "--dry-run", action="store_true", help="show what would be removed"
    )
    remover.add_argument(
        "--no-index", action="store_true", help="skip the index rebuild"
    )
    remover.set_defaults(handler=cmd_rm)

    shower = subparsers.add_parser(
        "show",
        parents=[common],
        help="print a call's transcript",
        description=(
            "Print the transcript for one call, resolved the same way `call rm` "
            "resolves its argument: a base name, any of its files, or a unique "
            "hash prefix from `call ls`. Prints the English translation "
            "instead of the Hebrew transcript when one exists, unless --lang "
            "says otherwise. A Hebrew transcript is printed with speaker "
            "labels when `call diarize` has made them, unless --plain."
        ),
    )
    shower.add_argument(
        "name",
        help=(
            "call base name, any of its files, or the hash id shown by "
            "`call ls` (a unique prefix of it is enough)"
        ),
    )
    shower.add_argument(
        "-l",
        "--lang",
        choices=["auto", "he", "en"],
        default="auto",
        help=(
            "which version to print: auto prefers the English translation "
            "if one exists (default: %(default)s)"
        ),
    )
    shower.add_argument(
        "--plain",
        action="store_true",
        help=(
            "print the plain transcript even when a speaker-labelled one "
            "exists (from `call diarize`)"
        ),
    )
    shower.add_argument(
        "-C",
        "--color",
        choices=["auto", "always", "never"],
        default="auto",
        help="colorize the header (default: %(default)s)",
    )
    shower.set_defaults(handler=cmd_show)

    return parser


def main(argv: list[str] | None = None) -> int:
    config = Config.from_env()
    parser = build_parser(config)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    try:
        return int(args.handler(args, config))
    except KeyboardInterrupt:
        _warn("interrupted")
        return 130
    except (
        sidecar.SidecarError,
        index.ArchiveIndexError,
        pipeline.PipelineError,
    ) as exc:
        _warn(f"{PROGRAM_NAME}: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
