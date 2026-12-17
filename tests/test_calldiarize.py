"""The pure parts of scripts/calldiarize: no ML models are loaded here.

The script is a standalone uv script (its heavy imports live inside
functions), so it is loaded from its path rather than imported as a package.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "calldiarize"


@pytest.fixture(scope="module")
def cd() -> Iterator[ModuleType]:
    loader = importlib.machinery.SourceFileLoader("calldiarize", str(SCRIPT))
    spec = importlib.util.spec_from_loader("calldiarize", loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    # dataclasses look the module up in sys.modules while it executes
    sys.modules["calldiarize"] = module
    try:
        loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop("calldiarize", None)


SRT = """1
00:00:00,510 --> 00:00:01,030
מה קורה?

2
00:00:01,560 --> 00:00:03,060
בעיות על
פרודקשן.

3
00:01:02,000 --> 00:01:04,500


4
01:00:00.000 --> 01:00:01.250
אוקיי
"""


def test_parse_srt_reads_times_and_joins_lines(cd: ModuleType) -> None:
    segs = cd.parse_srt(SRT)
    assert [(s.start, s.end, s.text) for s in segs] == [
        (0.51, 1.03, "מה קורה?"),
        (1.56, 3.06, "בעיות על פרודקשן."),
        (3600.0, 3601.25, "אוקיי"),
    ]


def test_parse_srt_empty(cd: ModuleType) -> None:
    assert cd.parse_srt("") == []


def test_contact_from_name(cd: ModuleType) -> None:
    stem = "[Ariel Hanemann]_[0525252145]_2026-09-15_11-09-23"
    assert cd.contact_from_name(stem) == "Ariel Hanemann"
    assert cd.contact_from_name("[1455]_[1455]_2026-08-30_20-22-21") == "1455"
    assert cd.contact_from_name("recording.opus") is None


def test_present_speakers_needs_minimum_overlap(cd: ModuleType) -> None:
    turns = [(0.0, 2.0, "A"), (1.9, 4.0, "B")]
    assert cd.present_speakers(0.5, 2.5, turns, 0.25) == {"A", "B"}
    assert cd.present_speakers(0.5, 2.0, turns, 0.25) == {"A"}  # B only 0.1 s
    assert cd.present_speakers(5.0, 6.0, turns, 0.25) == set()


@pytest.mark.parametrize(
    ("both", "score", "expected"),
    [
        (True, 0.5, "both"),
        (False, 0.09, "me"),
        (False, -0.09, "them"),
        (False, 0.08, "unknown"),
        (False, -0.08, "unknown"),
        (False, 0.0, "unknown"),
    ],
)
def test_decide(cd: ModuleType, both: bool, score: float, expected: str) -> None:
    assert cd.decide(both, score) == expected


def test_merge_turns_joins_same_speaker(cd: ModuleType) -> None:
    S = cd.Segment
    segs = [S(0, 1, "a", "me"), S(1, 2, "b", "me"), S(2, 3, "c", "them")]
    turns = cd.merge_turns(segs)
    assert [(t.start, t.end, t.text, t.speaker) for t in turns] == [
        (0, 2, "a b", "me"),
        (2, 3, "c", "them"),
    ]
    assert segs[0].text == "a"  # inputs are not mutated


def test_render_names_and_timestamps(cd: ModuleType) -> None:
    S = cd.Segment
    segs = [S(0.5, 1, "hi", "me"), S(65, 66, "yo", "both"), S(70, 71, "mm", "unknown")]
    out = cd.render("call", segs, "Me", "Ariel", 0.3)
    assert out.splitlines() == [
        "# call",
        "",
        "[00:00] Me: hi",
        "[01:05] Me+Ariel: yo",
        "[01:10] ?: mm",
    ]


def test_render_warns_on_low_margin_and_single_speaker(cd: ModuleType) -> None:
    assert "WARNING: unsure" in cd.render("c", [], "Me", "Ariel", 0.05)
    assert "WARNING: only one speaker" in cd.render("c", [], "Me", "Ariel", None)


@pytest.mark.parametrize(
    ("probe", "skip"),
    [
        ('  verdict:     duplicated mono ("fake stereo") - no speaker labels', False),
        ("  verdict:     mono - no speaker labels possible", False),
        ("  verdict:     separate channels - speaker labels", True),
        ("", False),
    ],
)
def test_needs_skip(cd: ModuleType, probe: str, skip: bool) -> None:
    assert cd.needs_skip(probe) is skip
