# tests/test_v4_merge_turns.py
import json
import pytest
from pathlib import Path
from pipeline.v4_merge_turns import merge_turns, collect_text
from pipeline.utils import make_segment_id


FIXTURES = Path(__file__).parent / "fixtures"


def load(name):
    return json.loads((FIXTURES / name).read_text())


@pytest.fixture
def diarization():
    return load("sample_diarization.json")["segments"]


@pytest.fixture
def speaker_map():
    return load("sample_speaker_map.json")


@pytest.fixture
def transcript():
    return load("sample_transcript_segments.json")


def test_short_turn_becomes_interjection(diarization, speaker_map, transcript):
    """SPEAKER_01 from 12.2-13.5 (1.3 sec) is surrounded by SPEAKER_00 → interjection."""
    turns = merge_turns(diarization, speaker_map, transcript)

    # First turn should be Jane's (SPEAKER_00), spanning 0.0–30.0
    jane_turn = turns[0]
    assert jane_turn["speaker_id"] == "Jane_Doe_Comm"
    assert jane_turn["start"] == 0.0
    assert abs(jane_turn["end"] - 30.0) < 1.0

    # Jane's turn should contain John's short interjection
    assert len(jane_turn["interjections"]) == 1
    assert jane_turn["interjections"][0]["speaker_id"] == "John_Smith_DTE"
    assert "accurate" in jane_turn["interjections"][0]["text"]


def test_long_turn_is_primary(diarization, speaker_map, transcript):
    """SPEAKER_01 from 30.2-45.0 (14.8 sec) is a primary turn (may absorb interjections)."""
    turns = merge_turns(diarization, speaker_map, transcript)
    john_turn = next(t for t in turns if t["speaker_id"] == "John_Smith_DTE" and t["start"] > 30.0)
    assert john_turn["segment_type"] == "primary"


def test_speaking_duration_computed(diarization, speaker_map, transcript):
    turns = merge_turns(diarization, speaker_map, transcript)
    for turn in turns:
        assert "speaking_duration_seconds" in turn
        assert isinstance(turn["speaking_duration_seconds"], int)
        assert turn["speaking_duration_seconds"] >= 0


def test_verbatim_text_populated(diarization, speaker_map, transcript):
    turns = merge_turns(diarization, speaker_map, transcript)
    for turn in turns:
        assert "verbatim_text" in turn
        assert len(turn["verbatim_text"]) > 0


def test_collect_text_basic(transcript):
    """collect_text returns text for segments overlapping [start, end]."""
    text = collect_text(transcript, 0.0, 12.0)
    assert "municipalization" in text


def test_collect_text_excludes_outside(transcript):
    text = collect_text(transcript, 30.2, 45.0)
    assert "reconsider" in text
    assert "municipalization" not in text


def test_segment_ids_stable(diarization, speaker_map, transcript):
    """Re-running merge_turns produces identical segment IDs."""
    turns1 = merge_turns(diarization, speaker_map, transcript, video_id="vid_test")
    turns2 = merge_turns(diarization, speaker_map, transcript, video_id="vid_test")
    ids1 = [t["segment_id"] for t in turns1]
    ids2 = [t["segment_id"] for t in turns2]
    assert ids1 == ids2


def test_segment_id_format(diarization, speaker_map, transcript):
    turns = merge_turns(diarization, speaker_map, transcript, video_id="vid_test")
    for turn in turns:
        assert turn["segment_id"].startswith("seg_")
        assert len(turn["segment_id"]) == 12


def test_segment_ids_unique(diarization, speaker_map, transcript):
    """All segment IDs within a video must be unique — no hash collisions."""
    turns = merge_turns(diarization, speaker_map, transcript, video_id="vid_test")
    ids = [t["segment_id"] for t in turns]
    assert len(ids) == len(set(ids)), f"Duplicate segment IDs: {ids}"


def test_john_short_turn_absorbed_as_interjection(diarization, speaker_map, transcript):
    """SPEAKER_00 (Jane) 'Thank you.' at 45.2-46.0 is sandwiched by SPEAKER_01 → interjection."""
    turns = merge_turns(diarization, speaker_map, transcript)
    # John's second primary turn should span 30.2 to 60.0 and include Jane's interjection
    john_turn = next(t for t in turns if t["speaker_id"] == "John_Smith_DTE" and t["start"] > 30.0)
    assert len(john_turn["interjections"]) == 1
    assert john_turn["interjections"][0]["speaker_id"] == "Jane_Doe_Comm"
