# tests/test_utils.py
import pytest
from pathlib import Path
from pipeline.utils import (
    make_section_id,
    make_segment_id,
    seconds_to_timestamp,
    parse_timestamp,
    is_cached,
    load_json,
    write_json,
    processing_path,
    registry_path,
    output_path,
)


def test_make_section_id_is_deterministic():
    id1 = make_section_id("vid_abc123", 930.5)
    id2 = make_section_id("vid_abc123", 930.5)
    assert id1 == id2


def test_make_section_id_format():
    sid = make_section_id("vid_abc123", 930.5)
    assert sid.startswith("sec_")
    assert len(sid) == 12  # "sec_" + 8 hex chars


def test_make_section_id_rounds_to_nearest_10():
    # 930.5 and 932.1 both round to 930 → same ID
    assert make_section_id("vid_abc", 930.5) == make_section_id("vid_abc", 932.1)


def test_make_section_id_different_inputs_differ():
    assert make_section_id("vid_abc", 930.0) != make_section_id("vid_abc", 940.0)


def test_make_segment_id_is_deterministic():
    id1 = make_segment_id("vid_abc123", "Jane_Doe_Comm", 1090.3)
    id2 = make_segment_id("vid_abc123", "Jane_Doe_Comm", 1090.3)
    assert id1 == id2


def test_make_segment_id_format():
    sid = make_segment_id("vid_abc123", "Jane_Doe_Comm", 1090.3)
    assert sid.startswith("seg_")
    assert len(sid) == 12


def test_make_segment_id_differs_by_speaker():
    id_jane = make_segment_id("vid_abc", "Jane_Doe_Comm", 1090.0)
    id_john = make_segment_id("vid_abc", "John_Smith_DTE", 1090.0)
    assert id_jane != id_john


def test_seconds_to_timestamp():
    assert seconds_to_timestamp(0) == "00:00:00"
    assert seconds_to_timestamp(95) == "00:01:35"
    assert seconds_to_timestamp(3661) == "01:01:01"
    assert seconds_to_timestamp(930.7) == "00:15:30"


def test_parse_timestamp():
    assert parse_timestamp("00:00:00") == 0.0
    assert parse_timestamp("00:01:35") == 95.0
    assert parse_timestamp("01:01:01") == 3661.0


def test_is_cached_false_for_missing(tmp_path):
    assert is_cached(tmp_path / "missing.json") is False


def test_is_cached_false_for_empty_file(tmp_path):
    p = tmp_path / "empty.json"
    p.write_text("")
    assert is_cached(p) is False


def test_is_cached_true_for_existing_file(tmp_path):
    p = tmp_path / "data.json"
    p.write_text('{"key": "value"}')
    assert is_cached(p) is True


def test_write_and_load_json(tmp_path):
    data = {"key": "value", "num": 42}
    path = tmp_path / "sub" / "test.json"
    write_json(path, data)
    loaded = load_json(path)
    assert loaded == data


def test_processing_path():
    p = processing_path("vid_abc123", "v1_transcript.json")
    assert str(p) == "processing/vid_abc123/v1_transcript.json"


def test_registry_path():
    p = registry_path("body_001", "speaker_registry.json")
    assert str(p) == "registries/body_001/speaker_registry.json"


def test_output_path():
    p = output_path("vid_abc123")
    assert str(p) == "output/vid_abc123.json"
