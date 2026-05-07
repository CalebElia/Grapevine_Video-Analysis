# tests/test_v8_assemble.py
import json
import pytest
from pathlib import Path
from pipeline.v8_assemble import assemble_section, validate_output, build_segment


FIXTURES = Path(__file__).parent / "fixtures"


def load(name):
    return json.loads((FIXTURES / name).read_text())


@pytest.fixture
def extracts():
    return load("sample_extracts.json")["sections"]


@pytest.fixture
def turns():
    return load("sample_turns.json")["turns"]


@pytest.fixture
def argumentation():
    return load("sample_argumentation.json")["argumentation"]


@pytest.fixture
def metadata():
    return {
        "source_id": "vid_yt_test123",
        "city_or_municipality": "Ann Arbor, MI",
        "governing_body": "Sustainability Commission",
        "body_description": "Test commission.",
        "attendance": ["Jane Doe"],
        "video_title": "Test Meeting",
        "published_date": "2025-10-13",
        "extracted_date": "2026-05-06",
        "gemini_file_uri": "files/abc",
        "meeting_summary": "Test meeting.",
        "youtube_chapters": [],
    }


def test_build_segment_includes_all_required_fields(turns, argumentation):
    turn = turns[0]
    arg = argumentation.get(turn["segment_id"])
    segment = build_segment(turn, arg)

    required = [
        "segment_id", "segment_type", "speaker_id", "constituency_group",
        "start_timestamp", "end_timestamp", "speaking_duration_seconds",
        "verbatim_text", "interjections", "audio_visual_context",
        "argumentation", "responds_to_segment_id", "citations",
    ]
    for field in required:
        assert field in segment, f"Missing field: {field}"


def test_build_segment_argumentation_structure(turns, argumentation):
    turn = turns[0]
    arg = argumentation.get(turn["segment_id"])
    segment = build_segment(turn, arg)

    assert segment["argumentation"]["stance_on_topic"] == "Support"
    assert segment["argumentation"]["core_claim"] != ""
    assert segment["audio_visual_context"]["inference_source"] == "multimodal_gemini"


def test_build_segment_fallback_when_no_argumentation(turns):
    turn = turns[0]
    segment = build_segment(turn, None)  # No argumentation data

    assert segment["argumentation"]["stance_on_topic"] == "Unclear"
    assert segment["audio_visual_context"]["inference_source"] == "missing"


def test_assemble_section_structure(extracts, turns, argumentation):
    section_extract = extracts[0]
    section_turns = [t for t in turns if t["start"] >= section_extract["start_sec"]
                     and t["end"] <= section_extract["end_sec"] + 100]
    assembled = assemble_section(section_extract, section_turns, argumentation)

    assert assembled["section_id"].startswith("sec_")
    assert len(assembled["segment_breakdown"]) > 0
    assert "speakers_in_section" in assembled
    assert "entities_discussed" in assembled


def test_validate_output_passes_valid(metadata, extracts, turns, argumentation):
    section_turns = [t for t in turns if t["start"] >= extracts[0]["start_sec"]
                     and t["end"] <= extracts[0]["end_sec"] + 100]
    section = assemble_section(extracts[0], section_turns, argumentation)
    output = {
        "video_metadata": {**metadata, "meeting_summary": "Test."},
        "meeting_sections": [section],
    }
    # Should not raise
    validate_output(output)


def test_validate_output_fails_missing_required_field(metadata, extracts, turns, argumentation):
    section_turns = [t for t in turns if t["start"] >= extracts[0]["start_sec"]
                     and t["end"] <= extracts[0]["end_sec"] + 100]
    section = assemble_section(extracts[0], section_turns, argumentation)
    output = {
        "video_metadata": {**metadata},
        "meeting_sections": [section],
    }
    # Remove a required field from video_metadata
    del output["video_metadata"]["body_description"]
    with pytest.raises(Exception):
        validate_output(output)
