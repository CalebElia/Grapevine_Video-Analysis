# pipeline/v8_assemble.py
"""
V8: Assemble final JSON from all pipeline intermediates and validate against schema.

Usage:
  python pipeline/v8_assemble.py <video_id>

Outputs:
  output/{video_id}.json
"""
import argparse
import json
from datetime import date
from pathlib import Path

import jsonschema

from pipeline.utils import (
    is_cached,
    load_json,
    processing_path,
    write_json,
)

OUTPUT_DIR = Path("output")
SCHEMA_PATH = Path(__file__).parent.parent / "schema" / "video_output_schema.json"


def build_segment(turn: dict, argumentation: dict | None) -> dict:
    """Merge a turn from V4 with its argumentation from V7 into a final segment."""
    if argumentation:
        valid_stances = {"Support", "Oppose", "Neutral", "Unclear"}
        raw_stance = argumentation.get("stance_on_topic", "Unclear")
        arg_obj = {
            "core_claim": argumentation.get("core_claim", ""),
            "stance_on_topic": raw_stance if raw_stance in valid_stances else "Unclear",
            "evidence_provided": argumentation.get("evidence_provided", ""),
            "framing_used": argumentation.get("framing_used", ""),
        }
        av_context = {
            "tone": argumentation.get("tone", ""),
            "demeanor": argumentation.get("demeanor", ""),
            "inference_source": argumentation.get("inference_source", "multimodal_gemini"),
        }
        responds_to = argumentation.get("responds_to_segment_id")
        raw_citations = argumentation.get("citations", [])
        citations = [
            c for c in raw_citations
            if isinstance(c, dict) and "cited_speaker_id" in c and "description" in c
        ]
    else:
        arg_obj = {
            "core_claim": "",
            "stance_on_topic": "Unclear",
            "evidence_provided": "",
            "framing_used": "",
        }
        av_context = {"tone": "", "demeanor": "", "inference_source": "missing"}
        responds_to = None
        citations = []

    return {
        "segment_id": turn["segment_id"],
        "segment_type": turn.get("segment_type", "primary"),
        "speaker_id": turn["speaker_id"],
        "constituency_group": turn.get("constituency_group", "unknown"),
        "start_timestamp": turn["start_timestamp"],
        "end_timestamp": turn["end_timestamp"],
        "speaking_duration_seconds": turn.get("speaking_duration_seconds", 0),
        "verbatim_text": turn.get("verbatim_text", ""),
        "interjections": turn.get("interjections", []),
        "audio_visual_context": av_context,
        "argumentation": arg_obj,
        "responds_to_segment_id": responds_to,
        "citations": citations,
    }


def assemble_section(
    section_extract: dict,
    section_turns: list[dict],
    argumentation_map: dict,
    speaker_info: dict,
) -> dict:
    """Assemble one section from its V6 extract + V4 turns + V7 argumentation."""
    segments = []
    for turn in section_turns:
        arg = argumentation_map.get(turn["segment_id"])
        segments.append(build_segment(turn, arg))

    enriched_speakers = []
    for spk in section_extract.get("speakers_in_section", []):
        sid = spk.get("speaker_id", "")
        info = speaker_info.get(sid, {})
        enriched_speakers.append({
            "speaker_id": sid,
            "constituency_group": info.get("constituency_group", spk.get("constituency_group", "unknown")) or "unknown",
            "constituency_group_notes": info.get("constituency_group_notes", spk.get("constituency_group_notes")),
            "inferred_role": spk.get("inferred_role", info.get("role", "")) or "",
            "position_summary": spk.get("position_summary", "") or "",
            "framing_used": spk.get("framing_used", "") or "",
            "stance_shift_within_session": spk.get("stance_shift_within_session", False) or False,
            "stance_shift_description": spk.get("stance_shift_description"),
        })

    return {
        "section_id": section_extract["section_id"],
        "section_topic": section_extract["section_topic"],
        "start_timestamp": section_extract["start_timestamp"],
        "end_timestamp": section_extract["end_timestamp"],
        "section_summary": section_extract.get("section_summary", ""),
        "funding_discussed": section_extract.get("funding_discussed"),
        "barriers_named": section_extract.get("barriers_named"),
        "coalition_named": section_extract.get("coalition_named"),
        "legislation_named": section_extract.get("legislation_named"),
        "agreement_reached": section_extract.get("agreement_reached"),
        "support_opposition_reasons_stated": section_extract.get("support_opposition_reasons_stated"),
        "speakers_in_section": enriched_speakers,
        "entities_discussed": section_extract.get("entities_discussed", []),
        "segment_breakdown": segments,
    }


def validate_output(output: dict) -> None:
    """Validate final JSON against schema. Raises jsonschema.ValidationError if invalid."""
    schema = json.loads(SCHEMA_PATH.read_text())
    jsonschema.validate(instance=output, schema=schema)


def main():
    """CLI entry point for V8 JSON assembly and validation."""
    parser = argparse.ArgumentParser(description="V8: Assemble final JSON")
    parser.add_argument("video_id")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / f"{args.video_id}.json"
    if is_cached(out_path):
        print(f"[V8] Already complete: {out_path}")
        return

    metadata = load_json(processing_path(args.video_id, "metadata.json"))
    turns_data = load_json(processing_path(args.video_id, "v4_turns.json"))
    extracts_data = load_json(processing_path(args.video_id, "v6_extracts.json"))
    v7_path = processing_path(args.video_id, "v7_argumentation.json")
    arg_data = load_json(v7_path) if Path(v7_path).exists() else {"argumentation": {}}

    turns = turns_data["turns"]
    sections = extracts_data["sections"]
    argumentation_map = arg_data["argumentation"]

    # Build speaker_id → info lookup from V3 for constituency_group enrichment
    v3_data = load_json(processing_path(args.video_id, "v3_speakers.json"))
    speaker_info = {
        v["speaker_id"]: v
        for v in v3_data.get("speaker_map", {}).values()
        if isinstance(v, dict) and "speaker_id" in v
    }

    assembled_sections = []
    for section in sections:
        section_turns = [
            t for t in turns
            if t["end"] > section["start_sec"] and t["start"] < section["end_sec"]
        ]
        assembled_sections.append(
            assemble_section(section, section_turns, argumentation_map, speaker_info)
        )

    section_summaries = [
        s["section_summary"] for s in assembled_sections if s.get("section_summary")
    ]
    meeting_summary = " ".join(section_summaries)

    output = {
        "video_metadata": {
            "source_id": metadata["source_id"],
            "city_or_municipality": metadata.get("city_or_municipality", ""),
            "governing_body": metadata.get("governing_body", ""),
            "body_description": metadata["body_description"],
            "attendance": [
                m["name"] if isinstance(m, dict) else m
                for m in metadata.get("governing_body_roster", [])
            ],
            "video_title": metadata["video_title"],
            "published_date": metadata["published_date"],
            "extracted_date": date.today().isoformat(),
            "gemini_file_uri": metadata.get("gemini_file_uri", ""),
            "meeting_summary": meeting_summary,
            "youtube_chapters": metadata.get("youtube_chapters", []),
        },
        "meeting_sections": assembled_sections,
    }

    print(f"[V8] Validating against schema...")
    validate_output(output)
    write_json(out_path, output)
    total_segments = sum(len(s["segment_breakdown"]) for s in assembled_sections)
    print(f"[V8] Done → {out_path}")
    print(f"     {len(assembled_sections)} sections, {total_segments} segments")


if __name__ == "__main__":
    main()
