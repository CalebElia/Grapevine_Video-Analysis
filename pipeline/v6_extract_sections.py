# pipeline/v6_extract_sections.py
"""
V6: Section-level LLM extraction (text only).

For each section boundary from V5, collects the speaker turns within that section
and calls Gemini to extract structured section data.

Usage:
  python pipeline/v6_extract_sections.py <video_id>

Outputs:
  processing/{video_id}/v6_extracts.json
"""
import argparse
import json
import os
import re

import google.generativeai as genai

from pipeline.utils import (
    is_cached,
    load_json,
    make_section_id,
    processing_path,
    seconds_to_timestamp,
    write_json,
)

genai.configure(api_key=os.environ["GEMINI_API_KEY"])


def get_turns_for_section(turns: list[dict], start_sec: float, end_sec: float) -> list[dict]:
    """Return turns that overlap with [start_sec, end_sec]."""
    return [t for t in turns if t["end"] > start_sec and t["start"] < end_sec]


def build_section_transcript(section_turns: list[dict]) -> str:
    """Format turns as readable transcript for LLM."""
    lines = []
    for t in section_turns:
        lines.append(f"[{t['start_timestamp']}] {t['speaker_id']} ({t['constituency_group']}): {t['verbatim_text']}")
        for inj in t.get("interjections", []):
            lines.append(f"  [INTERJECTION {inj['timestamp']}] {inj['speaker_id']}: {inj['text']}")
    return "\n".join(lines)


def extract_section(
    section_topic: str,
    section_transcript: str,
    speaker_ids_in_section: list[str],
) -> dict:
    """Call Gemini to extract structured data from one section's transcript."""
    model = genai.GenerativeModel("gemini-2.5-pro")

    prompt = f"""Analyze this city government meeting section and extract structured information.

SECTION TOPIC: {section_topic}
SPEAKERS IN SECTION: {speaker_ids_in_section}

TRANSCRIPT:
{section_transcript[:60000]}

Extract the following as valid JSON:
{{
  "section_summary": "2-3 sentence summary of what was discussed and any outcomes",
  "funding_discussed": "one sentence if funding was discussed, or null",
  "barriers_named": "one sentence if barriers were named, or null",
  "coalition_named": "one sentence if coalition members were named, or null",
  "legislation_named": "one sentence if legislation was named, or null",
  "agreement_reached": "one sentence if an agreement was reached, or null",
  "support_opposition_reasons_stated": "one sentence summarizing stated reasons for support/opposition, or null",
  "speakers_in_section": [
    {{
      "speaker_id": "speaker_id_from_transcript",
      "inferred_role": "their apparent role (e.g., Commission Chair, Utility Lobbyist)",
      "position_summary": "one sentence on their stated position",
      "framing_used": "describe the narrative frame they used to argue their position",
      "stance_shift_within_session": false,
      "stance_shift_description": null
    }}
  ],
  "entities_discussed": [
    {{
      "entity_name": "Full name of the entity",
      "entity_type": "Program/Policy | Administrative Barrier | Organization | Legislation | Concept | Person",
      "definition_in_context": "how speakers defined or described this entity in this section",
      "mention_count": 5
    }}
  ]
}}

Only include entities that are substantively discussed (at least 2 mentions).
Only return valid JSON, no markdown fences."""

    response = model.generate_content(prompt)
    text = response.text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"[V6] Gemini returned non-JSON for section '{section_topic}'.\nRaw:\n{text}") from e


def main():
    """CLI entry point for V6 section-level extraction."""
    parser = argparse.ArgumentParser(description="V6: Section extraction")
    parser.add_argument("video_id")
    args = parser.parse_args()

    out_path = processing_path(args.video_id, "v6_extracts.json")
    if is_cached(out_path):
        print(f"[V6] Already complete: {out_path}")
        return

    sections_data = load_json(processing_path(args.video_id, "v5_sections.json"))
    turns_data = load_json(processing_path(args.video_id, "v4_turns.json"))
    turns = turns_data["turns"]
    sections = sections_data["sections"]

    extracts = []
    for i, section in enumerate(sections):
        section_turns = get_turns_for_section(turns, section["start_sec"], section["end_sec"])
        if not section_turns:
            print(f"[V6] Section {i+1}/{len(sections)}: no turns found, skipping.")
            continue

        transcript_text = build_section_transcript(section_turns)
        speaker_ids = list({t["speaker_id"] for t in section_turns})

        print(f"[V6] Extracting section {i+1}/{len(sections)}: {section['section_topic'][:50]}...")
        extracted = extract_section(section["section_topic"], transcript_text, speaker_ids)

        extracts.append({
            "section_id": make_section_id(args.video_id, section["start_sec"]),
            "section_topic": section["section_topic"],
            "start_sec": section["start_sec"],
            "end_sec": section["end_sec"],
            "start_timestamp": seconds_to_timestamp(section["start_sec"]),
            "end_timestamp": seconds_to_timestamp(section["end_sec"]),
            **extracted,
        })

    write_json(out_path, {"sections": extracts})
    print(f"[V6] Done → {out_path}  ({len(extracts)} sections extracted)")


if __name__ == "__main__":
    main()
