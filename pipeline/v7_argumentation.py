# pipeline/v7_argumentation.py
"""
V7: Per-turn multimodal argumentation extraction.

Uses Gemini 2.5 Pro with the uploaded video (file_uri from V0) to extract
argumentation data for each speaker turn, seeing and hearing the speaker.

Usage:
  python pipeline/v7_argumentation.py <video_id>

Outputs:
  processing/{video_id}/v7_argumentation.json
"""
import argparse
import json
import os
import re
import time

import google.generativeai as genai

from pipeline.utils import (
    is_cached,
    load_json,
    processing_path,
    write_json,
)

genai.configure(api_key=os.environ["GEMINI_API_KEY"])

# Process this many turns per Gemini call (batch to reduce API round-trips)
BATCH_SIZE = 5


def extract_argumentation_batch(
    video_file: object,
    turns_batch: list[dict],
    section_topic: str,
    all_segment_ids: list[str],
) -> list[dict]:
    """
    Extract argumentation for a batch of turns via Gemini multimodal.
    Passes the full video context; requests analysis of specific timestamp ranges.
    """
    model = genai.GenerativeModel("gemini-2.5-pro")

    turns_info = []
    for t in turns_batch:
        turns_info.append({
            "segment_id": t["segment_id"],
            "speaker_id": t["speaker_id"],
            "constituency_group": t["constituency_group"],
            "start_timestamp": t["start_timestamp"],
            "end_timestamp": t["end_timestamp"],
            "verbatim_text": t["verbatim_text"][:500],
        })

    prompt = f"""You are watching a city government meeting video. Analyze the following speaker turns.

SECTION TOPIC: {section_topic}
ALL SEGMENT IDs IN THIS SECTION (for responds_to reference): {all_segment_ids}

TURNS TO ANALYZE:
{json.dumps(turns_info, indent=2)}

For each turn, watch the video between start_timestamp and end_timestamp.
You can see the speaker's face, gestures, and hear their actual tone of voice.

Return a JSON array with one object per turn, in the same order:
[
  {{
    "segment_id": "seg_xxxxxxxx",
    "core_claim": "The central argument in one sentence",
    "stance_on_topic": "Support | Oppose | Neutral | Unclear",
    "evidence_provided": "What evidence or reasoning did they cite? If none, say 'No specific evidence cited.'",
    "framing_used": "The narrative frame used — how they positioned the issue rhetorically",
    "tone": "2-3 words describing vocal tone (e.g., Urgent, Persuasive | Cautious, Warning)",
    "demeanor": "1-2 sentences on body language, eye contact, gestures as observed in video",
    "inference_source": "multimodal_gemini",
    "responds_to_segment_id": "seg_xxxxxxxx if speaker explicitly references a prior speaker's argument, else null",
    "citations": []
  }}
]

For responds_to_segment_id: only populate if the speaker verbally references or directly rebuts
a specific prior speaker by name or clear reference (e.g., "As Commissioner Doe just said...").
Only return valid JSON, no markdown fences."""

    for attempt in range(3):
        try:
            response = model.generate_content([video_file, prompt])
            text = response.text.strip()
            if text.startswith("```"):
                text = re.sub(r"^```(?:json)?\n?", "", text)
                text = re.sub(r"\n?```$", "", text)
            return json.loads(text)
        except Exception as e:
            if attempt < 2:
                print(f"[V7] Retrying batch ({attempt+1}/3): {e}")
                time.sleep(5)
            else:
                raise


def main():
    """CLI entry point for V7 multimodal argumentation extraction."""
    parser = argparse.ArgumentParser(description="V7: Multimodal argumentation extraction")
    parser.add_argument("video_id")
    args = parser.parse_args()

    out_path = processing_path(args.video_id, "v7_argumentation.json")
    if is_cached(out_path):
        print(f"[V7] Already complete: {out_path}")
        return

    metadata = load_json(processing_path(args.video_id, "metadata.json"))
    turns_data = load_json(processing_path(args.video_id, "v4_turns.json"))
    sections_data = load_json(processing_path(args.video_id, "v6_extracts.json"))

    turns = turns_data["turns"]
    sections = sections_data["sections"]

    # Re-use existing Gemini upload from V0 — no re-upload needed
    file_uri = metadata["gemini_file_uri"]
    file_name = file_uri.split("files/")[-1]
    video_file = genai.get_file(file_name)
    print(f"[V7] Using Gemini file: {file_uri}")

    argumentation_by_segment: dict[str, dict] = {}

    for section in sections:
        section_turns = [
            t for t in turns
            if t["end"] > section["start_sec"] and t["start"] < section["end_sec"]
        ]
        if not section_turns:
            continue

        all_segment_ids = [t["segment_id"] for t in section_turns]
        print(f"[V7] Section '{section['section_topic'][:40]}': {len(section_turns)} turns...")

        for batch_start in range(0, len(section_turns), BATCH_SIZE):
            batch = section_turns[batch_start:batch_start + BATCH_SIZE]
            results = extract_argumentation_batch(
                video_file=video_file,
                turns_batch=batch,
                section_topic=section["section_topic"],
                all_segment_ids=all_segment_ids,
            )
            for result in results:
                sid = result.get("segment_id")
                if sid:
                    argumentation_by_segment[sid] = result

    write_json(out_path, {"argumentation": argumentation_by_segment})
    print(f"[V7] Done → {out_path}  ({len(argumentation_by_segment)} turns analyzed)")


if __name__ == "__main__":
    main()
