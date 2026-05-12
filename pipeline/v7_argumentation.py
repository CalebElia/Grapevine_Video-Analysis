# pipeline/v7_argumentation.py
"""
V7: Per-turn multimodal argumentation extraction.

Uses Gemini 2.5 Pro with per-section video clips to extract argumentation data for
each speaker turn. Clips keep each Gemini call under the 1M token context limit —
the full video (~1.8M tokens for a 2-hour meeting) exceeds it. Partial results are
saved after each section so interrupted runs can resume without re-processing.

Usage:
  python pipeline/v7_argumentation.py <video_id>

Outputs:
  processing/{video_id}/v7_argumentation.json
"""
import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path

import google.generativeai as genai

from pipeline.utils import (
    is_cached,
    load_json,
    processing_path,
    seconds_to_timestamp,
    write_json,
)

genai.configure(api_key=os.environ["GEMINI_API_KEY"])

BATCH_SIZE = 5
MAX_CLIP_SECS = 600   # 10 min — ~158k tokens/call, keeps TPM well under 2M Tier 1 cap
OVERLAP_SECS = 60     # overlap at sub-clip boundaries so Gemini has context at the seam
INTER_BATCH_DELAY = 15  # seconds between calls — paces to ~4 RPM, well under API caps


def split_section_into_clips(start_sec: float, end_sec: float) -> list[tuple[float, float]]:
    """
    Return (clip_start, clip_end) pairs for a section.
    Single pair if section fits within MAX_CLIP_SECS; overlapping pairs if not.
    """
    if end_sec - start_sec <= MAX_CLIP_SECS:
        return [(start_sec, end_sec)]
    clips = []
    pos = start_sec
    while pos < end_sec:
        clip_end = min(pos + MAX_CLIP_SECS, end_sec)
        clips.append((pos, clip_end))
        if clip_end >= end_sec:
            break
        pos = clip_end - OVERLAP_SECS
    return clips


def get_section_clip_uri(
    video_id: str,
    video_path: str,
    clip_key: str,
    start_sec: float,
    end_sec: float,
) -> str:
    """
    Trim video to [start_sec, end_sec], upload to Gemini Files API, return URI.
    Caches URI in processing/{video_id}/v7_clips/{clip_key}.txt.
    Verifies cached URI is still active (48-hr TTL) before reusing.
    """
    clips_dir = Path(processing_path(video_id, "v7_clips"))
    clips_dir.mkdir(exist_ok=True)
    uri_cache = clips_dir / f"{clip_key}.txt"

    if uri_cache.exists():
        uri = uri_cache.read_text().strip()
        try:
            f = genai.get_file(uri.split("files/")[-1])
            if f.state.name == "ACTIVE":
                print(f"[V7] Using cached clip: {clip_key}")
                return uri
        except Exception:
            pass
        uri_cache.unlink(missing_ok=True)

    duration = end_sec - start_sec
    clip_path = clips_dir / f"{clip_key}.mp4"
    print(f"[V7] Trimming clip {clip_key} "
          f"({seconds_to_timestamp(start_sec)}–{seconds_to_timestamp(end_sec)}, "
          f"{duration/60:.1f} min)...")
    subprocess.run(
        ["ffmpeg", "-y", "-ss", str(start_sec), "-i", str(video_path),
         "-t", str(duration), "-c", "copy", str(clip_path)],
        check=True, capture_output=True,
    )

    for upload_attempt in range(3):
        try:
            print(f"[V7] Uploading clip {clip_key}...")
            uploaded = genai.upload_file(str(clip_path), mime_type="video/mp4")
            while uploaded.state.name == "PROCESSING":
                time.sleep(5)
                uploaded = genai.get_file(uploaded.name)
            break
        except Exception as e:
            if upload_attempt < 2:
                print(f"[V7] Upload error ({e}), retrying in 15s...")
                time.sleep(15)
            else:
                clip_path.unlink(missing_ok=True)
                raise

    clip_path.unlink(missing_ok=True)
    uri_cache.write_text(uploaded.uri)
    print(f"[V7] Clip ready: {uploaded.uri}")
    return uploaded.uri


def delete_clip(uri: str) -> None:
    """Delete a Gemini Files API file to free quota. Non-fatal if it fails."""
    try:
        genai.delete_file(uri.split("files/")[-1])
    except Exception:
        pass


def extract_argumentation_batch(
    clip_uri: str,
    turns_batch: list[dict],
    clip_offset: float,
    section_topic: str,
    all_segment_ids: list[str],
) -> list[dict]:
    """
    Extract argumentation for a batch of turns via Gemini multimodal.
    Timestamps passed to Gemini are clip-relative: absolute_sec - clip_offset.
    """
    model = genai.GenerativeModel("gemini-2.5-flash")
    video_file = genai.get_file(clip_uri.split("files/")[-1])

    turns_info = []
    for t in turns_batch:
        turns_info.append({
            "segment_id": t["segment_id"],
            "speaker_id": t["speaker_id"],
            "constituency_group": t["constituency_group"],
            "start_timestamp": seconds_to_timestamp(max(0.0, t["start"] - clip_offset)),
            "end_timestamp": seconds_to_timestamp(max(0.0, t["end"] - clip_offset)),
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

    for attempt in range(5):
        try:
            response = model.generate_content([video_file, prompt])
            text = response.text.strip()
            if text.startswith("```"):
                text = re.sub(r"^```(?:json)?\n?", "", text)
                text = re.sub(r"\n?```$", "", text)
            return json.loads(text)
        except Exception as e:
            if attempt == 4:
                raise
            is_rate_limit = (
                "429" in str(e)
                or "exhausted" in str(e).lower()
                or "quota" in str(e).lower()
            )
            if is_rate_limit:
                wait = [60, 120, 300, 600][attempt]
                print(f"[V7] Rate limit — waiting {wait}s before retry {attempt + 2}/5...")
                time.sleep(wait)
            else:
                print(f"[V7] Retrying batch ({attempt + 1}/5): {e}")
                time.sleep(5)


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
    video_path = metadata["video_path"]

    # Resume from a partial run if one exists
    partial_path = processing_path(args.video_id, "v7_argumentation_partial.json")
    if partial_path.exists():
        partial = load_json(partial_path)
        argumentation_by_segment: dict[str, dict] = partial.get("argumentation", {})
        completed_sections: set[str] = set(partial.get("completed_sections", []))
        print(f"[V7] Resuming: {len(argumentation_by_segment)} turns done, "
              f"{len(completed_sections)} sections complete.")
    else:
        argumentation_by_segment = {}
        completed_sections = set()

    for section in sections:
        section_id = section["section_id"]

        if section_id in completed_sections:
            print(f"[V7] Skipping completed: {section['section_topic'][:50]}")
            continue

        section_turns = [
            t for t in turns
            if t["end"] > section["start_sec"] and t["start"] < section["end_sec"]
        ]
        if not section_turns:
            completed_sections.add(section_id)
            continue

        all_segment_ids = [t["segment_id"] for t in section_turns]
        sub_clips = split_section_into_clips(section["start_sec"], section["end_sec"])
        print(f"[V7] Section '{section['section_topic'][:45]}': "
              f"{len(section_turns)} turns, {len(sub_clips)} clip(s)")

        for clip_idx, (clip_start, clip_end) in enumerate(sub_clips):
            clip_key = f"{section_id}_{clip_idx}"
            # Upper bound for turn assignment is the next clip's start, not this clip's end,
            # so turns in the overlap window are owned by the next clip (processed once only).
            turns_upper = sub_clips[clip_idx + 1][0] if clip_idx + 1 < len(sub_clips) else clip_end
            if clip_idx == 0:
                # First clip owns all section_turns before turns_upper — includes any turn
                # that crosses the section boundary from before (start < section_start).
                clip_turns = [t for t in section_turns if t["start"] < turns_upper]
            else:
                clip_turns = [
                    t for t in section_turns
                    if t["start"] >= clip_start and t["start"] < turns_upper
                ]
            if not clip_turns:
                continue

            clip_uri = get_section_clip_uri(
                args.video_id, video_path, clip_key, clip_start, clip_end
            )

            total_batches = (len(clip_turns) + BATCH_SIZE - 1) // BATCH_SIZE
            for batch_start in range(0, len(clip_turns), BATCH_SIZE):
                batch = clip_turns[batch_start:batch_start + BATCH_SIZE]
                batch_num = batch_start // BATCH_SIZE + 1
                print(f"[V7]   Clip {clip_idx + 1}/{len(sub_clips)}, "
                      f"batch {batch_num}/{total_batches}...")
                results = extract_argumentation_batch(
                    clip_uri=clip_uri,
                    turns_batch=batch,
                    clip_offset=clip_start,
                    section_topic=section["section_topic"],
                    all_segment_ids=all_segment_ids,
                )
                for result in results:
                    sid = result.get("segment_id")
                    if sid:
                        argumentation_by_segment[sid] = result
                time.sleep(INTER_BATCH_DELAY)

            delete_clip(clip_uri)
            # Save after each clip so a failed upload on clip N+1 doesn't lose clip N's work
            write_json(partial_path, {
                "argumentation": argumentation_by_segment,
                "completed_sections": list(completed_sections),
            })

        completed_sections.add(section_id)
        write_json(partial_path, {
            "argumentation": argumentation_by_segment,
            "completed_sections": list(completed_sections),
        })
        print(f"[V7]   Done. {len(argumentation_by_segment)} total turns analyzed so far.")

    write_json(out_path, {"argumentation": argumentation_by_segment})
    partial_path.unlink(missing_ok=True)
    print(f"[V7] Done → {out_path}  ({len(argumentation_by_segment)} turns analyzed)")


if __name__ == "__main__":
    main()
