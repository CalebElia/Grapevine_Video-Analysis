# pipeline/v4_merge_turns.py
"""
V4: Merge Whisper micro-segments into speaker turns. Tag short interjections.

Usage:
  python pipeline/v4_merge_turns.py <video_id>

Outputs:
  processing/{video_id}/v4_turns.json
"""
import argparse
from typing import Optional

from pipeline.utils import (
    is_cached,
    load_json,
    make_segment_id,
    processing_path,
    seconds_to_timestamp,
    write_json,
)

INTERJECTION_MAX_SEC = 4.0


def collect_text(transcript_segments: list[dict], start: float, end: float) -> str:
    """Collect and concatenate transcript text for segments overlapping [start, end]."""
    texts = []
    for seg in transcript_segments:
        # Include segment if it overlaps with [start, end]
        if seg["end"] > start and seg["start"] < end:
            texts.append(seg["text"].strip())
    return " ".join(texts).strip()


def merge_turns(
    diarization_segments: list[dict],
    speaker_map: dict,
    transcript_segments: list[dict],
    video_id: str = "vid_unknown",
    interjection_max_sec: float = INTERJECTION_MAX_SEC,
) -> list[dict]:
    """
    Merge pyannote diarization segments into speaker turns.

    Algorithm:
    1. Iterate segments left-to-right. Each long segment (>= interjection_max_sec) begins a turn.
    2. When building a turn for speaker X, look ahead for a sandwiched interjection only if:
       - The output turns list is empty (X is the first speaker), OR
       - The last completed turn also belongs to X (X is holding the floor continuously).
    3. A sandwiched short segment is embedded as an interjection; the turn extends to include
       the immediately following same-speaker segment.
    4. Short segments that are not absorbed become standalone primary turns.
    5. Collect verbatim text for each turn from transcript_segments.
    """
    if not diarization_segments:
        return []

    # Enrich each segment with speaker_id
    enriched = []
    for seg in diarization_segments:
        info = speaker_map.get(seg["speaker"], {
            "speaker_id": seg["speaker"],
            "constituency_group": "unknown",
        })
        enriched.append({
            "start": seg["start"],
            "end": seg["end"],
            "pyannote_id": seg["speaker"],
            "speaker_id": info["speaker_id"],
            "constituency_group": info["constituency_group"],
            "duration": seg["end"] - seg["start"],
        })

    turns = []
    i = 0
    while i < len(enriched):
        seg = enriched[i]
        is_short = seg["duration"] < interjection_max_sec

        if is_short:
            # Short segment not yet absorbed — treat as standalone primary turn
            turns.append(_build_turn([seg], transcript_segments, video_id))
            i += 1
        else:
            # Long segment: start a primary turn for this speaker
            primary_speaker = seg["speaker_id"]
            turn_segs = [seg]
            j = i + 1

            # Only absorb sandwiched interjections when speaker is holding the floor
            # (either first turn ever, or same speaker had the previous turn).
            holding_floor = (
                len(turns) == 0
                or turns[-1]["speaker_id"] == primary_speaker
            )

            if holding_floor:
                # Look ahead: absorb exactly ONE sandwiched interjection + continuation
                if (
                    j < len(enriched)
                    and enriched[j]["duration"] < interjection_max_sec
                    and j + 1 < len(enriched)
                    and enriched[j + 1]["speaker_id"] == primary_speaker
                ):
                    turn_segs.append(enriched[j])      # the interjection
                    turn_segs.append(enriched[j + 1])  # the resuming segment
                    j += 2

            turns.append(_build_turn(turn_segs, transcript_segments, video_id))
            i = j

    return turns


def _build_turn(
    segments: list[dict],
    transcript_segments: list[dict],
    video_id: str,
) -> dict:
    """Build a turn dict from a list of diarization segments (first is primary speaker)."""
    primary = segments[0]
    interjection_segs = [s for s in segments[1:] if s["speaker_id"] != primary["speaker_id"]]

    start = primary["start"]
    end = segments[-1]["end"]

    interjections = []
    for inj in interjection_segs:
        interjections.append({
            "speaker_id": inj["speaker_id"],
            "text": collect_text(transcript_segments, inj["start"], inj["end"]),
            "timestamp": seconds_to_timestamp(inj["start"]),
        })

    verbatim = collect_text(transcript_segments, start, end)
    # Remove interjection text from verbatim (approximate: not splitting mid-word)
    for inj_seg in interjection_segs:
        inj_text = collect_text(transcript_segments, inj_seg["start"], inj_seg["end"])
        verbatim = verbatim.replace(inj_text, "").strip()

    return {
        "segment_id": make_segment_id(video_id, primary["speaker_id"], start),
        "segment_type": "primary",
        "speaker_id": primary["speaker_id"],
        "constituency_group": primary["constituency_group"],
        "start": start,
        "end": end,
        "start_timestamp": seconds_to_timestamp(start),
        "end_timestamp": seconds_to_timestamp(end),
        "speaking_duration_seconds": int(end - start),
        "verbatim_text": verbatim,
        "interjections": interjections,
    }


def main():
    """CLI entry point for V4 turn merge."""
    parser = argparse.ArgumentParser(description="V4: Merge speaker turns")
    parser.add_argument("video_id")
    args = parser.parse_args()

    out_path = processing_path(args.video_id, "v4_turns.json")
    if is_cached(out_path):
        print(f"[V4] Already complete: {out_path}")
        return

    diarization = load_json(processing_path(args.video_id, "v2_diarization.json"))
    transcript = load_json(processing_path(args.video_id, "v1_transcript.json"))
    speakers = load_json(processing_path(args.video_id, "v3_speakers.json"))

    turns = merge_turns(
        diarization_segments=diarization["segments"],
        speaker_map=speakers["speaker_map"],
        transcript_segments=transcript["segments"],
        video_id=args.video_id,
    )

    write_json(out_path, {"turns": turns})
    interjections = sum(len(t["interjections"]) for t in turns)
    print(f"[V4] Done → {out_path}  ({len(turns)} turns, {interjections} interjections embedded)")


if __name__ == "__main__":
    main()
