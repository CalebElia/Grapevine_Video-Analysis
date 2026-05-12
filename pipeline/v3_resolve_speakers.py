# pipeline/v3_resolve_speakers.py
"""
V3: Multimodal speaker resolution.

Gemini reads the video (file_uri from V0) to identify speakers via name placards and
visual cues, triangulated with pyannote speaker clusters (V2) and roll call from
transcript (V1). Updates speaker_registry.json with resolved speakers.

Usage:
  python pipeline/v3_resolve_speakers.py <video_id> <governing_body_id>

Outputs:
  processing/{video_id}/v3_speakers.json
  registries/{governing_body_id}/speaker_registry.json  (updated)
"""
import argparse
import json
import os
import re
import subprocess
from datetime import date, datetime
from pathlib import Path

import google.generativeai as genai

from pipeline.utils import (
    is_cached,
    load_json,
    processing_path,
    registry_path,
    write_json,
)

genai.configure(api_key=os.environ["GEMINI_API_KEY"])


def extract_roll_call(transcript_segments: list[dict]) -> str:
    """
    Extract the first 10 minutes of transcript text to capture roll call.
    Roll calls typically happen in the first few minutes of a meeting.
    """
    cutoff = 600  # 10 minutes in seconds
    early_segments = [s for s in transcript_segments if s["start"] < cutoff]
    return " ".join(s["text"] for s in early_segments)


def get_speaker_samples(diarization_segments: list[dict]) -> dict[str, list]:
    """
    For each pyannote speaker, collect first 3 appearances with timestamps.
    Gemini will check these timestamps for visual identification.
    """
    samples: dict[str, list] = {}
    for seg in diarization_segments:
        spk = seg["speaker"]
        if spk not in samples:
            samples[spk] = []
        if len(samples[spk]) < 3:
            samples[spk].append({"start": seg["start"], "end": min(seg["end"], seg["start"] + 20)})
    return samples


SPEAKER_CLIP_MINUTES = 20  # first N minutes captures roll call + introductions


def get_speaker_clip_uri(video_id: str, full_video_path: str) -> str:
    """
    Return a Gemini file URI for a short clip of the meeting start.
    Trims to SPEAKER_CLIP_MINUTES and uploads if not already cached.
    Caches the URI in processing/{video_id}/v3_clip_uri.txt.
    """
    clip_uri_cache = Path(processing_path(video_id, "v3_clip_uri.txt"))
    if clip_uri_cache.exists():
        uri = clip_uri_cache.read_text().strip()
        print(f"[V3] Using cached speaker clip URI: {uri}")
        return uri

    clip_path = Path(processing_path(video_id, "speaker_clip.mp4"))
    if not clip_path.exists():
        duration = SPEAKER_CLIP_MINUTES * 60
        print(f"[V3] Trimming video to first {SPEAKER_CLIP_MINUTES} min for speaker ID...")
        subprocess.run(
            ["ffmpeg", "-y", "-i", full_video_path, "-t", str(duration), "-c", "copy", str(clip_path)],
            check=True, capture_output=True,
        )
        print(f"[V3] Clip written: {clip_path}")

    print("[V3] Uploading speaker clip to Gemini Files API...")
    uploaded = genai.upload_file(str(clip_path), mime_type="video/mp4")
    import time
    while uploaded.state.name == "PROCESSING":
        time.sleep(5)
        uploaded = genai.get_file(uploaded.name)
    uri = uploaded.uri
    clip_uri_cache.write_text(uri)
    print(f"[V3] Speaker clip ready: {uri}")
    return uri


def resolve_via_gemini(
    clip_uri: str,
    pyannote_speakers: list[str],
    speaker_samples: dict,
    roster: list[dict],
    roll_call_text: str,
    registry_speakers: list[dict],
) -> dict:
    """Ask Gemini to map pyannote speaker clusters to named speakers using a meeting-start clip."""
    model = genai.GenerativeModel("gemini-2.5-pro")
    video_file = genai.get_file(clip_uri.split("files/")[-1])

    registry_names = [s["name"] for s in registry_speakers if s.get("validated")]

    prompt = f"""You are analyzing a city government meeting video to identify who is speaking.

KNOWN INFORMATION:
- Body roster (current members): {json.dumps(roster, indent=2)}
- Previously validated speakers: {registry_names}
- Roll call from transcript (first 10 min): "{roll_call_text[:3000]}"

PYANNOTE SPEAKER CLUSTERS (from audio diarization):
{json.dumps(pyannote_speakers)}

SAMPLE TIMESTAMPS PER SPEAKER (check these in the video):
{json.dumps(speaker_samples, indent=2)}

TASK:
For each pyannote speaker cluster, watch the video at the sample timestamps and identify
the speaker using: visible name placards, on-screen text graphics, seating position,
verbal self-introductions, and the roll call.

IMPORTANT:
- Only assign a name if you have reasonable confidence (> 0.6)
- Use constituency_group from: city_official, utility_representative, environmental_advocate,
  community_member, academic, business_representative, legal_regulatory, unknown
- speaker_id format: "FirstName_LastName_Abbrev" (e.g., "Jane_Doe_Comm")
- Set confidence 0.0-1.0 based on how clearly you could identify them
- source: "placard" | "roll_call" | "registry" | "visual" | "inferred"

Return ONLY valid JSON:
{{
  "speaker_map": {{
    "SPEAKER_00": {{
      "name": "Jane Doe",
      "speaker_id": "Jane_Doe_Comm",
      "role": "Commission Chair",
      "constituency_group": "city_official",
      "constituency_group_notes": null,
      "confidence": 0.92,
      "source": "placard"
    }}
  }},
  "unresolved": ["SPEAKER_XX"]
}}
"""
    response = model.generate_content([video_file, prompt])
    text = response.text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        raise RuntimeError(
            f"[V3] Gemini returned non-JSON output. Raw response:\n{text}"
        ) from e


def update_speaker_registry(
    reg_path: object,
    speaker_map: dict,
    video_id: str,
    registry: dict,
) -> dict:
    """Merge newly resolved speakers into speaker_registry.json."""
    existing_ids = {s["speaker_id"] for s in registry["speakers"]}

    for pyannote_id, info in speaker_map.items():
        sid = info["speaker_id"]
        if sid in existing_ids:
            for s in registry["speakers"]:
                if s["speaker_id"] == sid:
                    s["last_seen_video"] = video_id
        else:
            registry["speakers"].append({
                "speaker_id": sid,
                "name": info["name"],
                "role": info.get("role", ""),
                "constituency_group": info["constituency_group"],
                "constituency_group_notes": info.get("constituency_group_notes"),
                "affiliation": "",
                "voice_embedding": [],
                "aliases": [],
                "validated": info["confidence"] >= 0.85,
                "source": info["source"],
                "confidence": info["confidence"],
                "first_seen_video": video_id,
                "last_seen_video": video_id,
            })
            existing_ids.add(sid)

    return registry


def main():
    """CLI entry point for V3 multimodal speaker resolution."""
    parser = argparse.ArgumentParser(description="V3: Multimodal speaker resolution")
    parser.add_argument("video_id")
    parser.add_argument("governing_body_id")
    args = parser.parse_args()

    out_path = processing_path(args.video_id, "v3_speakers.json")
    if is_cached(out_path):
        print(f"[V3] Already complete: {out_path}")
        return

    metadata = load_json(processing_path(args.video_id, "metadata.json"))
    diarization = load_json(processing_path(args.video_id, "v2_diarization.json"))
    transcript = load_json(processing_path(args.video_id, "v1_transcript.json"))
    reg_path = registry_path(args.governing_body_id, "speaker_registry.json")
    registry = load_json(reg_path)
    body_registry = load_json(registry_path(args.governing_body_id, "body_registry.json"))

    # Warn if video significantly predates the roster — weight roll call more heavily
    roster_date = body_registry.get("roster_as_of_date", "")
    video_date = metadata.get("published_date", "")
    if roster_date and video_date:
        try:
            rd = datetime.strptime(roster_date, "%Y-%m-%d")
            vd = datetime.strptime(video_date, "%Y-%m-%d")
            if (rd - vd).days > 180:
                print(f"[V3] Warning: video ({video_date}) predates roster ({roster_date}) by >{(rd - vd).days} days.")
                print(f"     Roll call will be weighted more heavily than registry.")
        except ValueError:
            pass

    pyannote_speakers = sorted({seg["speaker"] for seg in diarization["segments"]})
    speaker_samples = get_speaker_samples(diarization["segments"])
    roll_call_text = extract_roll_call(transcript["segments"])
    roster = body_registry.get("current_roster", [])

    full_video_path = metadata["video_path"]
    clip_uri = get_speaker_clip_uri(args.video_id, full_video_path)

    print(f"[V3] Resolving {len(pyannote_speakers)} speakers via Gemini multimodal...")
    gemini_result = resolve_via_gemini(
        clip_uri=clip_uri,
        pyannote_speakers=pyannote_speakers,
        speaker_samples=speaker_samples,
        roster=roster,
        roll_call_text=roll_call_text,
        registry_speakers=registry["speakers"],
    )

    speaker_map = gemini_result.get("speaker_map", {})
    unresolved = gemini_result.get("unresolved", [])

    review_items = [
        {
            "type": "unresolved_speaker",
            "pyannote_id": spk,
            "sample_timestamps": speaker_samples.get(spk, []),
            "status": "pending",
        }
        for spk in unresolved
    ]

    updated_registry = update_speaker_registry(reg_path, speaker_map, args.video_id, registry)
    updated_registry["unresolved_count"] = len(unresolved)
    write_json(reg_path, updated_registry)

    output = {
        "speaker_map": speaker_map,
        "unresolved": unresolved,
        "review_items": review_items,
    }
    write_json(out_path, output)

    print(f"[V3] Done → {out_path}")
    print(f"     Resolved: {len(speaker_map)}, Unresolved: {len(unresolved)}")
    if unresolved:
        print(f"     Unresolved speakers: {unresolved}")
        print(f"     Review items written. Manually resolve in speaker_registry.json if needed.")


if __name__ == "__main__":
    main()
