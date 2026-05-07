# pipeline/v5_segment.py
"""
V5: Section boundary detection via source triangulation.

Collects all available evidence sources and asks Gemini to synthesize
them into accurate section boundaries. Sources used when available:
  - YouTube chapter markers (often staff-annotated post-meeting)
  - Official agenda (planned order — may not reflect live amendments)
  - Meeting notes/minutes (actual record — captures amendments and outcomes)
  - Transcript/turns (ground truth — what actually happened)

Triangulation is always performed. External documents are starting
structures, not overrides. The transcript is the authoritative record.

Usage:
  python pipeline/v5_segment.py <video_id> <governing_body_id>

Outputs:
  processing/{video_id}/v5_sections.json
"""
import argparse
import html
import json
import os
import re

import google.generativeai as genai
import requests

from pipeline.utils import (
    is_cached,
    load_json,
    parse_timestamp,
    processing_path,
    registry_path,
    seconds_to_timestamp,
    write_json,
)

genai.configure(api_key=os.environ["GEMINI_API_KEY"])


def fetch_document_text(url: str) -> str | None:
    """Fetch and strip HTML from a URL. Returns plain text or None on failure.

    Handles PDF-to-HTML exports (e.g. Legistar) where <STYLE> blocks contain
    large base64-encoded fonts — stripping those first ensures the character
    limit captures actual content rather than embedded font data.
    """
    try:
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
        text = resp.text
        # Strip style/script blocks and their content before stripping tags.
        # re.IGNORECASE needed: Legistar exports use uppercase <STYLE>.
        text = re.sub(r"<style[^>]*>.*?</style>", " ", text, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r"<script[^>]*>.*?</script>", " ", text, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r"<[^>]+>", " ", text)
        text = html.unescape(text)
        text = re.sub(r"\s+", " ", text).strip()
        return text[:12000]
    except Exception as e:
        print(f"[V5] Could not fetch document from {url}: {e}")
        return None


def format_agenda_url(pattern: str, metadata: dict) -> str | None:
    """Return URL for agenda or minutes. Substitutes {date}/{year}/{month}/{day} if present.
    Static URLs with no placeholders are returned unchanged — valid for meeting-specific links.
    """
    if not pattern:
        return None
    published_date = metadata.get("published_date", "")
    if not published_date:
        return pattern
    try:
        year, month, day = published_date.split("-")
        url = pattern.replace("{date}", published_date)
        url = url.replace("{year}", year).replace("{month}", month).replace("{day}", day)
        return url
    except ValueError:
        return pattern


def triangulate_sections(
    transcript_turns: list[dict],
    youtube_chapters: list[str] | None,
    agenda_text: str | None,
    minutes_text: str | None = None,
) -> list[dict]:
    """
    Synthesize all available sources into accurate section boundaries.

    Agenda provides planned structure; minutes provide the actual post-meeting
    record; transcript is the authoritative ground truth for timestamps and
    verbatim content. Gemini reconciles all sources and surfaces deviations.
    """
    sources_block = ""
    if youtube_chapters:
        sources_block += f"\nYOUTUBE CHAPTERS (staff-annotated, often accurate post-meeting):\n{json.dumps(youtube_chapters, indent=2)}\n"
    if agenda_text:
        sources_block += f"\nOFFICIAL AGENDA (planned order — published before meeting, may not reflect live amendments):\n{agenda_text}\n"
    if minutes_text:
        sources_block += f"\nMEETING NOTES/MINUTES (actual record — published after meeting, captures amendments, votes, and outcomes):\n{minutes_text}\n"

    compact_transcript = "\n".join(
        f"[{t['start_timestamp']}] {t['speaker_id']}: {t['verbatim_text'][:150]}"
        for t in transcript_turns
    )

    source_count = sum([bool(youtube_chapters), bool(agenda_text), bool(minutes_text)])
    source_summary = f"{source_count} external source(s) available" if source_count else "transcript only"

    model = genai.GenerativeModel("gemini-2.5-pro")
    prompt = f"""You are analyzing a city government meeting to identify agenda sections.

AVAILABLE SOURCES ({source_summary} — use ALL to triangulate):
{sources_block}
MEETING TRANSCRIPT (ground truth — what was actually discussed, with exact timestamps):
{compact_transcript[:80000]}

ANALYSIS INSTRUCTIONS:
- Meetings often begin with a housekeeping session (roll call, agenda amendments) that may
  not appear separately in the agenda document
- The official agenda describes the planned order; meeting notes/minutes confirm what actually
  happened after the fact, including any items that were postponed, amended, or added
- If agenda and minutes disagree, the minutes are more reliable (they are the official record)
- YouTube chapters are typically added by staff after the meeting and tend to be accurate
- The transcript is authoritative for exact timestamps and verbatim content
- If sources disagree on section boundaries, weight the transcript most heavily
- Agenda amendments made during the meeting should appear as deviations from the formal agenda
- A section is a coherent topic that persists for at least 2-3 minutes
- Short procedural items (pledge, roll call) can be grouped into "Call to Order" if under 3 min

Synthesize all sources into the most accurate section list for this meeting.

Return ONLY valid JSON — a list of sections in order:
[
  {{
    "section_topic": "Brief descriptive name of the agenda item",
    "start_timestamp": "HH:MM:SS",
    "end_timestamp": "HH:MM:SS",
    "source_notes": "Brief note if sources diverged or agenda was amended, else null"
  }}
]

Sections must be non-overlapping and collectively cover the full meeting duration.
Use timestamps that appear in the transcript above."""

    response = model.generate_content(prompt)
    text = response.text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\n?", "", text)
        text = re.sub(r"\n?```$", "", text)

    try:
        raw = json.loads(text)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"[V5] Gemini returned non-JSON. Raw response:\n{text}") from e

    return [
        {
            "section_topic": s["section_topic"],
            "start_sec": parse_timestamp(s["start_timestamp"]),
            "end_sec": parse_timestamp(s["end_timestamp"]),
            "start_timestamp": s["start_timestamp"],
            "end_timestamp": s["end_timestamp"],
            "source_notes": s.get("source_notes"),
            "source": "triangulated",
        }
        for s in raw
    ]


def main():
    """CLI entry point for V5 agenda segmentation via source triangulation."""
    parser = argparse.ArgumentParser(description="V5: Agenda segmentation")
    parser.add_argument("video_id")
    parser.add_argument("governing_body_id")
    args = parser.parse_args()

    out_path = processing_path(args.video_id, "v5_sections.json")
    if is_cached(out_path):
        print(f"[V5] Already complete: {out_path}")
        return

    metadata = load_json(processing_path(args.video_id, "metadata.json"))
    turns_data = load_json(processing_path(args.video_id, "v4_turns.json"))
    body_registry = load_json(registry_path(args.governing_body_id, "body_registry.json"))
    turns = turns_data["turns"]

    # Collect YouTube chapters
    youtube_chapters = metadata.get("youtube_chapters") or None
    if youtube_chapters:
        print(f"[V5] Found {len(youtube_chapters)} YouTube chapter markers.")

    # Attempt to fetch official agenda
    agenda_text = None
    agenda_url = format_agenda_url(body_registry.get("agenda_url_pattern", ""), metadata)
    if agenda_url:
        print(f"[V5] Fetching agenda from {agenda_url}...")
        agenda_text = fetch_document_text(agenda_url)
        if agenda_text:
            print(f"[V5] Agenda fetched ({len(agenda_text)} chars).")

    # Attempt to fetch meeting notes/minutes
    minutes_text = None
    minutes_url = format_agenda_url(body_registry.get("minutes_url_pattern", ""), metadata)
    if minutes_url:
        print(f"[V5] Fetching meeting notes from {minutes_url}...")
        minutes_text = fetch_document_text(minutes_url)
        if minutes_text:
            print(f"[V5] Meeting notes fetched ({len(minutes_text)} chars).")

    sources_used = [s for s, v in [
        ("youtube_chapters", youtube_chapters),
        ("agenda", agenda_text),
        ("minutes", minutes_text),
    ] if v]
    print(f"[V5] Triangulating sections with sources: {sources_used or ['transcript only']}...")

    sections = triangulate_sections(
        transcript_turns=turns,
        youtube_chapters=youtube_chapters,
        agenda_text=agenda_text,
        minutes_text=minutes_text,
    )

    write_json(out_path, {"sections": sections})
    print(f"[V5] Done → {out_path}  ({len(sections)} sections)")
    deviations = [s for s in sections if s.get("source_notes")]
    if deviations:
        print(f"[V5] {len(deviations)} section(s) with agenda deviations noted.")


if __name__ == "__main__":
    main()
