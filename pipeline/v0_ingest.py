# pipeline/v0_ingest.py
"""
V0: YouTube ingest + body registry check + Gemini Files API upload.

Usage:
  python pipeline/v0_ingest.py <youtube_url> <governing_body_id> [--source-url <url>]

Outputs:
  processing/{video_id}/metadata.json
  registries/{governing_body_id}/body_registry.json  (created if missing)
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import google.generativeai as genai
import requests
from bs4 import BeautifulSoup

from pipeline.utils import (
    is_cached,
    load_json,
    processing_path,
    registry_path,
    write_json,
)

genai.configure(api_key=os.environ["GEMINI_API_KEY"])


def extract_video_id(url: str) -> str:
    """Extract YouTube video ID from URL."""
    match = re.search(r"(?:v=|youtu\.be/)([A-Za-z0-9_-]{11})", url)
    if not match:
        raise ValueError(f"Cannot extract video ID from URL: {url}")
    return match.group(1)


def ensure_body_registry(governing_body_id: str, source_url: str | None) -> dict:
    """
    Load body_registry.json if it exists and is validated.
    If missing: scrape source_url, write draft with validated=false, exit.
    If unvalidated: remind user and exit.
    """
    path = registry_path(governing_body_id, "body_registry.json")

    if path.exists():
        registry = load_json(path)
        if not registry.get("validated", False):
            print(f"\n[V0] body_registry.json exists but is not validated.")
            print(f"     Review: {path}")
            print(f"     Set 'validated': true when correct, then re-run.\n")
            sys.exit(1)
        return registry

    # Not found — scrape if source_url provided
    if not source_url:
        print(f"\n[V0] body_registry.json not found for '{governing_body_id}'.")
        print(f"     Re-run with --source-url <governing_body_webpage_url>\n")
        sys.exit(1)

    print(f"[V0] Scraping body registry from {source_url}...")
    draft = scrape_body_registry(governing_body_id, source_url)
    write_json(path, draft)
    print(f"\n[V0] Draft body_registry.json written to: {path}")
    print(f"     Review it, set 'validated': true, and re-run.\n")
    sys.exit(1)


def scrape_body_registry(governing_body_id: str, source_url: str) -> dict:
    """Scrape governing body webpage and extract description + roster via Gemini."""
    try:
        resp = requests.get(source_url, timeout=15)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        # Remove scripts/styles for cleaner text
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()
        page_text = soup.get_text(separator="\n", strip=True)[:40000]
    except Exception as e:
        print(f"[V0] Warning: could not fetch {source_url}: {e}")
        page_text = ""

    model = genai.GenerativeModel("gemini-2.5-pro")
    prompt = f"""Extract information about a government governing body from this webpage text.

Return ONLY valid JSON with this exact structure:
{{
  "body_description": "1-3 sentence description of this body's purpose and composition",
  "current_roster": [
    {{"name": "Full Name", "role": "Title/Role", "constituency_group": "city_official"}}
  ]
}}

constituency_group must be one of: city_official, utility_representative, environmental_advocate,
community_member, academic, business_representative, legal_regulatory, unknown

Webpage text:
{page_text}"""

    response = model.generate_content(prompt)
    text = response.text.strip()
    # Strip markdown code fences if present
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
    try:
        extracted = json.loads(text)
    except json.JSONDecodeError as e:
        raise RuntimeError(
            f"[V0] Gemini returned non-JSON output. Raw response:\n{text}"
        ) from e

    return {
        "governing_body_id": governing_body_id,
        "governing_body": "",  # fill in human-readable name before validating
        "city_or_municipality": "",  # fill in e.g. "Ann Arbor, MI" before validating
        "body_description": extracted.get("body_description", ""),
        "source_url": source_url,
        "current_roster": extracted.get("current_roster", []),
        "roster_as_of_date": "",
        "agenda_url_pattern": "",
        "validated": False,
    }


def download_video(url: str, video_id: str) -> tuple[Path, Path]:
    """Download video and audio using yt-dlp. Returns (video_path, audio_path)."""
    video_path = processing_path(video_id, "video.mp4")
    audio_path = processing_path(video_id, "audio.mp3")
    video_path.parent.mkdir(parents=True, exist_ok=True)

    if not is_cached(video_path):
        print(f"[V0] Downloading video...")
        subprocess.run([
            "yt-dlp", url,
            "-f", "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
            "--merge-output-format", "mp4",
            "-o", str(video_path),
        ], check=True)
    else:
        print(f"[V0] Video already downloaded: {video_path}")

    if not is_cached(audio_path):
        print(f"[V0] Extracting audio...")
        subprocess.run([
            "yt-dlp", url,
            "-f", "bestaudio",
            "--extract-audio",
            "--audio-format", "mp3",
            "-o", str(audio_path),
        ], check=True)
    else:
        print(f"[V0] Audio already extracted: {audio_path}")

    return video_path, audio_path


def fetch_youtube_metadata(url: str) -> dict:
    """Fetch YouTube metadata (title, description, chapters, published_date) via yt-dlp."""
    result = subprocess.run([
        "yt-dlp", url,
        "--dump-json",
        "--no-download",
    ], capture_output=True, text=True, check=True)
    if not result.stdout.strip():
        raise RuntimeError(f"[V0] yt-dlp --dump-json produced no output for {url}")
    info = json.loads(result.stdout)

    chapters = []
    for ch in info.get("chapters") or []:
        ts = ch.get("start_time", 0)
        h, m, s = int(ts // 3600), int((ts % 3600) // 60), int(ts % 60)
        chapters.append(f"{h:02d}:{m:02d}:{s:02d} {ch.get('title', '')}")

    return {
        "video_title": info.get("title", ""),
        "published_date": info.get("upload_date", ""),  # YYYYMMDD format
        "description": info.get("description", "")[:2000],
        "youtube_chapters": chapters,
        "uploader": info.get("uploader", ""),
    }


def upload_to_gemini(video_path: Path) -> str:
    """Upload video to Gemini Files API. Returns file_uri. Waits for processing."""
    print(f"[V0] Uploading {video_path.name} to Gemini Files API...")
    uploaded = genai.upload_file(str(video_path), mime_type="video/mp4")
    print(f"[V0] Upload complete. Waiting for processing...")

    # Poll until file is ACTIVE (processed by Gemini)
    while uploaded.state.name == "PROCESSING":
        time.sleep(5)
        uploaded = genai.get_file(uploaded.name)

    if uploaded.state.name != "ACTIVE":
        raise RuntimeError(f"Gemini file processing failed. State: {uploaded.state.name}")

    print(f"[V0] Gemini file ready: {uploaded.uri}")
    return uploaded.uri


def main():
    """CLI entry point for V0 ingest."""
    parser = argparse.ArgumentParser(description="V0: Ingest YouTube video")
    parser.add_argument("url", help="YouTube video URL")
    parser.add_argument("governing_body_id", help="e.g. ann_arbor_sustainability_commission")
    parser.add_argument("--source-url", help="Governing body webpage URL (for first-time registry creation)")
    args = parser.parse_args()

    video_id = extract_video_id(args.url)
    out_path = processing_path(video_id, "metadata.json")

    if is_cached(out_path):
        print(f"[V0] Already complete: {out_path}")
        return

    body_registry = ensure_body_registry(args.governing_body_id, args.source_url)
    yt_meta = fetch_youtube_metadata(args.url)
    video_path, audio_path = download_video(args.url, video_id)
    file_uri = upload_to_gemini(video_path)

    # Format published_date YYYYMMDD → YYYY-MM-DD
    pd = yt_meta["published_date"]
    if len(pd) == 8:
        published_date = f"{pd[:4]}-{pd[4:6]}-{pd[6:]}"
    else:
        print(f"[V0] Warning: unexpected published_date format '{pd}', storing as-is")
        published_date = pd

    metadata = {
        "source_id": f"vid_yt_{video_id}",
        "video_id": video_id,
        "youtube_url": args.url,
        "governing_body_id": args.governing_body_id,
        "city_or_municipality": body_registry.get("city_or_municipality", ""),
        "governing_body": body_registry.get("governing_body", args.governing_body_id),
        "body_description": body_registry["body_description"],
        "video_title": yt_meta["video_title"],
        "published_date": published_date,
        "youtube_chapters": yt_meta["youtube_chapters"],
        "description": yt_meta["description"],
        "gemini_file_uri": file_uri,
        "video_path": str(video_path),
        "audio_path": str(audio_path),
        "governing_body_roster": body_registry.get("current_roster", []),
        "roster_as_of_date": body_registry.get("roster_as_of_date", ""),
    }

    write_json(out_path, metadata)
    print(f"[V0] Done → {out_path}")


if __name__ == "__main__":
    main()
