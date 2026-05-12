# Video Discourse Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a 10-step sequential pipeline (V0–V8 + V9 stub) that transforms a public YouTube city council meeting video into a structured JSON file capturing sections, speakers, entities, flags, and multimodal argumentation.

**Architecture:** Sequential scripts, each reading a cached intermediate file from the prior step. Two shared registry files per governing body (body_registry, speaker_registry) accumulate knowledge across videos. A single Gemini Files API video upload is reused by V3 (speaker ID) and V7 (argumentation). Pure-logic steps (V4, V8) are TDD; API-dependent steps are validated by inspecting output files.

**Tech Stack:** Python 3.11+, yt-dlp, openai-whisper, pyannote.audio 3.1, google-generativeai (Gemini 2.5 Pro), jsonschema, requests, beautifulsoup4, pytest

**Environment variables required:**
- `GEMINI_API_KEY` — Gemini API key
- `HF_TOKEN` — HuggingFace token (required by pyannote; must accept license at huggingface.co/pyannote/speaker-diarization-3.1)

---

## File Map

```
video_analysis/
├── pipeline/
│   ├── utils.py                  # ID generation, cache helpers, path helpers
│   ├── v0_ingest.py              # yt-dlp download, body_registry check, Gemini upload
│   ├── v1_transcribe.py          # Whisper transcription
│   ├── v2_diarize.py             # pyannote diarization
│   ├── v3_resolve_speakers.py    # Multimodal speaker resolution
│   ├── v4_merge_turns.py         # Merge Whisper segments into speaker turns
│   ├── v5_segment.py             # Section boundary detection
│   ├── v6_extract_sections.py    # LLM section-level extraction
│   ├── v7_argumentation.py       # Multimodal per-turn argumentation
│   └── v8_assemble.py            # Final JSON assembly + validation
├── schema/
│   └── video_output_schema.json  # JSON Schema for V8 validation
├── registries/
│   └── {governing_body_id}/
│       ├── body_registry.json    # Body description, roster, agenda URL pattern
│       └── speaker_registry.json # Speaker fingerprints + validated names
├── vocabulary.json               # constituency_group seed vocab + version
├── processing/
│   └── {video_id}/
│       ├── metadata.json         # V0 output: YouTube metadata + gemini_file_uri
│       ├── v1_transcript.json    # V1 output: Whisper word-timestamped transcript
│       ├── v2_diarization.json   # V2 output: pyannote speaker turns
│       ├── v3_speakers.json      # V3 output: resolved speaker map + review items
│       ├── v4_turns.json         # V4 output: merged speaker turns with interjections
│       ├── v5_sections.json      # V5 output: section boundaries + topics
│       ├── v6_extracts.json      # V6 output: per-section LLM extraction
│       └── v7_argumentation.json # V7 output: per-turn argumentation
├── output/
│   └── {video_id}.json           # V8 output: final assembled JSON
├── tests/
│   ├── test_utils.py
│   ├── test_v4_merge_turns.py
│   ├── test_v8_assemble.py
│   └── fixtures/
│       ├── sample_diarization.json
│       ├── sample_speaker_map.json
│       ├── sample_transcript_segments.json
│       ├── sample_turns.json
│       ├── sample_sections.json
│       ├── sample_extracts.json
│       └── sample_argumentation.json
└── run_pipeline.py               # CLI: runs V0–V8 in sequence
```

---

## Task 1: Project Scaffolding

**Files:**
- Create: `requirements.txt`
- Create: `vocabulary.json`
- Create: `pytest.ini`
- Create: `pipeline/__init__.py`
- Create: `tests/__init__.py`
- Create: `tests/fixtures/` (directory)

- [ ] **Step 1: Create directory structure**

```bash
cd /Users/calebjohnson/Desktop/Grapevine/video_analysis
mkdir -p pipeline tests/fixtures processing output schema registries
touch pipeline/__init__.py tests/__init__.py
```

Expected: directories created, no output.

- [ ] **Step 2: Write requirements.txt**

```
# requirements.txt
yt-dlp>=2024.1.0
openai-whisper>=20231117
pyannote.audio==3.1.1
google-generativeai>=0.8.0
jsonschema>=4.23.0
requests>=2.32.0
beautifulsoup4>=4.12.0
pytest>=8.0.0
```

- [ ] **Step 3: Install dependencies**

```bash
pip install -r requirements.txt
```

Expected: all packages install without error. Note: `pyannote.audio` install takes 1-2 minutes; it pulls torch and torchaudio.

- [ ] **Step 4: Write vocabulary.json**

```json
{
  "version": "1.0",
  "constituency_group": [
    "city_official",
    "utility_representative",
    "environmental_advocate",
    "community_member",
    "academic",
    "business_representative",
    "legal_regulatory",
    "unknown"
  ]
}
```

Save to: `vocabulary.json`

- [ ] **Step 5: Write pytest.ini**

```ini
[pytest]
testpaths = tests
python_files = test_*.py
python_classes = Test*
python_functions = test_*
```

Save to: `pytest.ini`

- [ ] **Step 6: Verify pytest runs (no tests yet)**

```bash
pytest
```

Expected: `no tests ran` or `0 passed`.

- [ ] **Step 7: Commit**

```bash
git init
git add requirements.txt vocabulary.json pytest.ini pipeline/__init__.py tests/__init__.py
git commit -m "feat: scaffold video discourse pipeline project"
```

---

## Task 2: Shared Utilities (TDD)

**Files:**
- Create: `pipeline/utils.py`
- Create: `tests/test_utils.py`

- [ ] **Step 1: Write failing tests**

```python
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
```

- [ ] **Step 2: Run tests to confirm they all fail**

```bash
pytest tests/test_utils.py -v
```

Expected: `ImportError: cannot import name 'make_section_id' from 'pipeline.utils'`

- [ ] **Step 3: Write pipeline/utils.py**

```python
# pipeline/utils.py
import hashlib
import json
from pathlib import Path

PROCESSING_DIR = Path("processing")
OUTPUT_DIR = Path("output")
REGISTRY_DIR = Path("registries")


def make_section_id(video_id: str, start_sec: float) -> str:
    """Deterministic section ID from video_id and start timestamp (rounded to 10s)."""
    key = f"{video_id}_{int(round(start_sec / 10) * 10)}"
    return "sec_" + hashlib.sha256(key.encode()).hexdigest()[:8]


def make_segment_id(video_id: str, speaker_id: str, start_sec: float) -> str:
    """Deterministic segment ID from video_id, speaker, and start timestamp (rounded to 10s)."""
    key = f"{video_id}_{speaker_id}_{int(round(start_sec / 10) * 10)}"
    return "seg_" + hashlib.sha256(key.encode()).hexdigest()[:8]


def seconds_to_timestamp(seconds: float) -> str:
    """Convert float seconds to HH:MM:SS string."""
    total = int(seconds)
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def parse_timestamp(ts: str) -> float:
    """Convert HH:MM:SS string to float seconds."""
    parts = ts.split(":")
    return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])


def is_cached(path: Path) -> bool:
    """Return True if path exists and is non-empty."""
    return path.exists() and path.stat().st_size > 0


def load_json(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def processing_path(video_id: str, filename: str) -> Path:
    return PROCESSING_DIR / video_id / filename


def registry_path(governing_body_id: str, filename: str) -> Path:
    return REGISTRY_DIR / governing_body_id / filename
```

- [ ] **Step 4: Run tests — expect all pass**

```bash
pytest tests/test_utils.py -v
```

Expected: `14 passed`

- [ ] **Step 5: Commit**

```bash
git add pipeline/utils.py tests/test_utils.py
git commit -m "feat: add shared utilities with stable ID generation and cache helpers"
```

---

## Task 3: JSON Output Schema

**Files:**
- Create: `schema/video_output_schema.json`

This schema is used by V8 to validate the final assembled JSON. It enforces required fields at each level.

- [ ] **Step 1: Write schema/video_output_schema.json**

```json
{
  "$schema": "http://json-schema.org/draft-07/schema#",
  "title": "VideoDiscourseOutput",
  "type": "object",
  "required": ["video_metadata", "meeting_sections"],
  "properties": {
    "video_metadata": {
      "type": "object",
      "required": [
        "source_id", "city_or_municipality", "governing_body",
        "body_description", "attendance", "video_title",
        "published_date", "extracted_date", "meeting_summary"
      ],
      "properties": {
        "source_id": {"type": "string"},
        "city_or_municipality": {"type": "string"},
        "governing_body": {"type": "string"},
        "body_description": {"type": "string"},
        "attendance": {"type": "array", "items": {"type": "string"}},
        "video_title": {"type": "string"},
        "published_date": {"type": "string"},
        "extracted_date": {"type": "string"},
        "gemini_file_uri": {"type": "string"},
        "meeting_summary": {"type": "string"},
        "youtube_chapters": {"type": "array", "items": {"type": "string"}}
      }
    },
    "meeting_sections": {
      "type": "array",
      "minItems": 1,
      "items": {
        "type": "object",
        "required": [
          "section_id", "section_topic", "start_timestamp",
          "end_timestamp", "section_summary",
          "funding_discussed", "barriers_named", "coalition_named",
          "legislation_named", "agreement_reached",
          "support_opposition_reasons_stated",
          "speakers_in_section", "entities_discussed", "segment_breakdown"
        ],
        "properties": {
          "section_id": {"type": "string", "pattern": "^sec_[0-9a-f]{8}$"},
          "section_topic": {"type": "string"},
          "start_timestamp": {"type": "string"},
          "end_timestamp": {"type": "string"},
          "section_summary": {"type": "string"},
          "funding_discussed": {"type": ["string", "null"]},
          "barriers_named": {"type": ["string", "null"]},
          "coalition_named": {"type": ["string", "null"]},
          "legislation_named": {"type": ["string", "null"]},
          "agreement_reached": {"type": ["string", "null"]},
          "support_opposition_reasons_stated": {"type": ["string", "null"]},
          "speakers_in_section": {
            "type": "array",
            "items": {
              "type": "object",
              "required": ["speaker_id", "constituency_group", "inferred_role",
                           "position_summary", "framing_used",
                           "stance_shift_within_session"],
              "properties": {
                "speaker_id": {"type": "string"},
                "constituency_group": {"type": "string"},
                "constituency_group_notes": {"type": ["string", "null"]},
                "inferred_role": {"type": "string"},
                "position_summary": {"type": "string"},
                "framing_used": {"type": "string"},
                "stance_shift_within_session": {"type": "boolean"},
                "stance_shift_description": {"type": ["string", "null"]}
              }
            }
          },
          "entities_discussed": {
            "type": "array",
            "items": {
              "type": "object",
              "required": ["entity_name", "entity_type", "definition_in_context", "mention_count"],
              "properties": {
                "entity_name": {"type": "string"},
                "entity_type": {"type": "string"},
                "definition_in_context": {"type": "string"},
                "mention_count": {"type": "integer", "minimum": 1}
              }
            }
          },
          "segment_breakdown": {
            "type": "array",
            "items": {
              "type": "object",
              "required": [
                "segment_id", "segment_type", "speaker_id", "constituency_group",
                "start_timestamp", "end_timestamp", "speaking_duration_seconds",
                "verbatim_text", "interjections", "audio_visual_context",
                "argumentation", "responds_to_segment_id", "citations"
              ],
              "properties": {
                "segment_id": {"type": "string", "pattern": "^seg_[0-9a-f]{8}$"},
                "segment_type": {"type": "string", "enum": ["primary", "interjection"]},
                "speaker_id": {"type": "string"},
                "constituency_group": {"type": "string"},
                "start_timestamp": {"type": "string"},
                "end_timestamp": {"type": "string"},
                "speaking_duration_seconds": {"type": "integer", "minimum": 0},
                "verbatim_text": {"type": "string"},
                "interjections": {
                  "type": "array",
                  "items": {
                    "type": "object",
                    "required": ["speaker_id", "text", "timestamp"],
                    "properties": {
                      "speaker_id": {"type": "string"},
                      "text": {"type": "string"},
                      "timestamp": {"type": "string"}
                    }
                  }
                },
                "audio_visual_context": {
                  "type": "object",
                  "required": ["tone", "demeanor", "inference_source"],
                  "properties": {
                    "tone": {"type": "string"},
                    "demeanor": {"type": "string"},
                    "inference_source": {"type": "string"}
                  }
                },
                "argumentation": {
                  "type": "object",
                  "required": ["core_claim", "stance_on_topic", "evidence_provided", "framing_used"],
                  "properties": {
                    "core_claim": {"type": "string"},
                    "stance_on_topic": {"type": "string", "enum": ["Support", "Oppose", "Neutral", "Unclear"]},
                    "evidence_provided": {"type": "string"},
                    "framing_used": {"type": "string"}
                  }
                },
                "responds_to_segment_id": {"type": ["string", "null"]},
                "citations": {
                  "type": "array",
                  "items": {
                    "type": "object",
                    "required": ["cited_speaker_id", "description"],
                    "properties": {
                      "cited_speaker_id": {"type": "string"},
                      "description": {"type": "string"}
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
  }
}
```

- [ ] **Step 2: Verify schema is valid JSON**

```bash
python -c "import json; json.load(open('schema/video_output_schema.json')); print('valid')"
```

Expected: `valid`

- [ ] **Step 3: Commit**

```bash
git add schema/video_output_schema.json
git commit -m "feat: add JSON Schema for video output validation"
```

---

## Task 4: V0 — YouTube Ingest + Body Registry

**Files:**
- Create: `pipeline/v0_ingest.py`

This step: (1) checks/creates `body_registry.json` for the governing body, (2) downloads audio+video via yt-dlp, (3) uploads video to Gemini Files API, (4) writes `metadata.json`.

If `body_registry.json` does not exist, it scrapes the `source_url` using Gemini to extract body description and roster, writes a draft with `"validated": false`, and exits with instructions.

- [ ] **Step 1: Write pipeline/v0_ingest.py**

```python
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
    extracted = json.loads(text)

    return {
        "governing_body_id": governing_body_id,
        "body_description": extracted.get("body_description", ""),
        "source_url": source_url,
        "current_roster": extracted.get("current_roster", []),
        "roster_as_of_date": "",
        "agenda_url_pattern": "",
        "validated": False,
    }


def download_video(url: str, video_id: str) -> tuple[Path, Path]:
    """Download video and audio using yt-dlp. Returns (video_path, audio_path)."""
    out_dir = Path("processing") / video_id
    out_dir.mkdir(parents=True, exist_ok=True)

    video_path = out_dir / "video.mp4"
    audio_path = out_dir / "audio.mp3"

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


def fetch_youtube_metadata(url: str, video_id: str) -> dict:
    """Fetch YouTube metadata (title, description, chapters, published_date) via yt-dlp."""
    result = subprocess.run([
        "yt-dlp", url,
        "--dump-json",
        "--no-download",
    ], capture_output=True, text=True, check=True)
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
    yt_meta = fetch_youtube_metadata(args.url, video_id)
    video_path, audio_path = download_video(args.url, video_id)
    file_uri = upload_to_gemini(video_path)

    # Format published_date YYYYMMDD → YYYY-MM-DD
    pd = yt_meta["published_date"]
    published_date = f"{pd[:4]}-{pd[4:6]}-{pd[6:]}" if len(pd) == 8 else pd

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
```

- [ ] **Step 2: Create a minimal body_registry.json for Ann Arbor Sustainability Commission**

Create `registries/ann_arbor_sustainability_commission/body_registry.json`:
```json
{
  "governing_body_id": "ann_arbor_sustainability_commission",
  "governing_body": "Sustainability Commission",
  "city_or_municipality": "Ann Arbor, MI",
  "body_description": "The Sustainability Commission was created by City Council in 2025, combining the Energy and Environmental Commissions. It is comprised of up to 15 members of the public appointed by City Council, and is tasked with advising City Council on sustainability and environmental policies and practices.",
  "source_url": "",
  "current_roster": [],
  "roster_as_of_date": "",
  "agenda_url_pattern": "",
  "validated": true
}
```

Also create `registries/ann_arbor_sustainability_commission/speaker_registry.json`:
```json
{
  "governing_body_id": "ann_arbor_sustainability_commission",
  "constituency_vocabulary_version": "1.0",
  "speakers": [],
  "unresolved_count": 0
}
```

- [ ] **Step 3: Test V0 with a real Ann Arbor Sustainability Commission video**

Find a video URL from Ann Arbor's YouTube channel (search "Ann Arbor Sustainability Commission" on YouTube). Then:

```bash
python pipeline/v0_ingest.py "https://www.youtube.com/watch?v=<VIDEO_ID>" ann_arbor_sustainability_commission
```

Expected output:
```
[V0] Downloading video...
[V0] Extracting audio...
[V0] Uploading video.mp4 to Gemini Files API...
[V0] Upload complete. Waiting for processing...
[V0] Gemini file ready: files/abc123xyz
[V0] Done → processing/<VIDEO_ID>/metadata.json
```

Inspect `processing/<VIDEO_ID>/metadata.json` — verify all fields are populated, especially `gemini_file_uri` and `youtube_chapters`.

- [ ] **Step 4: Commit**

```bash
git add pipeline/v0_ingest.py registries/
git commit -m "feat: add V0 ingest — yt-dlp download, body registry check, Gemini upload"
```

---

## Task 5: V1 — Whisper Transcription

**Files:**
- Create: `pipeline/v1_transcribe.py`

Reads `processing/{video_id}/metadata.json` for `audio_path`. Runs Whisper with `word_timestamps=True`. Writes word-level timestamped segments to `v1_transcript.json`.

Note: `large-v2` model produces best accuracy for technical/policy vocabulary but requires ~10GB RAM and ~10min for a 2hr video. For iteration, use `base` first.

- [ ] **Step 1: Write pipeline/v1_transcribe.py**

```python
# pipeline/v1_transcribe.py
"""
V1: Transcribe audio with Whisper.

Usage:
  python pipeline/v1_transcribe.py <video_id> [--model large-v2]

Outputs:
  processing/{video_id}/v1_transcript.json
"""
import argparse
from pathlib import Path

import whisper

from pipeline.utils import is_cached, load_json, processing_path, write_json


def transcribe(audio_path: Path, model_name: str = "large-v2") -> dict:
    """Run Whisper on audio_path. Returns full result dict with word timestamps."""
    print(f"[V1] Loading Whisper model '{model_name}'...")
    model = whisper.load_model(model_name)
    print(f"[V1] Transcribing {audio_path}...")
    result = model.transcribe(
        str(audio_path),
        word_timestamps=True,
        language="en",
        verbose=False,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description="V1: Whisper transcription")
    parser.add_argument("video_id", help="YouTube video ID")
    parser.add_argument("--model", default="large-v2",
                        help="Whisper model: tiny, base, small, medium, large-v2 (default)")
    args = parser.parse_args()

    out_path = processing_path(args.video_id, "v1_transcript.json")
    if is_cached(out_path):
        print(f"[V1] Already complete: {out_path}")
        return

    metadata = load_json(processing_path(args.video_id, "metadata.json"))
    audio_path = Path(metadata["audio_path"])

    if not audio_path.exists():
        raise FileNotFoundError(f"Audio not found: {audio_path}. Run V0 first.")

    result = transcribe(audio_path, args.model)

    # Keep only the fields we need; drop raw numpy arrays
    output = {
        "text": result["text"],
        "language": result.get("language", "en"),
        "segments": [
            {
                "id": seg["id"],
                "start": seg["start"],
                "end": seg["end"],
                "text": seg["text"].strip(),
                "words": [
                    {"word": w["word"], "start": w["start"], "end": w["end"]}
                    for w in seg.get("words", [])
                ],
            }
            for seg in result["segments"]
        ],
    }

    write_json(out_path, output)
    print(f"[V1] Done → {out_path}  ({len(output['segments'])} segments)")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run V1 on the downloaded audio**

```bash
python pipeline/v1_transcribe.py <VIDEO_ID> --model base
```

Use `base` for a quick first run (~2 min for 2hr video). Switch to `large-v2` for final prototype.

Expected output:
```
[V1] Loading Whisper model 'base'...
[V1] Transcribing processing/<VIDEO_ID>/audio.mp3...
[V1] Done → processing/<VIDEO_ID>/v1_transcript.json  (847 segments)
```

Spot-check `v1_transcript.json` — open it and read the first few segments. Verify timestamps look right and text is legible (some garbling of proper nouns is expected with `base`).

- [ ] **Step 3: Commit**

```bash
git add pipeline/v1_transcribe.py
git commit -m "feat: add V1 Whisper transcription with word timestamps"
```

---

## Task 6: V2 — pyannote Diarization

**Files:**
- Create: `pipeline/v2_diarize.py`

Prerequisite: Accept the pyannote model license at `huggingface.co/pyannote/speaker-diarization-3.1` and set `HF_TOKEN` env var.

- [ ] **Step 1: Write pipeline/v2_diarize.py**

```python
# pipeline/v2_diarize.py
"""
V2: Speaker diarization with pyannote.audio.

Prerequisite:
  1. Accept license at huggingface.co/pyannote/speaker-diarization-3.1
  2. Set env var: HF_TOKEN=<your_huggingface_token>

Usage:
  python pipeline/v2_diarize.py <video_id>

Outputs:
  processing/{video_id}/v2_diarization.json
"""
import argparse
import os

from pyannote.audio import Pipeline

from pipeline.utils import is_cached, load_json, processing_path, write_json


def diarize(audio_path: str, hf_token: str) -> dict:
    """Run pyannote speaker diarization. Returns segments list."""
    print("[V2] Loading pyannote pipeline (first run downloads ~1GB model)...")
    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        use_auth_token=hf_token,
    )
    print(f"[V2] Diarizing {audio_path}...")
    diarization = pipeline(audio_path)

    segments = []
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        segments.append({
            "start": round(turn.start, 3),
            "end": round(turn.end, 3),
            "speaker": speaker,
        })

    return {"segments": segments}


def main():
    parser = argparse.ArgumentParser(description="V2: pyannote diarization")
    parser.add_argument("video_id")
    args = parser.parse_args()

    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise EnvironmentError("HF_TOKEN environment variable not set.")

    out_path = processing_path(args.video_id, "v2_diarization.json")
    if is_cached(out_path):
        print(f"[V2] Already complete: {out_path}")
        return

    metadata = load_json(processing_path(args.video_id, "metadata.json"))
    audio_path = metadata["audio_path"]

    result = diarize(audio_path, hf_token)
    write_json(out_path, result)

    speakers = {seg["speaker"] for seg in result["segments"]}
    print(f"[V2] Done → {out_path}  ({len(result['segments'])} segments, {len(speakers)} speakers)")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run V2**

```bash
HF_TOKEN=<your_token> python pipeline/v2_diarize.py <VIDEO_ID>
```

Expected (first run downloads model ~1GB, takes 5-10 min for 2hr audio):
```
[V2] Loading pyannote pipeline...
[V2] Diarizing processing/<VIDEO_ID>/audio.mp3...
[V2] Done → processing/<VIDEO_ID>/v2_diarization.json  (312 segments, 8 speakers)
```

Inspect `v2_diarization.json` — check speaker labels (SPEAKER_00 through SPEAKER_N) and that timestamps look plausible.

- [ ] **Step 3: Commit**

```bash
git add pipeline/v2_diarize.py
git commit -m "feat: add V2 pyannote speaker diarization"
```

---

## Task 7: V3 — Multimodal Speaker Resolution

**Files:**
- Create: `pipeline/v3_resolve_speakers.py`

Triangulates pyannote speaker clusters → real speaker names using: (1) Gemini reads the video for name placards and visual ID, (2) roll call extracted from transcript text, (3) existing speaker_registry.json. Writes v3_speakers.json and updates speaker_registry.json with new validated entries.

- [ ] **Step 1: Write pipeline/v3_resolve_speakers.py**

```python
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
from datetime import datetime, date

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


def get_speaker_samples(diarization_segments: list[dict]) -> dict[str, dict]:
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


def resolve_via_gemini(
    file_uri: str,
    pyannote_speakers: list[str],
    speaker_samples: dict,
    roster: list[dict],
    roll_call_text: str,
    registry_speakers: list[dict],
) -> dict:
    """Ask Gemini to map pyannote speaker clusters to named speakers using the video."""
    model = genai.GenerativeModel("gemini-2.5-pro")
    video_file = genai.get_file(file_uri.split("files/")[-1])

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
    return json.loads(text)


def update_speaker_registry(
    registry_path_: object,
    speaker_map: dict,
    video_id: str,
    registry: dict,
) -> dict:
    """Merge newly resolved speakers into speaker_registry.json."""
    existing_ids = {s["speaker_id"] for s in registry["speakers"]}
    today = date.today().isoformat()

    for pyannote_id, info in speaker_map.items():
        sid = info["speaker_id"]
        if sid in existing_ids:
            # Update last_seen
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

    # Check roster age vs video date — warn if video predates roster by > 6 months
    roster_date = body_registry.get("roster_as_of_date", "")
    video_date = metadata.get("published_date", "")
    if roster_date and video_date:
        from datetime import datetime
        try:
            rd = datetime.strptime(roster_date, "%Y-%m-%d")
            vd = datetime.strptime(video_date, "%Y-%m-%d")
            if (rd - vd).days > 180:
                print(f"[V3] Warning: video ({video_date}) predates roster ({roster_date}) by >{(rd-vd).days} days.")
                print(f"     Roll call will be weighted more heavily than registry.")
        except ValueError:
            pass

    pyannote_speakers = sorted({seg["speaker"] for seg in diarization["segments"]})
    speaker_samples = get_speaker_samples(diarization["segments"])
    roll_call_text = extract_roll_call(transcript["segments"])
    roster = body_registry.get("current_roster", [])

    print(f"[V3] Resolving {len(pyannote_speakers)} speakers via Gemini multimodal...")
    gemini_result = resolve_via_gemini(
        file_uri=metadata["gemini_file_uri"],
        pyannote_speakers=pyannote_speakers,
        speaker_samples=speaker_samples,
        roster=roster,
        roll_call_text=roll_call_text,
        registry_speakers=registry["speakers"],
    )

    speaker_map = gemini_result.get("speaker_map", {})
    unresolved = gemini_result.get("unresolved", [])

    # Build review items for unresolved speakers
    review_items = [
        {
            "type": "unresolved_speaker",
            "pyannote_id": spk,
            "sample_timestamps": speaker_samples.get(spk, []),
            "status": "pending",
        }
        for spk in unresolved
    ]

    # Update speaker registry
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
```

- [ ] **Step 2: Run V3**

```bash
python pipeline/v3_resolve_speakers.py <VIDEO_ID> ann_arbor_sustainability_commission
```

Expected:
```
[V3] Resolving 8 speakers via Gemini multimodal...
[V3] Done → processing/<VIDEO_ID>/v3_speakers.json
     Resolved: 6, Unresolved: 2
     Unresolved speakers: ['SPEAKER_05', 'SPEAKER_07']
     Review items written. Manually resolve in speaker_registry.json if needed.
```

Inspect `v3_speakers.json` — check `speaker_map` for name/role/confidence accuracy. Manually verify by watching the video at the `sample_timestamps` for any suspect entries. For unresolved speakers, add them manually to `speaker_registry.json` if you can identify them.

- [ ] **Step 3: Commit**

```bash
git add pipeline/v3_resolve_speakers.py
git commit -m "feat: add V3 multimodal speaker resolution with Gemini + registry"
```

---

## Task 8: V4 — Turn Merge (TDD)

**Files:**
- Create: `pipeline/v4_merge_turns.py`
- Create: `tests/fixtures/sample_diarization.json`
- Create: `tests/fixtures/sample_speaker_map.json`
- Create: `tests/fixtures/sample_transcript_segments.json`
- Create: `tests/test_v4_merge_turns.py`

Merges pyannote micro-segments into speaker turns. Short turns (< 4 sec) surrounded by a different speaker's longer turns are embedded as interjections. Assigns `speaking_duration_seconds`, verbatim text, and stable segment IDs.

- [ ] **Step 1: Write test fixtures**

`tests/fixtures/sample_diarization.json`:
```json
{
  "segments": [
    {"start": 0.0,  "end": 12.0, "speaker": "SPEAKER_00"},
    {"start": 12.2, "end": 13.5, "speaker": "SPEAKER_01"},
    {"start": 13.7, "end": 30.0, "speaker": "SPEAKER_00"},
    {"start": 30.2, "end": 45.0, "speaker": "SPEAKER_01"},
    {"start": 45.2, "end": 46.0, "speaker": "SPEAKER_00"},
    {"start": 46.2, "end": 60.0, "speaker": "SPEAKER_01"}
  ]
}
```

`tests/fixtures/sample_speaker_map.json`:
```json
{
  "SPEAKER_00": {"speaker_id": "Jane_Doe_Comm", "constituency_group": "city_official", "name": "Jane Doe"},
  "SPEAKER_01": {"speaker_id": "John_Smith_DTE", "constituency_group": "utility_representative", "name": "John Smith"}
}
```

`tests/fixtures/sample_transcript_segments.json`:
```json
[
  {"start": 0.0,  "end": 12.0, "text": "If we wait for full municipalization we will be waiting a decade."},
  {"start": 12.2, "end": 13.5, "text": "That's not accurate."},
  {"start": 13.7, "end": 30.0, "text": "The SEU allows us to start building microgrids tomorrow."},
  {"start": 30.2, "end": 45.0, "text": "We urge the commission to reconsider. Duplicating the grid will cost taxpayers millions."},
  {"start": 45.2, "end": 46.0, "text": "Thank you."},
  {"start": 46.2, "end": 60.0, "text": "And introduce severe reliability issues during winter peak hours."}
]
```

- [ ] **Step 2: Write failing tests**

```python
# tests/test_v4_merge_turns.py
import json
import pytest
from pathlib import Path
from pipeline.v4_merge_turns import merge_turns, collect_text
from pipeline.utils import make_segment_id


FIXTURES = Path("tests/fixtures")


def load(name):
    return json.loads((FIXTURES / name).read_text())


@pytest.fixture
def diarization():
    return load("sample_diarization.json")["segments"]


@pytest.fixture
def speaker_map():
    return load("sample_speaker_map.json")


@pytest.fixture
def transcript():
    return load("sample_transcript_segments.json")


def test_short_turn_becomes_interjection(diarization, speaker_map, transcript):
    """SPEAKER_01 from 12.2-13.5 (1.3 sec) is surrounded by SPEAKER_00 → interjection."""
    turns = merge_turns(diarization, speaker_map, transcript)

    # First turn should be Jane's (SPEAKER_00), spanning 0.0–30.0
    jane_turn = turns[0]
    assert jane_turn["speaker_id"] == "Jane_Doe_Comm"
    assert jane_turn["start"] == 0.0
    assert abs(jane_turn["end"] - 30.0) < 1.0

    # Jane's turn should contain John's short interjection
    assert len(jane_turn["interjections"]) == 1
    assert jane_turn["interjections"][0]["speaker_id"] == "John_Smith_DTE"
    assert "accurate" in jane_turn["interjections"][0]["text"]


def test_long_turn_is_primary(diarization, speaker_map, transcript):
    """SPEAKER_01 from 30.2-45.0 (14.8 sec) is primary, not interjection."""
    turns = merge_turns(diarization, speaker_map, transcript)
    john_turn = next(t for t in turns if t["speaker_id"] == "John_Smith_DTE" and t["start"] > 30.0)
    assert john_turn["segment_type"] == "primary"
    assert john_turn["interjections"] == []


def test_speaking_duration_computed(diarization, speaker_map, transcript):
    turns = merge_turns(diarization, speaker_map, transcript)
    for turn in turns:
        assert "speaking_duration_seconds" in turn
        assert isinstance(turn["speaking_duration_seconds"], int)
        assert turn["speaking_duration_seconds"] >= 0


def test_verbatim_text_populated(diarization, speaker_map, transcript):
    turns = merge_turns(diarization, speaker_map, transcript)
    for turn in turns:
        assert "verbatim_text" in turn
        assert len(turn["verbatim_text"]) > 0


def test_collect_text_basic(transcript):
    """collect_text returns text for segments overlapping [start, end]."""
    text = collect_text(transcript, 0.0, 12.0)
    assert "municipalization" in text


def test_collect_text_excludes_outside(transcript):
    text = collect_text(transcript, 30.2, 45.0)
    assert "reconsider" in text
    assert "municipalization" not in text


def test_segment_ids_stable(diarization, speaker_map, transcript):
    """Re-running merge_turns produces identical segment IDs."""
    turns1 = merge_turns(diarization, speaker_map, transcript, video_id="vid_test")
    turns2 = merge_turns(diarization, speaker_map, transcript, video_id="vid_test")
    ids1 = [t["segment_id"] for t in turns1]
    ids2 = [t["segment_id"] for t in turns2]
    assert ids1 == ids2


def test_segment_id_format(diarization, speaker_map, transcript):
    turns = merge_turns(diarization, speaker_map, transcript, video_id="vid_test")
    for turn in turns:
        assert turn["segment_id"].startswith("seg_")
        assert len(turn["segment_id"]) == 12
```

- [ ] **Step 3: Run tests to confirm they fail**

```bash
pytest tests/test_v4_merge_turns.py -v
```

Expected: `ImportError: cannot import name 'merge_turns' from 'pipeline.v4_merge_turns'`

- [ ] **Step 4: Write pipeline/v4_merge_turns.py**

```python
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
    1. Tag each segment as primary (>= interjection_max_sec) or candidate interjection.
    2. A candidate interjection is embedded in the preceding primary turn if:
       - The candidate's duration < interjection_max_sec
       - The next segment after the interjection belongs to the same speaker as the preceding primary
    3. Otherwise the candidate interjection stands as its own primary turn.
    4. Collect verbatim text for each turn from transcript_segments.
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

        if not is_short:
            # Start a primary turn
            turn_segs = [seg]
            # Look ahead: collect any short segments followed by the same speaker (continuation)
            j = i + 1
            while j < len(enriched):
                nxt = enriched[j]
                nxt_is_short = nxt["duration"] < interjection_max_sec
                nxt_same = nxt["speaker_id"] == seg["speaker_id"]

                if nxt_is_short and j + 1 < len(enriched):
                    after = enriched[j + 1]
                    if after["speaker_id"] == seg["speaker_id"]:
                        # Short segment sandwiched before continuation → interjection
                        turn_segs.append(nxt)
                        j += 1
                        continue
                if nxt_same and nxt_is_short:
                    # Short continuation of same speaker → merge into primary
                    turn_segs.append(nxt)
                    j += 1
                    continue
                break

            turns.append(_build_turn(turn_segs, transcript_segments, video_id))
            i = j
        else:
            # Orphaned short segment — treat as its own primary turn
            turns.append(_build_turn([seg], transcript_segments, video_id))
            i += 1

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
```

- [ ] **Step 5: Run tests — expect all pass**

```bash
pytest tests/test_v4_merge_turns.py -v
```

Expected: `8 passed`

- [ ] **Step 6: Run V4 on the real video**

```bash
python pipeline/v4_merge_turns.py <VIDEO_ID>
```

Expected:
```
[V4] Done → processing/<VIDEO_ID>/v4_turns.json  (124 turns, 18 interjections embedded)
```

Spot-check: open `v4_turns.json`, find a turn with interjections and verify the text and structure looks correct.

- [ ] **Step 7: Commit**

```bash
git add pipeline/v4_merge_turns.py tests/test_v4_merge_turns.py tests/fixtures/
git commit -m "feat: add V4 turn merge with interjection detection (TDD)"
```

---

## Task 9: V5 — Agenda Segmentation

**Files:**
- Create: `pipeline/v5_segment.py`

Attempts section boundaries in priority order: (1) agenda PDF via `agenda_url_pattern`, (2) YouTube chapters from `metadata.json`, (3) LLM semantic topic-shift detection on the full transcript.

- [ ] **Step 1: Write pipeline/v5_segment.py**

```python
# pipeline/v5_segment.py
"""
V5: Section boundary detection.

Priority:
  1. Agenda PDF fetched via body_registry agenda_url_pattern
  2. YouTube chapter markers from metadata.json
  3. LLM semantic topic-shift detection on full transcript

Usage:
  python pipeline/v5_segment.py <video_id> <governing_body_id>

Outputs:
  processing/{video_id}/v5_sections.json
"""
import argparse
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
    write_json,
)

genai.configure(api_key=os.environ["GEMINI_API_KEY"])


def sections_from_youtube_chapters(chapters: list[str], turns: list[dict]) -> list[dict] | None:
    """Parse YouTube chapter markers into section boundaries."""
    if not chapters:
        return None

    sections = []
    for i, chapter in enumerate(chapters):
        # Format: "HH:MM:SS Title"
        match = re.match(r"(\d{2}:\d{2}:\d{2})\s+(.+)", chapter)
        if not match:
            continue
        ts, title = match.group(1), match.group(2).strip()
        start_sec = parse_timestamp(ts)

        # End is start of next chapter, or end of last turn
        if i + 1 < len(chapters):
            next_match = re.match(r"(\d{2}:\d{2}:\d{2})", chapters[i + 1])
            end_sec = parse_timestamp(next_match.group(1)) if next_match else (turns[-1]["end"] if turns else start_sec + 3600)
        else:
            end_sec = turns[-1]["end"] if turns else start_sec + 3600

        sections.append({
            "section_topic": title,
            "start_sec": start_sec,
            "end_sec": end_sec,
            "source": "youtube_chapters",
        })

    return sections if sections else None


def sections_from_llm(transcript_segments: list[dict], turns: list[dict]) -> list[dict]:
    """Use Gemini to detect section boundaries from topic shifts in the transcript."""
    # Build a compact transcript for LLM (speaker + text, no word timestamps)
    compact_lines = []
    for turn in turns:
        compact_lines.append(f"[{turn['start_timestamp']}] {turn['speaker_id']}: {turn['verbatim_text'][:200]}")
    compact_transcript = "\n".join(compact_lines)

    model = genai.GenerativeModel("gemini-2.5-pro")
    prompt = f"""Analyze this city government meeting transcript and identify distinct agenda sections.

A section is a coherent topic of discussion that persists for at least 3 minutes. 
Ignore brief procedural moments (roll call, minute approval) unless they last > 3 minutes.

Transcript (speaker turns with timestamps):
{compact_transcript[:80000]}

Return ONLY valid JSON — a list of sections in order:
[
  {{
    "section_topic": "Brief descriptive name of the agenda item",
    "start_timestamp": "HH:MM:SS",
    "end_timestamp": "HH:MM:SS"
  }}
]

Use exact timestamps that appear in the transcript above."""

    response = model.generate_content(prompt)
    text = response.text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\n?", "", text)
        text = re.sub(r"\n?```$", "", text)

    raw = json.loads(text)
    return [
        {
            "section_topic": s["section_topic"],
            "start_sec": parse_timestamp(s["start_timestamp"]),
            "end_sec": parse_timestamp(s["end_timestamp"]),
            "source": "llm_topic_shift",
        }
        for s in raw
    ]


def main():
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
    transcript = load_json(processing_path(args.video_id, "v1_transcript.json"))
    turns = turns_data["turns"]

    sections = None

    # Priority 1: YouTube chapters
    chapters = metadata.get("youtube_chapters", [])
    if chapters:
        print(f"[V5] Found {len(chapters)} YouTube chapter markers — using as section boundaries.")
        sections = sections_from_youtube_chapters(chapters, turns)

    # Priority 2: LLM topic-shift detection
    if not sections:
        print(f"[V5] No chapters found — using LLM topic-shift detection...")
        sections = sections_from_llm(transcript["segments"], turns)

    write_json(out_path, {"sections": sections})
    print(f"[V5] Done → {out_path}  ({len(sections)} sections, source: {sections[0]['source'] if sections else 'none'})")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run V5**

```bash
python pipeline/v5_segment.py <VIDEO_ID> ann_arbor_sustainability_commission
```

Expected (with YouTube chapters):
```
[V5] Found 6 YouTube chapter markers — using as section boundaries.
[V5] Done → processing/<VIDEO_ID>/v5_sections.json  (6 sections, source: youtube_chapters)
```

Inspect `v5_sections.json` — verify section topics and timestamps cover the full meeting without gaps or major overlaps.

- [ ] **Step 3: Commit**

```bash
git add pipeline/v5_segment.py
git commit -m "feat: add V5 agenda segmentation (YouTube chapters → LLM fallback)"
```

---

## Task 10: V6 — Section Extraction

**Files:**
- Create: `pipeline/v6_extract_sections.py`

For each section from V5, builds the section's speaker turns (text only), then calls Gemini to extract: `section_summary`, all six flags, `entities_discussed` (with `mention_count`, `definition_in_context`), and `speakers_in_section` (with `position_summary`, `framing_used`, `stance_shift_within_session`).

- [ ] **Step 1: Write pipeline/v6_extract_sections.py**

```python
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
    return json.loads(text)


def main():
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
```

- [ ] **Step 2: Run V6**

```bash
python pipeline/v6_extract_sections.py <VIDEO_ID>
```

Expected:
```
[V6] Extracting section 1/6: Call to Order...
[V6] Extracting section 2/6: Sustainable Energy Utility (SEU) Proposal...
...
[V6] Done → processing/<VIDEO_ID>/v6_extracts.json  (6 sections extracted)
```

Inspect `v6_extracts.json` — read the `section_summary` and flags for the substantive sections. Verify entities look correct and `mention_count` is plausible.

- [ ] **Step 3: Commit**

```bash
git add pipeline/v6_extract_sections.py
git commit -m "feat: add V6 section-level LLM extraction"
```

---

## Task 11: V7 — Multimodal Argumentation

**Files:**
- Create: `pipeline/v7_argumentation.py`

For each speaker turn from V4, calls Gemini 2.5 Pro with the video (same `file_uri` from V0) + turn timestamps + verbatim text. Extracts: `core_claim`, `stance_on_topic`, `evidence_provided`, `framing_used`, `tone`, `demeanor`, `responds_to_segment_id`, `citations`. Processes turns section by section to keep prompt context focused.

- [ ] **Step 1: Write pipeline/v7_argumentation.py**

```python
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

    # Load Gemini file (re-uses existing upload from V0)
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

        # Process in batches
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
```

- [ ] **Step 2: Run V7**

```bash
python pipeline/v7_argumentation.py <VIDEO_ID>
```

Expected (takes 10-20 min for a 2hr meeting):
```
[V7] Using Gemini file: files/abc123xyz
[V7] Section 'Call to Order': 3 turns...
[V7] Section 'Sustainable Energy Utility (SEU) Proposal': 47 turns...
...
[V7] Done → processing/<VIDEO_ID>/v7_argumentation.json  (124 turns analyzed)
```

Spot-check: find a segment ID for a substantive turn and inspect its `core_claim`, `tone`, `demeanor`. Verify `responds_to_segment_id` is populated for at least one explicit response.

- [ ] **Step 3: Commit**

```bash
git add pipeline/v7_argumentation.py
git commit -m "feat: add V7 multimodal argumentation extraction via Gemini"
```

---

## Task 12: V8 — JSON Assembly + Validation (TDD)

**Files:**
- Create: `pipeline/v8_assemble.py`
- Create: `tests/fixtures/sample_turns.json`
- Create: `tests/fixtures/sample_sections.json`
- Create: `tests/fixtures/sample_extracts.json`
- Create: `tests/fixtures/sample_argumentation.json`
- Create: `tests/test_v8_assemble.py`

Merges all intermediate outputs into the final JSON structure, validates against the schema, and writes `output/{video_id}.json`.

- [ ] **Step 1: Write test fixtures**

`tests/fixtures/sample_turns.json`:
```json
{
  "turns": [
    {
      "segment_id": "seg_7e2d1a9c",
      "segment_type": "primary",
      "speaker_id": "Jane_Doe_Comm",
      "constituency_group": "city_official",
      "start": 1090.0,
      "end": 1185.0,
      "start_timestamp": "00:18:10",
      "end_timestamp": "00:19:45",
      "speaking_duration_seconds": 95,
      "verbatim_text": "If we wait for full municipalization we will be waiting a decade.",
      "interjections": [
        {"speaker_id": "John_Smith_DTE", "text": "That's not accurate.", "timestamp": "00:18:52"}
      ]
    }
  ]
}
```

`tests/fixtures/sample_sections.json`:
```json
{
  "sections": [
    {
      "section_topic": "SEU Proposal",
      "start_sec": 930.0,
      "end_sec": 4245.0,
      "source": "youtube_chapters"
    }
  ]
}
```

`tests/fixtures/sample_extracts.json`:
```json
{
  "sections": [
    {
      "section_id": "sec_a3f9b2c1",
      "section_topic": "SEU Proposal",
      "start_sec": 930.0,
      "end_sec": 4245.0,
      "start_timestamp": "00:15:30",
      "end_timestamp": "01:10:45",
      "section_summary": "Commission debated SEU feasibility. No agreement reached.",
      "funding_discussed": null,
      "barriers_named": "State preemption law cited.",
      "coalition_named": null,
      "legislation_named": "State Preemption Law 204.",
      "agreement_reached": null,
      "support_opposition_reasons_stated": "DTE cited cost; chair cited speed.",
      "speakers_in_section": [
        {
          "speaker_id": "Jane_Doe_Comm",
          "constituency_group": "city_official",
          "constituency_group_notes": null,
          "inferred_role": "Commission Chair",
          "position_summary": "Supports SEU as fastest path.",
          "framing_used": "Speed and pragmatism.",
          "stance_shift_within_session": false,
          "stance_shift_description": null
        }
      ],
      "entities_discussed": [
        {
          "entity_name": "Sustainable Energy Utility (SEU)",
          "entity_type": "Program/Policy",
          "definition_in_context": "Supplementary municipal utility for solar microgrids.",
          "mention_count": 14
        }
      ]
    }
  ]
}
```

`tests/fixtures/sample_argumentation.json`:
```json
{
  "argumentation": {
    "seg_7e2d1a9c": {
      "segment_id": "seg_7e2d1a9c",
      "core_claim": "SEU is fastest path to decarbonization.",
      "stance_on_topic": "Support",
      "evidence_provided": "Timeline comparison cited.",
      "framing_used": "Speed and pragmatism.",
      "tone": "Urgent, Persuasive",
      "demeanor": "Direct eye contact, gesturing.",
      "inference_source": "multimodal_gemini",
      "responds_to_segment_id": null,
      "citations": []
    }
  }
}
```

- [ ] **Step 2: Write failing tests**

```python
# tests/test_v8_assemble.py
import json
import pytest
from pathlib import Path
from pipeline.v8_assemble import assemble_section, validate_output, build_segment


FIXTURES = Path("tests/fixtures")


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
        "video_metadata": {**metadata},  # missing meeting_summary in metadata — wait, it's there
        "meeting_sections": [section],
    }
    # Remove a required field from video_metadata
    del output["video_metadata"]["body_description"]
    with pytest.raises(Exception):
        validate_output(output)
```

- [ ] **Step 3: Run tests to confirm they fail**

```bash
pytest tests/test_v8_assemble.py -v
```

Expected: `ImportError: cannot import name 'assemble_section' from 'pipeline.v8_assemble'`

- [ ] **Step 4: Write pipeline/v8_assemble.py**

```python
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
SCHEMA_PATH = Path("schema/video_output_schema.json")


def build_segment(turn: dict, argumentation: dict | None) -> dict:
    """Merge a turn from V4 with its argumentation from V7 into a final segment."""
    if argumentation:
        arg_obj = {
            "core_claim": argumentation.get("core_claim", ""),
            "stance_on_topic": argumentation.get("stance_on_topic", "Unclear"),
            "evidence_provided": argumentation.get("evidence_provided", ""),
            "framing_used": argumentation.get("framing_used", ""),
        }
        av_context = {
            "tone": argumentation.get("tone", ""),
            "demeanor": argumentation.get("demeanor", ""),
            "inference_source": argumentation.get("inference_source", "multimodal_gemini"),
        }
        responds_to = argumentation.get("responds_to_segment_id")
        citations = argumentation.get("citations", [])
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
) -> dict:
    """Assemble one section from its V6 extract + V4 turns + V7 argumentation."""
    segments = []
    for turn in section_turns:
        arg = argumentation_map.get(turn["segment_id"])
        segments.append(build_segment(turn, arg))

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
        "speakers_in_section": section_extract.get("speakers_in_section", []),
        "entities_discussed": section_extract.get("entities_discussed", []),
        "segment_breakdown": segments,
    }


def validate_output(output: dict) -> None:
    """Validate final JSON against schema. Raises jsonschema.ValidationError if invalid."""
    schema = json.loads(SCHEMA_PATH.read_text())
    jsonschema.validate(instance=output, schema=schema)


def main():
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
    arg_data = load_json(processing_path(args.video_id, "v7_argumentation.json"))

    turns = turns_data["turns"]
    sections = extracts_data["sections"]
    argumentation_map = arg_data["argumentation"]

    assembled_sections = []
    for section in sections:
        section_turns = [
            t for t in turns
            if t["end"] > section["start_sec"] and t["start"] < section["end_sec"]
        ]
        assembled_sections.append(
            assemble_section(section, section_turns, argumentation_map)
        )

    output = {
        "video_metadata": {
            "source_id": metadata["source_id"],
            "city_or_municipality": metadata.get("city_or_municipality", ""),
            "governing_body": metadata.get("governing_body", ""),
            "body_description": metadata["body_description"],
            "attendance": metadata.get("governing_body_roster", []),
            "video_title": metadata["video_title"],
            "published_date": metadata["published_date"],
            "extracted_date": date.today().isoformat(),
            "gemini_file_uri": metadata.get("gemini_file_uri", ""),
            "meeting_summary": assembled_sections[0]["section_summary"] if assembled_sections else "",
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
```

- [ ] **Step 5: Run tests — expect all pass**

```bash
pytest tests/test_v8_assemble.py -v
```

Expected: `5 passed`

- [ ] **Step 6: Run V8 on the real video**

```bash
python pipeline/v8_assemble.py <VIDEO_ID>
```

Expected:
```
[V8] Validating against schema...
[V8] Done → output/<VIDEO_ID>.json
     6 sections, 124 segments
```

If schema validation fails, read the `jsonschema.ValidationError` message — it will pinpoint the exact field and section. Fix the relevant upstream extraction or the assembly logic.

- [ ] **Step 7: Commit**

```bash
git add pipeline/v8_assemble.py tests/test_v8_assemble.py tests/fixtures/
git commit -m "feat: add V8 JSON assembly with schema validation (TDD)"
```

---

## Task 13: CLI Orchestrator

**Files:**
- Create: `run_pipeline.py`

Runs V0–V8 in sequence with cache-aware skip logic. Single entry point for processing a new video.

- [ ] **Step 1: Write run_pipeline.py**

```python
#!/usr/bin/env python3
# run_pipeline.py
"""
Grapevine Video Discourse Pipeline — end-to-end orchestrator.

Runs V0–V8 in sequence. Each step is skipped if its output cache file exists.
Delete the cache file for a step to re-run it.

Usage:
  python run_pipeline.py <youtube_url> <governing_body_id> [options]

Options:
  --source-url URL    Governing body webpage (for first-time body registry creation)
  --whisper-model M   Whisper model: tiny|base|small|medium|large-v2 (default: large-v2)
  --skip-v7           Skip multimodal argumentation (faster, no tone/demeanor/responds_to)
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

from pipeline.utils import is_cached, processing_path


def extract_video_id(url: str) -> str:
    match = re.search(r"(?:v=|youtu\.be/)([A-Za-z0-9_-]{11})", url)
    if not match:
        raise ValueError(f"Cannot extract video ID from URL: {url}")
    return match.group(1)


def run_step(cmd: list[str], step_name: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {step_name}")
    print(f"{'='*60}")
    result = subprocess.run([sys.executable] + cmd)
    if result.returncode != 0:
        print(f"\n[ERROR] {step_name} failed. Fix the error above and re-run.")
        print(f"  Completed steps are cached and will be skipped on re-run.")
        sys.exit(result.returncode)


def main():
    parser = argparse.ArgumentParser(description="Run video discourse pipeline V0-V8")
    parser.add_argument("url", help="YouTube video URL")
    parser.add_argument("governing_body_id", help="e.g. ann_arbor_sustainability_commission")
    parser.add_argument("--source-url", default=None)
    parser.add_argument("--whisper-model", default="large-v2")
    parser.add_argument("--skip-v7", action="store_true", help="Skip multimodal argumentation")
    args = parser.parse_args()

    video_id = extract_video_id(args.url)
    gbi = args.governing_body_id

    print(f"\nGrapevine Video Discourse Pipeline")
    print(f"Video ID: {video_id}")
    print(f"Governing body: {gbi}")
    print(f"Whisper model: {args.whisper_model}")

    v0_cmd = ["pipeline/v0_ingest.py", args.url, gbi]
    if args.source_url:
        v0_cmd += ["--source-url", args.source_url]
    run_step(v0_cmd, "V0: YouTube ingest + body registry + Gemini upload")

    run_step(
        ["pipeline/v1_transcribe.py", video_id, "--model", args.whisper_model],
        "V1: Whisper transcription"
    )
    run_step(["pipeline/v2_diarize.py", video_id], "V2: pyannote diarization")
    run_step(["pipeline/v3_resolve_speakers.py", video_id, gbi], "V3: Multimodal speaker resolution")
    run_step(["pipeline/v4_merge_turns.py", video_id], "V4: Turn merge")
    run_step(["pipeline/v5_segment.py", video_id, gbi], "V5: Agenda segmentation")
    run_step(["pipeline/v6_extract_sections.py", video_id], "V6: Section extraction")

    if not args.skip_v7:
        run_step(["pipeline/v7_argumentation.py", video_id], "V7: Multimodal argumentation")
    else:
        print("\n[Skipping V7 — multimodal argumentation]")

    run_step(["pipeline/v8_assemble.py", video_id], "V8: JSON assembly + validation")

    output_path = Path("output") / f"{video_id}.json"
    print(f"\n{'='*60}")
    print(f"  Pipeline complete!")
    print(f"  Output: {output_path}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Make executable and test**

```bash
chmod +x run_pipeline.py
python run_pipeline.py --help
```

Expected: prints usage without error.

- [ ] **Step 3: Commit**

```bash
git add run_pipeline.py
git commit -m "feat: add run_pipeline.py CLI orchestrator for V0-V8"
```

---

## Task 14: End-to-End Smoke Test

Verify the full pipeline produces a valid output JSON for one Ann Arbor Sustainability Commission video. Check all prototype success criteria.

- [ ] **Step 1: Run all tests**

```bash
pytest -v
```

Expected: all tests pass. Fix any failures before proceeding.

- [ ] **Step 2: Run the full pipeline on a real video**

Pick a video: Search YouTube for "Ann Arbor Sustainability Commission" and pick a meeting from 2024 or 2025 that has chapter markers if possible.

```bash
python run_pipeline.py \
  "https://www.youtube.com/watch?v=<VIDEO_ID>" \
  ann_arbor_sustainability_commission \
  --whisper-model large-v2
```

This will take 30-60 minutes total (dominated by V1 Whisper + V7 Gemini).

- [ ] **Step 3: Verify prototype success criteria**

Open `output/<VIDEO_ID>.json` and verify each criterion:

```bash
python -c "
import json
from pathlib import Path

data = json.loads(Path('output/<VIDEO_ID>.json').read_text())
meta = data['video_metadata']
sections = data['meeting_sections']
all_segments = [seg for s in sections for seg in s['segment_breakdown']]

print('=== Prototype Success Criteria ===')
print(f'1. body_description populated: {bool(meta[\"body_description\"])}')
print(f'2. Sections with summaries: {sum(1 for s in sections if s[\"section_summary\"])} (need >= 3)')
print(f'3. Total segments: {len(all_segments)}')
print(f'4. Segments with tone/demeanor: {sum(1 for s in all_segments if s[\"audio_visual_context\"][\"tone\"])} (need >= 10)')
print(f'5. Segments with responds_to: {sum(1 for s in all_segments if s[\"responds_to_segment_id\"])} (need >= 1)')
all_ids = [s[\"segment_id\"] for s in all_segments]
print(f'6. Unique segment IDs: {len(set(all_ids)) == len(all_ids)} (no duplicates)')
print(f'7. All IDs start with seg_: {all(i.startswith(\"seg_\") for i in all_ids)}')
"
```

Expected output (substitute real numbers):
```
=== Prototype Success Criteria ===
1. body_description populated: True
2. Sections with summaries: 6 (need >= 3)
3. Total segments: 124
4. Segments with tone/demeanor: 117 (need >= 10)
5. Segments with responds_to: 8 (need >= 1)
6. Unique segment IDs: True (no duplicates)
7. All IDs start with seg_: True
```

- [ ] **Step 4: Verify ID stability by re-running V8**

```bash
cp output/<VIDEO_ID>.json output/<VIDEO_ID>_run1.json
rm output/<VIDEO_ID>.json  # Delete cache to force re-run
python pipeline/v8_assemble.py <VIDEO_ID>
python -c "
import json
a = json.loads(open('output/<VIDEO_ID>_run1.json').read())
b = json.loads(open('output/<VIDEO_ID>.json').read())
ids_a = {s['segment_id'] for sec in a['meeting_sections'] for s in sec['segment_breakdown']}
ids_b = {s['segment_id'] for sec in b['meeting_sections'] for s in sec['segment_breakdown']}
print(f'IDs identical across runs: {ids_a == ids_b}')
"
```

Expected: `IDs identical across runs: True`

- [ ] **Step 5: Final commit**

```bash
git add .
git commit -m "feat: complete V0-V8 video discourse pipeline prototype — end-to-end verified"
```

---

## Self-Review Checklist

**Spec coverage:**
- ✅ V0–V8 pipeline architecture
- ✅ body_registry.json + speaker_registry.json per governing body
- ✅ Gemini Files API single upload, reused by V3 and V7
- ✅ Whisper transcription (V1)
- ✅ pyannote diarization (V2)
- ✅ Multimodal speaker resolution with visual triangulation (V3)
- ✅ Turn merge with interjection detection at < 4 sec threshold (V4)
- ✅ Agenda segmentation: YouTube chapters → LLM fallback (V5)
- ✅ Section-level extraction with all six flags + entities + speakers (V6)
- ✅ Per-turn multimodal argumentation (V7)
- ✅ JSON assembly with schema validation (V8)
- ✅ Stable SHA-256 section and segment IDs
- ✅ constituency_group seed vocabulary from vocabulary.json
- ✅ framing_used (free text only; framing_category deferred)
- ✅ responds_to_segment_id and citations in segments
- ✅ stance_shift_within_session in speakers_in_section
- ✅ speaking_duration_seconds and mention_count
- ✅ body_registry validation gate with blocking exit
- ✅ Roster age check warning in V3
- ✅ review_items for unresolved speakers
- ✅ Prototype success criteria verification script

**V9 (DuckDB):** Deferred per spec — noted in plan header as out of scope for prototype.
