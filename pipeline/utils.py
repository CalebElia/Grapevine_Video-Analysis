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
    """Load and return JSON content from path. Raises FileNotFoundError if missing."""
    with open(path) as f:
        return json.load(f)


def write_json(path: Path, data: dict) -> None:
    """Serialize data to path as indented JSON, creating parent directories as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def processing_path(video_id: str, filename: str) -> Path:
    """Return the standard path for a processing artifact: processing/{video_id}/{filename}."""
    return PROCESSING_DIR / video_id / filename


def registry_path(governing_body_id: str, filename: str) -> Path:
    """Return the standard path for a registry file: registries/{governing_body_id}/{filename}."""
    return REGISTRY_DIR / governing_body_id / filename


def output_path(video_id: str) -> Path:
    """Return the standard path for final output: output/{video_id}.json."""
    return OUTPUT_DIR / f"{video_id}.json"
