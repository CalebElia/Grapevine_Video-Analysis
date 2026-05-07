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

from dotenv import load_dotenv

from pipeline.utils import processing_path

load_dotenv()  # loads .env from project root — no need to `source .env` manually


def extract_video_id(url: str) -> str:
    match = re.search(r"(?:v=|youtu\.be/)([A-Za-z0-9_-]{11})", url)
    if not match:
        raise ValueError(f"Cannot extract video ID from URL: {url}")
    return match.group(1)


def run_step(module: str, step_args: list[str], step_name: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {step_name}")
    print(f"{'='*60}")
    result = subprocess.run([sys.executable, "-m", module] + step_args)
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

    v0_args = [args.url, gbi]
    if args.source_url:
        v0_args += ["--source-url", args.source_url]
    run_step("pipeline.v0_ingest", v0_args, "V0: YouTube ingest + body registry + Gemini upload")

    run_step(
        "pipeline.v1_transcribe",
        [video_id, "--model", args.whisper_model],
        "V1: Whisper transcription",
    )
    run_step("pipeline.v2_diarize", [video_id], "V2: pyannote diarization")
    run_step("pipeline.v3_resolve_speakers", [video_id, gbi], "V3: Multimodal speaker resolution")
    run_step("pipeline.v4_merge_turns", [video_id], "V4: Turn merge")
    run_step("pipeline.v5_segment", [video_id, gbi], "V5: Agenda segmentation")
    run_step("pipeline.v6_extract_sections", [video_id], "V6: Section extraction")

    if not args.skip_v7:
        run_step("pipeline.v7_argumentation", [video_id], "V7: Multimodal argumentation")
    else:
        print("\n[Skipping V7 — multimodal argumentation]")

    run_step("pipeline.v8_assemble", [video_id], "V8: JSON assembly + validation")

    output_path = Path("output") / f"{video_id}.json"
    print(f"\n{'='*60}")
    print(f"  Pipeline complete!")
    print(f"  Output: {output_path}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
