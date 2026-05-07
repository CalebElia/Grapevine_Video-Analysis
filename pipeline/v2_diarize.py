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
    """Run pyannote speaker diarization. Returns segments list with speaker labels."""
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
    """CLI entry point for V2 pyannote diarization."""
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
