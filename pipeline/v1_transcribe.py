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
    """CLI entry point for V1 Whisper transcription."""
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
