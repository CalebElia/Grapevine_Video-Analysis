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

import huggingface_hub
import torch

# pyannote.audio 3.x passes use_auth_token to hf_hub_download internally,
# but huggingface_hub 0.26+ removed that kwarg. Translate it here.
_orig_hf_hub_download = huggingface_hub.hf_hub_download

def _patched_hf_hub_download(*args, **kwargs):
    if "use_auth_token" in kwargs:
        token_val = kwargs.pop("use_auth_token")
        if token_val is not None and "token" not in kwargs:
            kwargs["token"] = token_val
    return _orig_hf_hub_download(*args, **kwargs)

huggingface_hub.hf_hub_download = _patched_hf_hub_download

# PyTorch 2.6 changed weights_only default to True, breaking pyannote checkpoint loading.
_orig_torch_load = torch.load

def _patched_torch_load(*args, **kwargs):
    kwargs["weights_only"] = False
    return _orig_torch_load(*args, **kwargs)

torch.load = _patched_torch_load

from pyannote.audio import Pipeline

from pipeline.utils import is_cached, load_json, processing_path, write_json


def diarize(audio_path: str, hf_token: str) -> dict:
    """Run pyannote speaker diarization. Returns segments list with speaker labels."""
    print("[V2] Loading pyannote pipeline (first run downloads ~1GB model)...")
    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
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
