# Smoke Test Playbook: Grapevine Video Pipeline

---

## Prerequisites

### Accounts & API Keys

| What | Where | Used by |
|---|---|---|
| Gemini API key | [aistudio.google.com](https://aistudio.google.com) → "Get API Key" | V0, V3, V5, V6, V7 |
| Hugging Face token | [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) → New token (read) | V2 |
| HF model license (pyannote) | [huggingface.co/pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1) → "Agree and access repository" | V2 |

You must accept the pyannote license while **logged in as the same HF account** that issued the token, or V2 will fail with a 403.

### System Dependencies

```bash
brew install ffmpeg   # required by yt-dlp audio extraction
```

### Python Packages

```bash
cd /Users/calebjohnson/Desktop/Grapevine/video_analysis
pip install -r requirements.txt
```

First time V2 runs it will download ~1 GB of pyannote model weights from HF. This happens automatically.

**Disk space**: Plan for ~2 GB per 2-hour meeting video (video + audio + intermediates).

---

## Step 1 — Pick a Test Video

Go to YouTube and search: **`Ann Arbor Sustainability Commission`**

Prefer a video that:
- Is from **2024 or 2025** (roster is dated; older videos trigger V3 roster-age warnings)
- Has **YouTube chapter markers** in the description (improves V5 section segmentation significantly)
- Is a **full regular meeting** (not a special workshop)
- Is **under 3 hours** (~2 hours is the sweet spot for Whisper performance)

How to check for chapter markers: scroll the video description on YouTube — they appear as `0:00 Call to Order`, `0:15:30 SEU Proposal`, etc. The progress bar will also show segment marks.

**If the channel doesn't use chapter markers** (common for low-view archival channels), V5 will triangulate using only the official agenda (if URL pattern is set) and the transcript. Results are still good — the transcript is ground truth regardless.

---

## Step 2 — Fill in the Body Registry

File: `registries/ann_arbor_sustainability_commission/body_registry.json`

The file already exists with `"validated": true`. Before running, fill in:

**`current_roster`** — One entry per current member. For commission members appointed by City Council, `constituency_group` is `"city_official"`. Format:

```json
"current_roster": [
  {"name": "Full Name", "role": "Chair", "constituency_group": "city_official"},
  {"name": "Full Name", "role": "Vice Chair", "constituency_group": "city_official"},
  {"name": "Full Name", "role": "Member", "constituency_group": "city_official"}
]
```

**`roster_as_of_date`** — The date you pulled this roster (today), as `"YYYY-MM-DD"`. V3 uses this to assess whether the roster predates the video.

**`source_url`** — The URL you found the roster at, for future reference.

**`agenda_url_pattern`** — Only fill this if there is a predictable, date-substitutable URL for agendas (e.g., `https://city.gov/agendas/{date}`). If agendas are on a general search calendar with no predictable per-meeting URL, leave this empty. V5 will triangulate using transcript only, which still works.

---

## Step 3 — Set Environment Variables

```bash
export GEMINI_API_KEY="your_key_here"
export HF_TOKEN="hf_your_token_here"
```

Add to `~/.zshrc` to avoid re-entering.

---

## Step 4 — Run V0–V6 First (Dry Pass Without V7)

Run with `--skip-v7` first. This validates section segmentation and speaker resolution before spending Gemini quota on per-turn argumentation.

```bash
cd /Users/calebjohnson/Desktop/Grapevine/video_analysis

python run_pipeline.py \
  "https://www.youtube.com/watch?v=YOUR_VIDEO_ID" \
  ann_arbor_sustainability_commission \
  --whisper-model large-v2 \
  --skip-v7
```

### Time Estimates

| Step | What's happening | Estimate |
|---|---|---|
| V0 | Download video + audio, upload to Gemini Files API | 5–15 min |
| V1 | Whisper large-v2 transcription | 15–30 min |
| V2 | pyannote diarization (first run: +5 min model download) | 5–20 min |
| V3 | Gemini multimodal speaker ID | 2–5 min |
| V4 | Turn merge (pure Python, no API) | <1 min |
| V5 | Gemini section segmentation | 2–5 min |
| V6 | Gemini section extraction (~5–10 calls) | 5–15 min |
| V8 | JSON assembly + schema validation | <1 min |

**Total for dry pass: ~35–90 min** depending on video length and network.

---

## Review Gate A — Speaker Resolution (After V3)

```bash
cat processing/YOUR_VIDEO_ID/v3_speakers.json | python3 -m json.tool | head -100
```

Check:
1. **`speaker_map`** — Do resolved names match real commission members? Scrutinize anything with `confidence` below 0.7.
2. **`unresolved`** — Clusters Gemini couldn't identify. 1–3 is normal (community members, one-time attendees). More than 5 suggests the video has no visible name placards and the roll call may have been unclear.
3. **`speaker_registry.json`** — Open `registries/ann_arbor_sustainability_commission/speaker_registry.json`. Any entry with `"validated": false` (confidence < 0.85) should be reviewed and corrected manually if wrong.

**If speaker resolution is wrong**: Edit `v3_speakers.json` to correct the `speaker_map`, then delete `v4_turns.json` through the output and re-run. V0–V3 caches will be preserved; V4 onward re-runs with corrected IDs.

---

## Review Gate B — Section Segmentation (After V5)

```bash
cat processing/YOUR_VIDEO_ID/v5_sections.json | python3 -m json.tool
```

Check:
1. **Section count** — A standard commission meeting typically yields 5–10 sections (call to order, public comment, agenda items, adjournment). One giant section spanning 90 minutes means V5 missed boundaries.
2. **Timestamps** — Do sections cover the full meeting with no big gaps? Sections must be non-overlapping and collectively span the full duration.
3. **`source_notes`** — Non-null values flag deviations between sources (e.g., an agenda item that was postponed). These are substantive findings, read them.
4. **Housekeeping section** — There should be an early section for roll call / agenda amendments, even if the formal agenda doesn't list it. V5 is specifically designed to detect this.

**If sections are wrong**: Delete `v5_sections.json` and `v6_extracts.json`, re-run. V0–V4 are cached.

---

## Review Gate C — Section Extracts (After V6)

```bash
python3 -c "
import json
from pathlib import Path
d = json.loads(Path('processing/YOUR_VIDEO_ID/v6_extracts.json').read_text())
for s in d['sections']:
    print(f\"\n{s['section_topic']}\")
    print(f\"  Summary: {s.get('section_summary','')[:120]}\")
    print(f\"  Flags: barriers={bool(s['barriers_named'])}, legislation={bool(s['legislation_named'])}, agreement={bool(s['agreement_reached'])}\")
    print(f\"  Entities: {len(s.get('entities_discussed',[]))}, Speakers: {len(s.get('speakers_in_section',[]))}\")
"
```

Check:
1. **Summaries are substantive** — Not just "this section discussed X" but what was argued and what happened.
2. **Flags** — At least 3 sections should have non-null flags (barriers, legislation, etc.) for a typical commission meeting.
3. **Entities** — Should see specific program names, legislation, organizations — not generic placeholder text.

---

## Step 5 — Run Full Pipeline With V7

Once the dry pass looks good, re-run without `--skip-v7`. All earlier steps are cached.

```bash
rm output/YOUR_VIDEO_ID.json

python run_pipeline.py \
  "https://www.youtube.com/watch?v=YOUR_VIDEO_ID" \
  ann_arbor_sustainability_commission \
  --whisper-model large-v2
```

V7 is the longest remaining step: ~20–40 minutes for a 2-hour meeting (~100 turns, batches of 5, ~20 Gemini API calls).

**Gemini Files API expiry**: The uploaded video is valid for 48 hours. If more than 48 hours have passed since V0:
1. Delete `processing/YOUR_VIDEO_ID/metadata.json`
2. Re-run — V0 re-uploads and updates `gemini_file_uri`
3. V1–V6 caches are preserved; only V3 and V7 need the file URI

---

## Step 6 — Verify Prototype Success Criteria

```bash
python3 -c "
import json
from pathlib import Path

data = json.loads(Path('output/YOUR_VIDEO_ID.json').read_text())
meta = data['video_metadata']
sections = data['meeting_sections']
all_segments = [seg for s in sections for seg in s['segment_breakdown']]

print('=== Prototype Success Criteria ===')
print(f'1. body_description populated: {bool(meta[\"body_description\"])}')
print(f'2. Sections with summaries: {sum(1 for s in sections if s[\"section_summary\"])} (need >= 3)')
print(f'3. Total segments: {len(all_segments)}')
print(f'4. Segments with tone/demeanor (multimodal): {sum(1 for s in all_segments if s[\"audio_visual_context\"][\"tone\"])} (need >= 10)')
print(f'5. Segments with responds_to: {sum(1 for s in all_segments if s[\"responds_to_segment_id\"])} (need >= 1)')
all_ids = [s['segment_id'] for s in all_segments]
print(f'6. Unique segment IDs: {len(set(all_ids)) == len(all_ids)} (no duplicates)')
print(f'7. All IDs start with seg_: {all(i.startswith(\"seg_\") for i in all_ids)}')
resolved = sum(1 for s in all_segments if s['speaker_id'] != 'unknown')
print(f'8. Speaker ID resolution: {resolved}/{len(all_segments)} = {100*resolved//len(all_segments) if all_segments else 0}% (need > 80%)')
"
```

---

## Step 7 — Verify ID Stability

Re-running V8 must produce byte-identical segment IDs (required for future cross-video queries).

```bash
cp output/YOUR_VIDEO_ID.json output/YOUR_VIDEO_ID_run1.json
rm output/YOUR_VIDEO_ID.json

python3 -m pipeline.v8_assemble YOUR_VIDEO_ID

python3 -c "
import json
a = json.loads(open('output/YOUR_VIDEO_ID_run1.json').read())
b = json.loads(open('output/YOUR_VIDEO_ID.json').read())
ids_a = {s['segment_id'] for sec in a['meeting_sections'] for s in sec['segment_breakdown']}
ids_b = {s['segment_id'] for sec in b['meeting_sections'] for s in sec['segment_breakdown']}
print(f'IDs identical across runs: {ids_a == ids_b}')
"

rm output/YOUR_VIDEO_ID_run1.json
```

Expected: `IDs identical across runs: True`

---

## Troubleshooting Reference

| Symptom | Cause | Fix |
|---|---|---|
| `[V0] body_registry.json exists but is not validated` | `validated: false` in registry | Edit the file, set `"validated": true` |
| `[V2] HF_TOKEN not set` | Env var missing | `export HF_TOKEN=...` |
| `[V3] Gemini returned non-JSON` | Rate limit or malformed response | Delete `v3_speakers.json`, re-run |
| V3 resolves 0 speakers | No visible name placards in video | Manually edit `v3_speakers.json` speaker_map using roll call transcript |
| `[V7] Retrying batch (1/3)` | Gemini rate limit | Normal — built-in retry, sleeps 5s between attempts |
| V7 fails with "File not found" | Gemini file URI expired (>48hr) | Delete `metadata.json`, re-run V0 to re-upload |
| Schema validation fails at V8 | Required field is null | Check which field failed; usually a missing `section_id` or `speaker_id` |
| Whisper very slow | Running on CPU | `large-v2` on CPU: 4–8x real time. Use `--whisper-model medium` for faster (less accurate) run |
| More than 5 unresolved speakers | No placards + unclear roll call | Use `--skip-v7` first run, manually resolve speakers in registry, then full run |
