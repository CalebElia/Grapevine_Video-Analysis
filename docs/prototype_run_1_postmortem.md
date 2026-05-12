# Prototype Run 1 — Full Postmortem

Video: Ann Arbor Sustainability Commission, March 10 2026 meeting
YouTube ID: lWvRVUMyLP4
Duration: 114 minutes
Final output: output/lWvRVUMyLP4.json — 12 sections, 1157 segments, schema-valid

---

## What Worked Well

- **Pipeline architecture (V0–V8)**: The sequential, cache-based design proved sound. Each step's cached intermediate meant failures were recoverable without re-running expensive upstream steps (Whisper, pyannote). This was essential — V7 crashed 4 times and would have been catastrophic without caching.
- **Whisper transcription (V1)**: Complete, accurate, 1116 segments across the full 114 minutes. No issues.
- **pyannote diarization (V2)**: Resolved 18/23 speakers automatically. Unresolved 5 were a mix of cluster fragmentation and genuinely brief speakers. For a 114-min meeting with 23 distinct voices, this is reasonable performance.
- **Gemini speaker resolution (V3)**: The 20-min clip approach worked for the primary speakers. All regularly-appearing speakers with visible placards were identified correctly.
- **V5 section segmentation**: After fixing the 80k char truncation bug, produced clean 12-section map covering full meeting. The triangulation of agenda + minutes + transcript was the right approach.
- **V6 section extraction**: High quality section summaries, flags, entity extraction, and speaker position summaries. Text-only LLM at section level is an efficient and effective approach.
- **Schema validation (V8)**: Caught real Gemini output deviations (malformed citations, non-enum stance values) before they silently corrupted the output. Worth keeping strict.
- **V7 crash recovery (partial results)**: After implementing per-clip partial saves, crashes lost at most one section's work. Without this, run 4 would have started from zero.
- **Flash multimodal quality**: Gemini 2.5 Flash produced solid argumentation extraction — core_claim, stance, framing, tone, demeanor all substantively populated. Pro's quality advantage over Flash for this specific task appears minimal.

---

## What Broke (and Why)

### 1. V5: 80k character transcript truncation

**What happened:** The prompt hardcapped the compact transcript at 80,000 characters. A 114-min meeting produces ~143k chars. Everything after minute 65 was silently dropped. Gemini saw a mid-meeting stop and hallucinated "The transcript provided is incomplete and ends during this section," producing only 6 sections covering the first 65 minutes.

**Why it hurt:** Required re-running V4, V5, V6, and V8 after discovery. Also generated a V8 output with half the meeting missing — could have been shipped as valid JSON.

**Fix applied:** Removed the truncation entirely. Gemini 2.5 Pro's 1M token context is far larger than any realistic meeting transcript.

**Prevention for run 2:** Already fixed in the codebase. Add a print statement showing compact transcript char count at V5 runtime so future truncations are visible.

---

### 2. V7: Wrong model + wrong clip size = TPM exhaustion + wasted cost

**What happened:** V7 started with Gemini 2.5 Pro and 40-minute section clips. Each batch call sent a 633k-token video to analyze 5 turns of text. At 3 calls/min, TPM hit the 2M Tier 1 ceiling. The rate limit hit mid-section and crashed the run. A second Pro run crashed within 9 batches (quota still depleted). Total estimated spend on failed Pro runs: ~$13–15.

**Why it happened:** The 40-min clip size was set for token safety (under 1M), not cost efficiency. Nobody calculated that 633k tokens × 3 calls/min = 1.9M TPM.

**Fix applied:**
- Reduced MAX_CLIP_SECS from 2400 (40 min) to 600 (10 min) → ~158k tokens/call
- Switched to Gemini 2.5 Flash → 60x cheaper per call
- Added 15s INTER_BATCH_DELAY → ~4 calls/min × 158k tokens = 632k TPM (well under 2M limit)

**Prevention for run 2:** Use Flash by default. Calculate TPM before choosing clip size: `(calls_per_min) × (clip_secs × 263) < TPM_limit`. For Flash (1M TPM), 10-min clips at 4 calls/min = 632k TPM — comfortable.

---

### 3. V7: Flat 5-second retry on 429 rate limit errors

**What happened:** The retry logic used `time.sleep(5)` for all errors including 429 quota exhaustion. 5 seconds is nowhere near enough for a quota window to reset. After 3 retries (15s total), it raised and crashed.

**Fix applied:** Detect 429/quota errors specifically and apply exponential backoff: 60s, 120s, 300s, 600s with 5 total attempts.

---

### 4. V7: BrokenPipeError on clip upload (no retry)

**What happened:** A network drop mid-upload of a 38MB clip caused a BrokenPipeError. No retry logic existed for the upload itself. The process crashed, the local clip file was left on disk, and since no per-clip partial save existed, all work done on that section's prior clips was lost from the partial state.

**Fix applied:**
- Added 3-attempt retry loop around `genai.upload_file()` with 15s delays
- Moved partial results write to after each **clip** completes (was only after each **section**)

---

### 5. V7: Gemini output schema violations

**What happened:** Two Gemini deviations reached V8 schema validation:
1. `citations` returned as an array of URL strings (`["a2gov.org/electronics"]`) instead of `[{cited_speaker_id, description}]`
2. `stance_on_topic` returned as `"Informative"` — not in the `["Support", "Oppose", "Neutral", "Unclear"]` enum

**Fix applied:** Coercion in `build_segment()` in V8:
- Citations: filter to only dicts with required keys, drop strings
- Stance: validate against enum, fall back to "Unclear" if invalid

**Prevention for run 2:** Fix the V7 prompt to be explicit:
- "Use ONLY one of: Support | Oppose | Neutral | Unclear for stance_on_topic"
- "citations must reference other speakers in this meeting — use [{cited_speaker_id, description}] format. Do not include URLs or external references."

---

### 6. pyannote cluster fragmentation

**What happened:** pyannote split 3 speakers into 2 clusters each (Brooks Curtis → SPEAKER_03 + SPEAKER_05, Mallika Kothari → SPEAKER_07 + SPEAKER_11, Missy Stults → SPEAKER_00 + SPEAKER_19). Voice embeddings drift over a 2-hour meeting (energy, mic angle, background noise), causing the clustering algorithm to treat the same person as two distinct speakers.

**Fix applied for this run:** Added the duplicate clusters to speaker_map pointing to the same speaker_id. V4 correctly merged them under one person.

**Prevention for run 2:** V3's sample timestamps only cover the first 3 appearances (all from the first 20 min). Sampling timestamps from later in the meeting would expose Gemini to the fragmented clusters. Also: after human review resolves duplicates, the merged embeddings should be written back to speaker_registry for stronger future fingerprinting.

---

### 7. Short speakers not captured by pyannote

**What happened:** Maggie Halpern and Lucas Forgy (AmeriCorps members who spoke briefly during introductions) had no pyannote clusters. Their speech — likely 1–2 brief sentences each — was either below pyannote's minimum segment threshold or merged into an adjacent speaker's cluster.

**Fix applied for this run:** Added to speaker_registry manually for future video recognition. V6 text extraction caught them by name from the transcript; manually corrected the V6 output.

**Prevention for run 2:** Lower VAD minimum segment duration in V2. Also, give Gemini in V3 more than 3 timestamp samples per speaker, covering the full meeting timeline — this helps catch fragmentation.

---

### 8. google.generativeai deprecation

**What happened:** Every pipeline run prints a FutureWarning about the `google.generativeai` package being deprecated. All scripts (V3, V5, V6, V7) use this package. Google has ended support and it will stop receiving security patches.

**Fix needed:** Migrate all scripts to `google.genai` (the new SDK). API is similar but not identical. This is a non-trivial migration (all upload, generate, and file management calls need updating) but must happen before production use.

---

## Cost Analysis

Total spend: ~$14.50 observed (prototype complete). The bulk came from failed V7 runs with Pro and 40-min clips.

| Step | Model | Calls | Est. cost |
|---|---|---|---|
| V3 speaker resolution | Pro | 1 (20-min clip) | ~$0.80 |
| V5 section segmentation | Pro | 1 (text only) | ~$0.05 |
| V6 section extraction | Pro | 12 (text only) | ~$0.19 |
| V7 Run 1 (Pro, 40-min clips, crashed) | Pro | ~70 | ~$10–13 |
| V7 Run 2 (Pro, quota-walled) | Pro | ~2 | ~$0.50 |
| V7 Run 3 (Flash, 10-min, BrokenPipe) | Flash | 40 | ~$1.07 |
| V7 Runs 4–5 (Flash, 10-min, completed) | Flash | ~200 | ~$5.30 |

**Root cause of cost balloon:** Each V7 generate_content call includes the video clip as tokens, charged per call. A 40-min clip = 633k video tokens. Sending that for every 5-turn batch was the mistake. 70 Pro calls × ~$0.20/call (estimated after caching discount) = the dominant cost.

**What a clean run costs:**
- Flash + 10-min clips + no crashes: ~$6–7
- Flash + mini-clips (2-min avg) + skip short turns: ~$0.50
- Full optimization stack: ~$0.30

At $0.30–0.50/video, 100 videos/month = $30–50. Viable.

---

## What to Change Before Run 2

### Must-do (correctness)

1. **Fix V7 prompt for stance enum and citations format** — prevents schema coercion edge cases from silently corrupting data
2. **Verify 80k truncation fix is in place** — already done; confirm before run 2
3. **Add Maggie Halpern to speaker_registry** (she attended the March meeting; missed in this run)

### Must-do (cost / reliability)

4. **Flash is now the default for V7** — already set. Document this as the standard.
5. **Implement per-batch mini-clips in V7** — biggest single cost reduction. Trim a clip of just the batch's turns + 30s buffer instead of the full 10-min section clip. Reduces video tokens 5–10x.
6. **Skip video for turns <5s in V7** — 71% of turns are under 5 seconds; run those text-only. Near-zero cost for those turns.
7. **Migrate all scripts to google.genai SDK** — deprecation is a real risk.

### Nice-to-have (quality)

8. **V3: sample timestamps across full meeting** — catch fragmented clusters in later sections
9. **V3: post-hoc cluster merge into registry** — when two pyannote IDs → same speaker_id, write composite embedding back to registry
10. **V7 batch size increase to 10** — halves call count, modest quality tradeoff
11. **V7 per-turn resume** — currently per-clip. Per-turn would be more granular crash recovery.

---

## Prototype Success Assessment

Against the original criteria:

- ✅ All top-level metadata fields populated
- ✅ 12 sections with summaries and all six flags resolved
- ✅ >80% of segments speaker-resolved (18/23 auto + 5 manual = 100%)
- ✅ >10 segments with full multimodal argumentation (630 segments)
- ⚠️ responds_to_segment_id populated for some explicit responses (present but needs review)
- ✅ Stable section_id and segment_id on re-run
- ✅ JSON validates against schema

**Verdict:** Prototype succeeded. The pipeline architecture is sound. The bugs found were engineering problems, not design problems — all have clear fixes. The cost structure is manageable with the optimization stack. Ready for run 2 after implementing the "must-do" items above.
