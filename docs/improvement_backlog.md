# Pipeline Improvement Backlog

Items surfaced during first live run (Ann Arbor Sustainability Commission, lWvRVUMyLP4, May 2026).
Work through these after the prototype JSON is validated.

---

## Pyannote / Speaker Resolution

- **Cluster fragmentation on long meetings**: pyannote creates multiple clusters for the same speaker when their voice changes over a 2-hour meeting (energy shifts, mic angle, background noise). Fix: after V3 human review, merge embeddings for pyannote IDs that map to the same `speaker_id` into the registry. Gives future videos a stronger composite fingerprint.
- **Short-speaker dropout**: speakers with only 1–2 brief turns (<3s each) get absorbed into adjacent clusters or dropped entirely (Maggie Halpern, Lucas Forgy in the AmeriCorps section). Fix: lower VAD minimum segment duration threshold in V2; also give Gemini more than 3 sample timestamps per speaker in V3.
- **V3 sample coverage**: V3 only checks first 3 timestamps per speaker, all from the first 20-min clip. Later-meeting appearances (where fragmentation happens) are never shown to Gemini. Fix: sample timestamps from across the full meeting, not just the first appearance.

## V5 Segmentation

- **80k char transcript truncation (fixed)**: was silently cutting off sections after ~65 min. Fixed during prototype run by removing hard cap. No further action needed.

## V7 Multimodal Argumentation

- **V7 prompt: stance enum not enforced** — Gemini returned "Informative" (not a valid enum value). Fix: add explicit instruction "Use ONLY one of: Support | Oppose | Neutral | Unclear".
- **V7 prompt: citation format not enforced** — Gemini returned URL strings instead of `[{cited_speaker_id, description}]`. Fix: add explicit format instruction and clarify citations must reference speakers in the meeting, not external URLs.
- **Per-batch mini-clips** (biggest cost reduction): Trim a clip of just the batch's turns + 30s buffer per batch instead of the full 10-min section clip. Reduces tokens to ~80k/call and eliminates TPM concerns entirely. Worth implementing before run 2.
- **Skip video for turns <5s**: 71% of turns are under 5 seconds. Run those text-only — near-zero cost for those turns.
- **TPM (tokens per minute) limit** (fixed): Tier 1 cap is 2M TPM. Fixed during prototype run by setting MAX_CLIP_SECS=600 (10 min = ~158k tokens/call, ~632k TPM at 4 calls/min) and switching to Flash.

## General

- **google.generativeai deprecation warning**: all scripts use the deprecated `google.generativeai` package. Needs migration to `google.genai` before the old package stops receiving security patches. Non-trivial — all upload, generate, and file management calls need updating.
- **Maggie Halpern not in speaker_registry**: She attended the March meeting but was manually corrected post-hoc. Add her properly before run 2.
- **V6/V7 parallelism**: both are natural candidates for parallel per-section execution (currently sequential). Low priority for prototype, meaningful speedup at scale.
