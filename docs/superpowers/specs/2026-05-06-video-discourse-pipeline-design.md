# Grapevine Video Discourse Pipeline — Design Spec
*Draft: 2026-05-06*

---

## Context

Grapevine's existing Layer 2 pipeline transforms PDFs (Climate Action Plans, Annual Reports) into structured Neo4j graph data. This spec designs a parallel input branch that transforms **public city council and committee meeting videos** into structured, queryable JSON — a new data modality that captures what official reports omit: process, representation, framing, deliberation, and political timing.

The output is standalone JSON for the prototype phase. DuckDB will index these JSON files for cross-video queries. Graph integration with the existing Neo4j pipeline is explicitly deferred — entity resolution across the two pipelines is a future architectural problem requiring team coordination.

**Primary analytical goals:**
- Process: how was something achieved; what obstacles were navigated
- Representation: who spoke, how much, from which constituency group
- Framing: how the narrative framing of a topic evolved over time
- Deliberation: how consensus was built; who were coalition members vs. detractors
- Timing/Environment: whether conditions suggest viable implementation

---

## Registry Files (Per-Governing-Body, Not Per-Video)

Two registry files live under `registries/{governing_body_id}/` and are shared across all videos from the same body. They are populated once and reused.

### `body_registry.json`

Stores stable governing body context that cannot be extracted from the video itself:

```json
{
  "governing_body_id": "ann_arbor_sustainability_commission",
  "body_description": "The Sustainability Commission was created by City Council in 2025, combining the Energy and Environmental Commissions. It is comprised of up to 15 members of the public appointed by City Council, and is tasked with advising City Council on sustainability and environmental policies and practices.",
  "source_url": "https://www.a2gov.org/sustainability-commission",
  "current_roster": [
    {"name": "Jane Doe", "role": "Chair", "constituency_group": "city_official"},
    {"name": "John Smith", "role": "Member", "constituency_group": "city_official"}
  ],
  "roster_as_of_date": "2026-03-01",
  "agenda_url_pattern": "https://www.a2gov.org/agendas/{date}",
  "validated": true
}
```

**Population:** V0 checks if this file exists before downloading the video. If missing, it scrapes `source_url` (LLM-parsed HTML → structured JSON) and writes a draft with `"validated": false`, then exits with instructions for the human to review. Once the human sets `"validated": true` and re-runs, every future video from this body reads the registry without re-scraping.

**Roster accuracy for older videos:** V3 compares the video's `published_date` against `roster_as_of_date`. When the video significantly predates the registry entry (> 6 months), V3 weights roll-call-from-transcript more heavily than the registry and generates more ReviewItems, rather than silently applying a roster that may not match.

### `speaker_registry.json`

Stores validated speaker fingerprints across videos:

```json
{
  "governing_body_id": "ann_arbor_sustainability_commission",
  "constituency_vocabulary_version": "1.2",
  "speakers": [
    {
      "speaker_id": "Jane_Doe_Comm",
      "name": "Jane Doe",
      "role": "Commission Chair",
      "constituency_group": "city_official",
      "constituency_group_notes": null,
      "affiliation": "Ann Arbor Sustainability Commission",
      "voice_embedding": [...],
      "aliases": ["Chair Doe", "Jane", "the chair"],
      "validated": true,
      "source": "roll_call",
      "first_seen_video": "vid_yt_ABC123",
      "last_seen_video": "vid_yt_XYZ789"
    }
  ],
  "unresolved_count": 2
}
```

**Compounding improvement:** First video for a new commission → many unresolved speakers → ReviewItems for human validation. By video 5, the registry has validated fingerprints for all regular attendees. New one-time speakers (community members, lobbyists) remain as ReviewItems until validated.

---

## `constituency_group` — Seed Vocabulary + Extensible

A fixed seed vocabulary enables systematic representation analysis. Unknown categories surface as ReviewItems; once validated, new categories are formally added to `registries/vocabulary.json` (version-controlled).

**Seed vocabulary:**
`city_official` | `utility_representative` | `environmental_advocate` | `community_member` | `academic` | `business_representative` | `legal_regulatory` | `unknown`

When V3 or V7 cannot fit a speaker into a seed category:
- `constituency_group` is set to `"unknown"`
- `constituency_group_notes` contains a free-text description (e.g., "appears to represent a faith-based environmental coalition")
- Entry surfaces as a ReviewItem; human either maps it to an existing category or proposes a new vocabulary entry

New vocabulary entries require explicit human approval — additions are intentional, auditable, not silent drift.

---

## `framing_category` — Deferred to Phase 2

`framing_category` is **not included in the prototype schema**. Pre-imposing a framing taxonomy risks forcing findings into categories that don't fit the actual material. In discourse analysis, framing taxonomies are discovered bottom-up from data.

- **Phase 1 (prototype):** Capture only `framing_used` as free text per segment and per speaker-in-section. Full signal, no imposed structure.
- **Phase 2 (after data collection):** Run BERTopic or k-means clustering on accumulated `framing_used` strings across hundreds of segments. Let categories emerge from the data.
- **Phase 3:** Apply the discovered taxonomy as a second-pass annotation — a new `framing_category` field added retroactively to existing JSON files.

---

## Pipeline Architecture: V0–V9

Ten sequential scripts. Each writes a cached intermediate to `processing/{video_id}/`. Re-runs skip completed steps unless the cache file is deleted. Mirrors the existing 0–8 step PDF pipeline philosophy exactly.

```
V0  yt-dlp ingest + Gemini upload  →  check/populate body_registry (scrape if missing;
                                        exit with validation prompt if unvalidated);
                                        download audio + video; extract YouTube metadata
                                        (title, desc, chapters, published_date);
                                        upload video to Gemini Files API → file_uri;
                                        write processing/{video_id}/metadata.json

V1  Whisper transcribe             →  word-timestamped transcript (.json)
                                        [~15 min for 2hr video; most compute-expensive step;
                                         cached — never re-runs unless deleted]

V2  pyannote diarize               →  speaker-turn boundaries (Speaker_00, Speaker_01...)
                                        + voice embeddings per cluster [cached]

V3  multimodal speaker resolve     →  Gemini (file_uri) reads name placards, seating position,
                                        on-screen graphics, speaker self-introductions;
                                        triangulated with voice embeddings (V2) + roll call in
                                        transcript + speaker_registry.json;
                                        weight registry vs. roll-call based on gap between
                                        video published_date and roster_as_of_date;
                                        → resolved speaker_ids + confidence scores;
                                          unknown constituency_groups → constituency_group_notes;
                                          unresolved speakers → ReviewItems [cached]

V4  turn merge                     →  merge Whisper micro-segments into speaker turns;
                                        turns < 4 sec → segment_type "interjection", embedded
                                        in adjacent primary turn's interjections array;
                                        speaking_duration_seconds computed per turn [cached]

V5  agenda segment                 →  priority order:
                                        1. agenda PDF via body_registry agenda_url_pattern
                                        2. YouTube chapter markers
                                        3. LLM semantic topic-shift detection (fallback)
                                        → section boundaries + section_topics [cached]

V6  section extract (text-only)    →  LLM per section:
                                        section_summary; all six flags;
                                        entities_discussed (entity_name, entity_type,
                                          definition_in_context, mention_count);
                                        speakers_in_section (position_summary, framing_used,
                                          stance_shift_within_session,
                                          stance_shift_description) [cached]

V7  multimodal argumentation       →  Gemini 2.5 Pro (same file_uri from V0) per speaker turn:
                                        verbatim validation; core_claim; stance_on_topic;
                                        evidence_provided; framing_used; tone; demeanor
                                        (inference_source: "multimodal_gemini");
                                        responds_to_segment_id (when speaker verbally references
                                          or directly rebuts a specific prior speaker's argument);
                                        citations (when speaker cites another's evidence) [cached]

V8  JSON assemble                  →  merge all step outputs → validate schema →
                                        write output/{video_id}.json

V9  DuckDB index                   →  flatten assembled JSON → five normalized tables;
                                        append-only per new video; enables cross-video SQL queries
                                        [relevant at multi-video scale; skip for single prototype]
```

**Key architectural notes:**
- `file_uri` from Gemini Files API (V0) is stored in `metadata.json` and read by V3 and V7 — one upload, used twice, never re-uploaded on re-runs as long as `metadata.json` exists.
- V1 (Whisper) output is the immutable source transcript for all downstream steps — equivalent to `master.md` in the PDF pipeline.
- All intermediates live at `processing/{video_id}/v{N}_output.json`.

---

## Multimodal Strategy

**Gemini 2.5 Pro** via a single video upload to the Files API (48-hour URI lifespan), used at two steps:

**V3 — Visual speaker identification:**
Gemini reads the video targeting: name placards, seating position, on-screen graphics (e.g., "John Smith — DTE Energy"), and verbal self-introductions. This is visual identification — reading what a human observer would read — not biometric facial recognition. Combined with pyannote voice clusters and roll-call text, this triangulates a stronger speaker fingerprint than audio alone.

**V7 — Argumentation extraction:**
For each speaker turn: segment timestamp range + Whisper verbatim text as grounding + surrounding section context. Gemini extracts `core_claim`, `stance_on_topic`, `evidence_provided`, `framing_used`, plus `tone` and `demeanor` as genuinely observed (sees and hears the speaker, not text-inferred). Also extracts `responds_to_segment_id` (when a speaker verbally references or directly rebuts a specific prior speaker's argument) and `citations` (when a speaker cites another's evidence by name).

**Note on visual identification:** Participants in public government meetings have no expectation of privacy. This analysis serves democratic accountability. Gemini reads publicly visible cues — not biometric templates.

---

## JSON Schema (Full)

```json
{
  "video_metadata": {
    "source_id": "vid_yt_dQw4w9WgXcQ",
    "city_or_municipality": "Ann Arbor, MI",
    "governing_body": "Sustainability Commission",
    "body_description": "The Sustainability Commission was created by City Council in 2025, combining the Energy and Environmental Commissions...",
    "attendance": ["Jane Doe", "John Smith"],
    "video_title": "Regular Session — October 12, 2025",
    "published_date": "2025-10-13",
    "extracted_date": "2026-05-06",
    "gemini_file_uri": "files/abc123xyz",
    "meeting_summary": "Primary focus on SEU feasibility and Q3 budget reviews.",
    "youtube_chapters": [
      "00:00 Call to Order",
      "00:15:30 SEU Proposal",
      "01:10:45 Budget Review"
    ]
  },

  "meeting_sections": [
    {
      "section_id": "sec_a3f9b2c1",
      "section_topic": "Sustainable Energy Utility (SEU) Proposal",
      "start_timestamp": "00:15:30",
      "end_timestamp": "01:10:45",
      "section_summary": "Two-sentence summary of section content and outcome.",

      "funding_discussed": null,
      "barriers_named": "State preemption law cited as primary barrier to cross-property-line power distribution.",
      "coalition_named": null,
      "legislation_named": "State Preemption Law 204 named as blocking mechanism.",
      "agreement_reached": null,
      "support_opposition_reasons_stated": "DTE cited grid reliability and cost; commission chair cited SEU speed advantage over full municipalization.",

      "speakers_in_section": [
        {
          "speaker_id": "Jane_Doe_Comm",
          "constituency_group": "city_official",
          "constituency_group_notes": null,
          "inferred_role": "Commission Chair",
          "position_summary": "Argues SEU is the fastest viable path to decarbonization.",
          "framing_used": "Speed and pragmatism over ideological purity.",
          "stance_shift_within_session": false,
          "stance_shift_description": null
        },
        {
          "speaker_id": "John_Smith_DTE",
          "constituency_group": "utility_representative",
          "constituency_group_notes": null,
          "inferred_role": "Utility Lobbyist",
          "position_summary": "Opposes SEU citing reliability risks and taxpayer burden.",
          "framing_used": "Grid reliability and fiscal responsibility.",
          "stance_shift_within_session": false,
          "stance_shift_description": null
        }
      ],

      "entities_discussed": [
        {
          "entity_name": "Sustainable Energy Utility (SEU)",
          "entity_type": "Program/Policy",
          "definition_in_context": "A supplementary municipal utility focused on solar microgrids, distinct from full municipalization.",
          "mention_count": 14
        },
        {
          "entity_name": "State Preemption Law 204",
          "entity_type": "Administrative Barrier",
          "definition_in_context": "State law restricting how municipalities can distribute generated power across property lines.",
          "mention_count": 4
        }
      ],

      "segment_breakdown": [
        {
          "segment_id": "seg_7e2d1a9c",
          "segment_type": "primary",
          "speaker_id": "Jane_Doe_Comm",
          "constituency_group": "city_official",
          "start_timestamp": "00:18:10",
          "end_timestamp": "00:19:45",
          "speaking_duration_seconds": 95,
          "verbatim_text": "If we wait for full municipalization, we'll be waiting a decade. The SEU allows us to start building microgrids tomorrow, funded entirely by municipal green bonds, bypassing the state's restriction on crossing property lines.",
          "interjections": [
            {
              "speaker_id": "John_Smith_DTE",
              "text": "That's not accurate.",
              "timestamp": "00:18:52"
            }
          ],
          "audio_visual_context": {
            "tone": "Urgent, Persuasive",
            "demeanor": "Direct eye contact, gesturing with hands",
            "inference_source": "multimodal_gemini"
          },
          "argumentation": {
            "core_claim": "SEU is the fastest path to decarbonization because it avoids state-level legal battles.",
            "stance_on_topic": "Support",
            "evidence_provided": "Timeline comparison between SEU deployment and full municipalization legal timelines.",
            "framing_used": "Speed and pragmatism — SEU as the pragmatic alternative to a decade-long legal fight."
          },
          "responds_to_segment_id": null,
          "citations": []
        },
        {
          "segment_id": "seg_f1c3a80e",
          "segment_type": "primary",
          "speaker_id": "John_Smith_DTE",
          "constituency_group": "utility_representative",
          "start_timestamp": "00:19:50",
          "end_timestamp": "00:21:10",
          "speaking_duration_seconds": 80,
          "verbatim_text": "We urge the commission to reconsider. Duplicating the grid will cost taxpayers millions and introduce severe reliability issues during winter peak hours.",
          "interjections": [],
          "audio_visual_context": {
            "tone": "Cautious, Warning",
            "demeanor": "Reading from prepared notes, minimal eye contact",
            "inference_source": "multimodal_gemini"
          },
          "argumentation": {
            "core_claim": "SEU will be too expensive and threatens grid reliability.",
            "stance_on_topic": "Oppose",
            "evidence_provided": "Claims regarding taxpayer burden and winter peak stress; no specific data cited.",
            "framing_used": "Fiscal responsibility and grid reliability as civic obligations."
          },
          "responds_to_segment_id": "seg_7e2d1a9c",
          "citations": []
        }
      ]
    }
  ]
}
```

---

## Stable ID Generation

IDs are deterministic — re-running the pipeline on the same video produces identical IDs:

```python
import hashlib

def make_section_id(video_id: str, start_sec: float) -> str:
    key = f"{video_id}_{round(start_sec, -1)}"
    return "sec_" + hashlib.sha256(key.encode()).hexdigest()[:8]

def make_segment_id(video_id: str, speaker_id: str, start_sec: float) -> str:
    key = f"{video_id}_{speaker_id}_{round(start_sec, -1)}"
    return "seg_" + hashlib.sha256(key.encode()).hexdigest()[:8]
```

Timestamps are rounded to the nearest 10 seconds before hashing, absorbing minor Whisper jitter without changing identity.

---

## V9: DuckDB Query Layer

Five normalized tables populated by flattening assembled JSON files. JSON files remain the source of truth; DuckDB is a read index. Only relevant at multi-video scale.

| Table | Key fields |
|---|---|
| `videos` | video_id, governing_body, published_date, meeting_summary |
| `sections` | section_id, video_id, section_topic, timestamps, all six flags |
| `speakers_in_sections` | section_id, video_id, speaker_id, constituency_group, framing_used, stance_shift_within_session |
| `entities_in_sections` | section_id, video_id, entity_name, entity_type, definition_in_context, mention_count |
| `segments` | segment_id, section_id, video_id, speaker_id, constituency_group, timestamps, speaking_duration_seconds, verbatim_text, stance_on_topic, core_claim, evidence_provided, framing_used, tone, demeanor, responds_to_segment_id |

**Example queries:**

```sql
-- Speaker timeline: all times Speaker X spoke, with stance and claim
SELECT v.published_date, s.section_topic, seg.start_timestamp,
       seg.verbatim_text, seg.stance_on_topic, seg.core_claim
FROM segments seg
JOIN sections s ON seg.section_id = s.section_id
JOIN videos v ON s.video_id = v.video_id
WHERE seg.speaker_id = 'John_Smith_DTE'
ORDER BY v.published_date, seg.start_timestamp;

-- Definitional drift: how a topic's definition evolved across meetings
SELECT v.published_date, e.definition_in_context, e.mention_count
FROM entities_in_sections e
JOIN videos v ON e.video_id = v.video_id
WHERE e.entity_name LIKE '%Sustainable Energy Utility%'
ORDER BY v.published_date;

-- Representation: speaking time by constituency group
SELECT seg.constituency_group,
       COUNT(*) as turn_count,
       SUM(seg.speaking_duration_seconds) as total_seconds
FROM segments seg
JOIN videos v ON seg.video_id = v.video_id
WHERE v.governing_body = 'Sustainability Commission'
GROUP BY seg.constituency_group
ORDER BY total_seconds DESC;

-- Influence: who responds to community members, and with what stance
SELECT responding.speaker_id, responding.constituency_group,
       responding.stance_on_topic, original.speaker_id as responded_to,
       v.published_date
FROM segments responding
JOIN segments original ON responding.responds_to_segment_id = original.segment_id
JOIN videos v ON responding.video_id = v.video_id
WHERE original.constituency_group = 'community_member';
```

---

## Analytical Coverage Map

| Goal | Analysis Type | Fields That Enable It |
|---|---|---|
| Process | How obstacles were navigated | `barriers_named`, `agreement_reached`, `responds_to_segment_id`, segment ordering |
| Representation | Speaking time by group | `constituency_group`, `speaking_duration_seconds` |
| Representation | Who is included | `speakers_in_section.speaker_id`, `attendance` |
| Framing | Framing evolution over time | `framing_used` cross-video via DuckDB |
| Framing | Emergent framing taxonomy | Phase 2 cluster analysis of `framing_used` text |
| Deliberation | Coalition members / detractors | `stance_on_topic`, `coalition_named`, `core_claim` |
| Deliberation | How consensus formed | `agreement_reached`, `stance_shift_within_session` |
| Deliberation | Who influenced whom | `responds_to_segment_id`, `citations` |
| Timing/Environment | Regulatory/political signals | `legislation_named`, `barriers_named` |
| Entities | Definitional drift | `definition_in_context` cross-video |
| Entities | Topic chains | `entity_name` + `published_date` cross-video |
| Entities | Frequency / salience | `mention_count` cross-video |
| Speakers | Opinion shifts (cross-video) | `stance_on_topic` per speaker per entity over time |
| Speakers | Intra-meeting conversion | `stance_shift_within_session`, `stance_shift_description` |

---

## Key Deferred Decisions

- **Canonical entity alignment with PDF pipeline**: Entity names in video JSON are extracted from context alone during prototype. When braiding the two pipelines into a shared knowledge graph, entity resolution will require a dedicated migration plan and team coordination.
- **Graph integration**: JSON → Neo4j ingestion path undefined. Defer until JSON schema is validated across multiple real videos.
- **`framing_category` taxonomy**: Deferred to Phase 2 cluster analysis of accumulated `framing_used` data.
- **Auto-approve thresholds**: All speaker resolution items require human review for now.
- **Parallelism**: V6 and V7 are natural candidates for parallel per-section execution at scale.
- **DuckDB indexing (V9)**: Only relevant at multi-video scale; skip for single prototype.

---

## Prototype Success Criteria

A successful prototype produces a valid, fully-populated JSON file for one Ann Arbor Sustainability Commission video:

- All `video_metadata` fields populated, including `body_description` sourced from body registry
- At least 3 meeting sections with summaries and all six flags resolved (null or sentence)
- Speaker IDs resolved for > 80% of segments; remainder documented as ReviewItems
- At least 10 segments with full argumentation (including `tone` and `demeanor` from multimodal pass)
- At least one `responds_to_segment_id` populated (explicit response chain)
- Stable IDs confirmed: pipeline re-run produces byte-identical `section_id` and `segment_id` values
- JSON validates against schema — no missing required fields
