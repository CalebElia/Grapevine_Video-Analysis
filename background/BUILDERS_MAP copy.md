# Grapevine: Builder's Map
*Internal working document — Last updated: April 2026*

---

## The Problem in One Paragraph

Policy implementation is where good ideas go to stall. Hundreds of cities are attempting to decarbonize their energy systems, housing stock, and transit — but each is largely starting from scratch. The knowledge of what worked, why it worked, and how to replicate it in a different political and institutional environment exists, but it's fragmented across PDFs, council proceedings, grant reports, and practitioner memory. No one has structured it. Grapevine does.

---

## Architecture Overview: Six Product Layers

Grapevine is a stack of six compounding layers. Each layer creates the substrate that makes the next one possible. The layers do not replace each other — they accumulate.

```
Layer 6 │ Cross-Jurisdiction Intelligence Platform
Layer 5 │ City-Level Agentic Research Engine
Layer 4 │ Living Knowledge Graph (multi-source, temporal)
Layer 3 │ City Knowledge Graph (structured, queryable)
Layer 2 │ AI Transformation + Extraction Pipeline
Layer 1 │ Raw Data Collection
```

The current build is deep into Layers 2–4, with Layer 5 partially implemented. Layers 5 and 6 are the product destination.

---

## Layer 1: Raw Data Collection

**What it is:** Acquisition of source documents for a given jurisdiction. Currently: PDF documents. Eventually: council meeting transcripts, regulatory filings, grant databases, news feeds, public comment records.

**Current state — Built:**
- Manual PDF acquisition for Ann Arbor's A²ZERO Climate Action Plan (2020) and Annual Progress Reports 2021–2022
- File naming convention and `processing/{doc_name}/` directory structure established
- Source PDFs staged in `source_pdfs/`

**What this layer does not yet do:**
- Automated discovery or download of new documents
- Ingestion of non-PDF sources (transcripts, web content, structured databases)

**Future (Scout Agent):** A background agent that monitors city RSS feeds, local news, and state legislative portals. On detecting a new relevant document — a council-approved program, a new annual report, a regulatory ruling — it downloads the file and drops it into Step 0 of the ingestion pipeline automatically.

**Dependency note:** Layer 1 is currently the only layer that requires human intervention for each new document. Until the Scout Agent is built, scaling to new cities means manual acquisition.

---

## Layer 2: AI-Powered Transformation Pipeline

**What it is:** The ETL pipeline that converts raw, unstructured source documents into clean, structured, graph-ready data. Data quality decisions here have the highest downstream consequence.

**Current state — Built (8-step pipeline):**

| Step | Script | Function |
|------|--------|----------|
| 0 | `0_extract_document_node.py` | Document metadata extraction, TOC parsing |
| 1 | `1_ingest.py` | PDF → Markdown via Docling; `master.md` (immutable) |
| 2 | `2_enrich_images.py` | VLM image classification; DATA vs. JUNK |
| 3 | `3_llm_healer.py` | 6-rule LLM pass: header hierarchy, caption merging, provenance tagging, bullet cleanup |
| 4 | `4_summarize_document.py` | Structured document summary; strict extraction only |
| 5 | `5_chunk_and_ingest.py` | Section-aware chunking (1024 tokens, 150 overlap); Gemini embeddings; Neo4j write |
| 6 | `6_generate_ontology.py` | Generative ontology from full document (CAP only; needs parameterization) |
| 7 | `7_entity_extraction.py` | Per-chunk entity extraction with canonical grounding (CAP) |
| 8 | `8_progress_extraction.py` | Progress-specific extraction for annual reports; three-tier entity policy |

**Key design decisions:**

*Canonical grounding.* Steps 7 and 8 inject exact canonical entity names (all 44 Actions, 7 Strategies, 10 Benefits) into every LLM prompt. Without this, the LLM creates hundreds of name variants that fragment the graph.

*Three-tier entity policy.* Fixed (Strategy, Action, Benefit — defined once in the CAP), Growing (Organization, Program, FundingSource, etc. — expand with each document), Always-New (ProgressUpdate — fresh per document). This keeps the graph coherent as it grows across years and cities.

*Immutable source preservation.* `master.md` is written once by Step 1 and never overwritten. All downstream steps derive from it.

**Current gaps:**
- Step 6 hardcoded to Ann Arbor — new cities need `CityConfig` parameterization
- No automatic document-type detection (CAP vs. annual report vs. transcript)
- No quality gate between steps (`qa_reviewer.py` on roadmap)

---

## Layer 3: City Knowledge Graph

**What it is:** The structured, queryable representation of a city's climate action landscape. A Neo4j graph where entities are nodes, typed relationships are edges, and every fact traces to its source document and page.

**Current state — Built:**

**Schema (11 node types):**
`Strategy`, `Action`, `Organization`, `Program`, `FundingSource`, `Benefit`, `Sector`, `Concept`, `Location`, `GoverningDocument`, `ProposedIdea`

**Key relationship types:**
```
(Action)-[:ADVANCES]->(Strategy)
(Program)-[:ENACTS]->(Action)
(Organization)-[:LEADS]->(Action or Program)
(Organization)-[:PART_OF]->(Organization)
(Action or Program)-[:FUNDED_BY]->(FundingSource)
(ProgressUpdate)-[:REPORTED_IN]->(Document)
(Chunk)-[:MENTIONS]->(Entity)
(Chunk)-[:BELONGS_TO]->(Section)
```

**What the schema captures well:**
- Structural anatomy of a climate action plan (who leads what, which programs implement which actions, which strategies everything feeds)
- Temporal provenance (`Chunk.document_year`, `ProgressUpdate.document_year`)
- Institutional hierarchy (`PART_OF`, `OVERSEES`)
- Program lifecycle (`EMERGED_FROM` when a Program institutionalizes into an Organization)

**Critical schema gap (identified by Opus review):**
The current schema is a *state description* — it captures that entities exist and that they relate, not *why* things happened or *how* relationships formed.

Missing:
- **`Event` node** — a city council vote, regulatory ruling, grant award, program launch: the atomic units of causal chains
- **`Barrier` node** — when an Action is blocked (e.g., CCA blocked by MPSC regulations, causing SEU to emerge as an alternative), the blocking mechanism is not captured
- **Temporal properties on edges** — `FUNDED_BY` has no `amount_usd` or `fiscal_year`; `LEADS` has no `since_year`

*Adding `Event` and `Barrier` node types to the ontology before processing additional cities is near-zero cost now and significant migration cost retroactively.*

**GraphRAG query interface (`query_graphrag.py`):**
Embed query → vector search top-5 chunks → one-hop graph traversal → Gemini Flash synthesis. Retrieval similarity 0.867–0.881. Functional for single-city QA; not yet a comparative intelligence engine.

**Planned retrieval architecture (4-layer stack — build in order):**
1. **Layer 3 — Parent-child context injection** *(do first)*: inject `parent_strategy` property onto Chunk nodes so generation model sees structural location. Pure Cypher + repair script.
2. **Layer 1 — Hybrid dense+sparse retrieval**: run vector search AND BM25 in parallel, combine with Reciprocal Rank Fusion. Critical when scaling to multiple cities — proper nouns like "Sustainable Energy Utility" that vector search handles poorly become BM25 exact matches.
3. **Layer 4 — Cross-encoder re-ranking**: rerank top-20/30 candidates before generation. Corrects bi-encoder relevance misjudgments. Add when query volume warrants latency cost.
4. **Layer 2 — Graph expansion** *(already built)*: `[:MENTIONS]` traversal → entity neighborhoods. The strongest structural differentiator over pure text RAG.

Each layer addresses a different failure mode. Compounding — hybrid + graph + re-ranking is dramatically better than any single approach. The right order is 3 → 1 → 4.

---

## Layer 4: Living Knowledge Graph

**What it is:** The multi-document operation mode of Layer 3. The same city graph, designed to grow continuously across documents and time.

**Current state — Built:**

*Global MERGE keys.* Entity nodes use `{name}` as the MERGE key (not `{name, document_name}`). When the 2022 Annual Report mentions "Solarize Ann Arbor," it finds and enriches the same node the 2021 report referenced — no duplicate. The node's neighborhood grows with each document.

*Alias system.* Every human-approved entity resolution writes an `aliases` property to the canonical node. Future document processing recognizes "SEU" as "Sustainable Energy Utility" automatically. Compounding quality improvement — the graph gets smarter with every resolved review item.

*Temporal provenance.* `Chunk.document_year` and `ProgressUpdate.document_year` enable fast temporal queries without traversal.

**Human-in-the-loop review system:**
- Step 8 writes ambiguous extractions as `ReviewItem` nodes instead of guessing
- `review_ui.py` (Streamlit) presents each item with source text, possible match, action buttons
- Human approves, rejects, relabels, or aliases
- Every decision permanently enriches the graph

**Current status:**
- Review queue: 118 items, 110 enriched with Judge reasoning
- 2023, 2024, 2025 Annual Reports not yet processed
- `librarian_compile.py` not yet run (LibrarianDecision memory not yet populated)

---

## Layer 5: City-Level Agentic Research Engine

**What it is:** AI agents operating on top of the knowledge graph to perform tasks that require reasoning, not just retrieval. This is what transforms the graph from a structured archive into an active intelligence system.

**Current state — Partially built (Phase 2):**

### Librarian Agent (`librarian_agent.py`)
Runs after every pipeline ingestion. Executes 9 structural audits — finding isolated entities, name variants, schema violations, null properties, abbreviation candidates. Writes `ReviewItem` nodes for human review. Deterministic, no API calls, fast.

### Judge Agent (`judge_agent.py`)
The reasoning layer above the Librarian. For structurally ambiguous findings, assembles a 5-part context bundle:
1. The ReviewItem (type, entity name, label, reason, possible_match)
2. All source chunks mentioning the entity, ordered by `document_year`
3. DomainSummary for the entity or its most-related Strategy (if exists)
4. Top-3 similar past LibrarianDecisions retrieved by vector similarity
5. Tiered web search results (government/edu/org sources)

Calls Gemini 2.5 Pro. Writes `judge_reasoning`, `judge_confidence`, and `judge_suggested_resolution` to the ReviewItem before it surfaces to the human. Human task shifts from "investigate and decide" to "verify and approve or override."

*Tiered web search:* Tier 1 = `site:.gov OR site:.edu OR site:.org`; Tier 2 = general news with social media blacklist. Assignment is per finding type.

### Cartographer (`cartographer.py`)
Generates `DomainSummary` nodes — rich narrative profiles of entities synthesized from full graph traversal and all source chunks. Two modes: auto (all 7 Strategies after each ingestion) and on-demand (any entity, triggerable from review UI). Freshness-gated via `document_coverage`. Uses refine-pattern regeneration: when stale, old summary is preserved and model updates rather than rewrites from scratch.

### Compiler (`librarian_compile.py`)
Converts resolved ReviewItems into `LibrarianDecision` nodes with embeddings. The Judge's long-term memory. Override detection flag (`human_override: true`) is the feedback signal that teaches the Judge where its reasoning is miscalibrated.

**What Layer 5 does not yet do:**
- Causal reconstruction ("why did X succeed?") — requires `Event` and `Barrier` nodes
- Query interface integration with DomainSummaries and multi-hop traversal
- Auto-approve thresholds — all items still require human review
- `purgatory` and `resolution_candidate` item types bypass the Judge (should be fixed — these are among the most ambiguous items)

**Future (Pattern Agent):** Reads resolved ReviewItems and LibrarianDecision nodes, detects repeated decision patterns, generates structured suggestions: ontology amendments, blocklist additions, prompt rule changes.

---

## Layer 6: Cross-Jurisdiction Intelligence Platform

**What it is:** The layer that fulfills the core Grapevine thesis. Connects city-bounded knowledge graphs through a Research Agent capable of cross-case analysis, pattern transfer, and jurisdiction-specific blueprint generation.

**Current state — Not yet built.**

**Architecture intent — federated, not monolithic:**
Each city has its own knowledge graph, maintained independently. A cross-city Research Agent connects to multiple city graphs and queries across them. This model scales horizontally and avoids requiring migration of existing graphs as new cities onboard.

**The Research Agent needs three core capabilities:**
1. Connect to N city graph databases (separate instances or tenant namespaces)
2. Execute structural similarity queries across graphs using DomainSummary embedding similarity — "find Programs in City B analogous to Solarize Ann Arbor in City A"
3. Generate jurisdiction-specific implementation guidance given a target city's profile (population, political composition, institutional capacity, existing programs)

**Minimum viable cross-city prototype (two cities + one Research Agent + three demo queries):**
1. *Structural comparison* — "Compare electrification strategy implementation in City A and City B" (tests schema compatibility)
2. *Pattern transfer* — "Does City B have any programs that emerged as alternatives to blocked actions, like SEU in Ann Arbor?" (tests Barrier + ALTERNATIVE_TO pattern detection)
3. *Blueprint generation* — "Generate an implementation checklist for a city of 120,000 that wants to replicate Ann Arbor's EV charging expansion" (tests whether the graph contains enough implementation detail for actionable guidance)

**The downstream user experience:**
A sustainability director in a mid-size city describes their context (size, political environment, existing programs, target sector) and receives: ranked implementation models from comparable cities, a translated action checklist calibrated to their institutional constraints, identified stakeholder coalitions that worked elsewhere, and a map of the barriers they are likely to encounter. This is still several build cycles away, but every architectural decision in Layers 1–5 is either enabling or constraining it.

**MCP consideration:** Each city graph could expose an MCP server interface (`search_entities`, `get_entity_profile`, `query_progress`, `find_similar_entities`). The Research Agent connects to multiple city MCP servers. This cleanly separates the city-level data layer from the cross-city intelligence layer without requiring all graphs in a single Neo4j instance.

---

## Key Dependencies and Sequencing

```
Layer 6 (Cross-City)
   └─ requires: CityConfig abstraction, 2+ city graphs, Research Agent, Event/Barrier nodes
         └─ requires: Layer 5 complete + validated, minimum viable shared schema

Layer 5 (City Agentic)
   └─ requires: Layer 4 stable, LibrarianDecision memory populated, Event/Barrier for causal work
         └─ current blocker: review queue not fully cleared; librarian_compile.py not yet run

Layer 4 (Living Graph)
   └─ requires: review queue cleared per document, alias system maintained
         └─ current blocker: 2023/2024/2025 annual reports not yet processed

Layer 3 (City Graph)
   └─ requires: Layer 2 complete for each document
         └─ current gap: Event, Barrier, temporal edge properties not in schema

Layer 2 (Pipeline)
   └─ requires: Layer 1 (source PDFs), CityConfig before second city
         └─ current gap: Step 6 hardcoded to Ann Arbor; no quality gate between steps

Layer 1 (Data Collection)
   └─ current gap: manual acquisition only; Scout Agent is future
```

**The single most critical near-term dependency:** `CityConfig` abstraction. Before processing a second city, define a configuration object (`city_name`, `ontology_path`, `neo4j_uri`, `canonical_entities_path`, `document_structural_markers`) threaded through Steps 0–8 and the agentic layer. One day of refactoring now; weeks of retroactive migration later.

---

## Core Architectural Principle: Two-Memory System

Grapevine's intelligence architecture is built on two complementary memory systems that serve fundamentally different cognitive functions. Understanding this distinction is essential for every design decision in Layers 3–6.

### Memory Type 1: The Knowledge Graph — Episodic Memory

**What it stores:** The *what*. Every fact, relationship, and event traceable to a specific chunk, page, and source document. Full provenance, full fidelity, no summarization.

**Designed for:** Queries that need to be trusted. "Show me every organization that led an electrification action, with the document and page that says so." "What funding sources supported Strategy 3 programs between 2021 and 2023?" The graph is the ground truth layer — it never summarizes, it indexes.

**Degrades when:** A document says otherwise. Graph facts are updated by new ingestion, not by reasoning.

**Gives users:** The receipts. Traceable answers that a policymaker can cite.

### Memory Type 2: The LLM Wiki (MD files) — Semantic Memory

**What it stores:** The *why* and *how*. Accumulated judgment, distilled patterns, domain rules extracted from human review decisions and cross-city experience. Lossy by design — provenance is session-level, not line-level.

**Designed for:** Loading accumulated wisdom into an LLM's reasoning context before it acts. Not queried like a database — loaded as context at initialization. The wiki tells the agent *what patterns mean* and *how to reason about similar cases*, not just what happened.

**Files in this system:**
- `REVIEW_WISDOM.md` — curation rules distilled from human review decisions
- `BUILDERS_MAP.md` — architectural principles and layer design (this file)
- `CLAUDE.md` — operational pipeline instructions and known decisions
- Future: `CITY_PROFILES.md` — city-specific institutional knowledge loaded when reasoning about a specific jurisdiction

**Degrades when:** A human decides a pattern no longer holds. Updated by `wisdom_distiller.py` proposals + human approval, then committed to git.

**Gives users:** The explanation. Intelligible reasoning a policymaker can follow.

### Why They Must Be Separate

These are not competing systems — they answer different questions and degrade at different rates. Keeping them separate is an architectural constraint, not a preference.

```
Knowledge Graph (Neo4j)     →  episodic memory   what happened, where, when, proven
LLM Wiki (MD files)         →  semantic memory   what we've learned, what it means, how to act
```

A policy analyst has case files (episodic) and accumulated professional judgment (semantic). The case files are the evidence base. The judgment is what makes them effective. Grapevine externalizes both into machine-readable, versioned, queryable systems.

### The Strategic Implication

As the LLM Wiki accumulates across cities, it stops being Ann Arbor-specific and starts being *domain knowledge about how climate policy implementation works*. At that point `REVIEW_WISDOM.md` and its companion files become something genuinely novel — a structured, versioned, machine-readable distillation of cross-jurisdictional implementation intelligence. That is not just an agentic memory system. That is the core IP of the platform.

The graph gives you the receipts. The wiki gives you the wisdom. Together they make the Research Agent credible to a policymaker facing a real decision: they can ask "why do you recommend this?" and get a traceable answer from the graph *and* an intelligible answer from the wiki.

---

## Build Status Tracker

*Update this table at each architectural milestone.*

| Component | Status | Layer |
|-----------|--------|-------|
| 8-step ingestion pipeline (CAP + annual reports) | ✅ Complete | 2 |
| Ann Arbor knowledge graph (CAP + 2021–2022 reports) | ✅ Complete | 3 |
| Multi-document MERGE architecture + alias system | ✅ Complete | 4 |
| Human-in-the-loop review UI | ✅ Complete | 4 |
| Librarian Agent (9 structural audits) | ✅ Complete | 5 |
| Judge Agent (contextual reasoning + web search) | ✅ Complete | 5 |
| Cartographer (DomainSummary generation + freshness gating) | ✅ Complete | 5 |
| Compiler (LibrarianDecision memory) | 🔄 Built; not yet run | 5 |
| Review queue cleared (Ann Arbor) | 🔄 In progress | 4 |
| Section node wiring for 2021–2022 annual reports | ✅ Complete (`repair_section_wiring.py`) | 3–4 |
| `REVIEW_WISDOM.md` (distilled curation rules) | ✅ Seeded; in active use | 5 |
| 2023–2025 Annual Report ingestion | ⬜ Not started | 4 |
| `Event` + `Barrier` node types | ⬜ Not started | 3 |
| `CityConfig` abstraction | ⬜ Not started | 2 |
| Retrieval Layer 3: parent-child context injection | ⬜ Not started — do first | 3 |
| Retrieval Layer 1: hybrid dense+sparse (BM25 + RRF) | ⬜ Not started — at multi-city scale | 3 |
| Retrieval Layer 4: cross-encoder re-ranking | ⬜ Not started — when query volume warrants | 3 |
| Conversational review UI + session logging | ⬜ Not started — high priority | 4–5 |
| `wisdom_distiller.py` (pattern → rule proposals) | ⬜ Not started | 5 |
| Auto-approve threshold system | ⬜ Not started | 5 |
| `qa_reviewer.py` (pipeline quality gate) | ⬜ Not started | 2 |
| Scout Agent (automated document ingestion) | ⬜ Not started | 1 |
| Pattern Agent (self-improving pipeline) | ⬜ Not started | 5 |
| Second city graph | ⬜ Not started | 3–4 |
| Research Agent (cross-city) | ⬜ Not started | 6 |
| Policy blueprint generation interface | ⬜ Not started | 6 |

---

## Realistic Time Horizons

| Horizon | Target State |
|---------|-------------|
| **Now (April 2026)** | Ann Arbor Phase 2 backend complete; review queue ~90% enriched; pipeline validated for 2 documents |
| **Near-term (1–2 months)** | Review queue cleared; LibrarianDecision memory populated; Ann Arbor 2023–2025 Annual Reports ingested; `CityConfig` abstraction added; `Event`/`Barrier` nodes added to ontology |
| **Medium-term (3–6 months)** | Second city fully processed (end-to-end pipeline + agentic layer); minimum viable Research Agent with cross-city DomainSummary similarity queries; auto-approve thresholds tuned from empirical data |
| **12 months** | 4–6 city graphs; Research Agent capable of 3 demonstration query types; early blueprint generation for simple cases; Scout Agent for at least one city |
| **Full vision** | N-city federated platform; guided policy advisor interface for local government staff; automated ingestion requiring minimal human curation after first-city onboarding |

The rate-limiting factor throughout is **human review throughput**. The Judge Agent's primary purpose is to reduce review burden per item. The auto-approve threshold (Judge confidence high + matching precedents + non-destructive resolution) is the mechanism that makes scaling beyond 5 cities feasible without proportional increase in human labor.

---

*To update this document: edit the Build Status Tracker and Time Horizons table after each architectural milestone. Add new entries to the layer sections when significant design decisions change. Do not update for minor bug fixes — only for decisions that change how a layer works or what it can do.*
