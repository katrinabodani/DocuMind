# Design Decisions — Agentic OCR-to-Word System

Decisions made before any code was written. Each evaluated against: time-to-demo,
code volume, slide-defensibility, demo robustness, team comprehension, visual quality.

## D1. Memory Storage — JSON file

**Choice:** Plain JSON file (`data/memory.json`), not SQLite.

**Why:** ~50-200 entries, single user, single process. JSON is human-readable (open it
in the demo to show "here's what the agent learned"), maps to slide 27's dictionary
mental model, zero dependencies, 20 minutes to implement. Interface is
`recall_similar()` / `record()` — backend is swappable.

**Rejected:** SQLite (overengineered, adds schema management for no benefit), shelve
(binary format, can't inspect), tinydb (unnecessary dependency).

## D2. File and Module Structure — 7 files

**Choice:** 6 backend modules + 1 frontend file.

```
backend/
  main.py          — FastAPI app, routes, SSE, serves frontend
  agent.py         — Agent loop (Perceive > Interpret > Decide > Act > Reflect > Learn)
  tools.py         — preprocess(), ocr(), markdown_to_docx()
  intelligence.py  — All OpenAI/GPT-4o calls
  memory.py        — recall_similar(), record(), JSON persistence
  baseline.py      — Phase 1 static pipeline (no intelligence)
frontend/
  index.html       — Single-page app (Tailwind + KaTeX + marked.js)
```

**Why:** Every file has a one-sentence purpose, pointable from a slide. Audit logging
is a behavior of the agent loop (not a separate module). Memory stays separate for
slide 27 traceability.

## D3. OCR Engine — Hybrid (Tesseract + GPT-4o vision)

**Choice:** Tesseract for quick confidence estimation + GPT-4o vision as primary engine.

**Why:** ALL sample images are handwritten. 3/7 are dense chemistry notes with
equations and diagrams. Tesseract alone will fail catastrophically on these. The hybrid
approach makes the agent *more agentic* — it Perceives with Tesseract (fast, free),
then Decides whether GPT-4o is needed based on confidence. For simple handwriting,
Tesseract may suffice. For chemistry notes, the agent correctly escalates. This is
demonstrably intelligent behavior for slides 20, 24, 25.

**Rejected:** Tesseract-only (will fail on dataset), EasyOCR (still poor on equations),
GPT-4o-only (no decision-making, just an API call).

## D4. Agent Loop — Six steps (kept)

**Choice:** Perceive > Interpret > Decide > Act > Reflect > Learn.

**Why:** Maps directly to slide 25 ("Observe > Interpret > Decide > Act > Learn") and
slide 23 ("Input > Processing > Decision > Action > Feedback"). Each step is a distinct
function with a real purpose: Perceive = load + metadata + Tesseract quick scan;
Interpret = classify document via GPT-4o analysis; Decide = generate plan; Act =
execute plan; Reflect = score + retry decision; Learn = persist to memory. Six visible
steps stream to the reasoning panel.

## D5. LLM Call Pattern — Two calls

**Choice:** (1) `analyze_image` returns structured JSON (doc_type, has_equations,
difficulty, regions). (2) `produce_markdown` returns full Markdown with LaTeX, with
uncertain regions annotated as `<!-- LOW_CONFIDENCE: ... -->`.

**Why:** Two calls = two visible reasoning-panel moments, half the failure surface of
three. Analysis informs the production prompt. Low-confidence classification happens
inline in the Markdown output rather than as a separate call.

**Rejected:** Three separate calls (too much latency/cost/failure), one combined call
(loses the analysis-then-produce narrative visible in the reasoning panel).

## D6. Audit Log — JSONL + SSE (kept)

**Choice:** One `.jsonl` file per run in `data/logs/`, streamed via Server-Sent Events.

**Why:** SSE is simpler than WebSockets (no handshake, auto-reconnect, native browser
EventSource API). JSONL gives persistent evidence files openable in the demo. Each
line = one agent step. Serves slide 32 (Safety Mechanisms: Logging, Explainability).

## D7. Long-term Memory — Keep

**Choice:** Keep long-term memory with a designed demo sequence.

**Why:** Memory is cheap (~50 lines). Demo sequence: (1) simple image → agent learns,
(2) similar simple image → agent recalls and reuses plan (visible speedup), (3) hard
chemistry image → no match, full analysis, (4) similar chemistry page → recalls and
adapts. Provides 2-3 visible "I learned" moments. Without it, the agent cannot
demonstrate learning — a gap in slides 24 and 27.

## D8. Two-Agent (Critic) — Skip (kept)

**Choice:** One orchestrator agent only, no Critic.

**Why:** The Reflect step IS the self-critique (scores output, decides retry). A separate
Critic adds cost, latency, a second agent to explain, and dilutes the "one
well-designed agent" narrative. Slide 32 is served by logging + human-in-the-loop +
reasoning panel, not by a second agent.

## D9. Local-only Mode — Tesseract-only fallback (kept)

**Choice:** Toggle skips all LLM calls, uses plain Tesseract output.

**Why:** Purpose is ethical (slide 30: user control, slide 15: data protection), not
functional. Reasoning panel says "Local-only mode — no data sent externally. Quality
may be reduced." The quality trade-off is honest and professionally mature. Ollama
would add 4GB download + new failure point for a feature that exists to make an
ethical point.

## D10. MD-to-docx — pypandoc (kept)

**Choice:** pypandoc wrapping system pandoc binary.

**Why:** Pandoc converts LaTeX to OMML (native Word equations), handles tables,
headings, all Markdown features. Alternative is rebuilding this in python-docx (~200
lines for worse output). Install is one line: `brew install pandoc`. Obviously correct.
