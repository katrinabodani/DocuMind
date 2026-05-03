# DocuMind — Agentic OCR-to-Word System

An intelligent document conversion system that transforms scanned handwritten and printed
documents into editable Word files (.docx) using an agentic AI architecture.

Built as Phase 2 of the PPIT (Professional Practices in IT) final project at FAST-NUCES.

## Setup

### Prerequisites

- **Python 3.11+**
- **Tesseract OCR** — `brew install tesseract` (macOS), `apt install tesseract-ocr` (Ubuntu), or `winget install tesseract-ocr.tesseract` (Windows)
- **Pandoc** — `brew install pandoc` (macOS), `apt install pandoc` (Ubuntu), or `winget install pandoc` (Windows or `winget install pandoc` (Windows)
- **OpenAI API key** — for GPT-4o vision-based document analysis

### Installation

```bash
cd "Project Implementation"
python -m venv venv
source venv/bin/activate        # macOS/Linux
pip install -r requirements.txt
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

### Running

```bash
source venv/bin/activate
python run.py
```

The server starts at `http://localhost:8000` and opens the browser automatically.

## Architecture

See [DESIGN_NOTES.md](DESIGN_NOTES.md) for detailed design decisions.

```
Image → Perceive → Interpret → Decide → Act → Reflect → Learn
                                  ↑                |
                                  └── retry (max 2)┘
```

**One orchestrator agent** with a six-step reasoning loop:

| Step | What it does | Code |
|------|-------------|------|
| **Perceive** | Load image, run Tesseract for confidence baseline | `agent.py` |
| **Interpret** | GPT-4o vision classifies document type, detects equations/diagrams | `intelligence.py` |
| **Decide** | Check memory for similar docs, generate preprocessing plan | `agent.py` + `memory.py` |
| **Act** | Preprocess image, run OCR, GPT-4o produces Markdown with LaTeX | `tools.py` + `intelligence.py` |
| **Reflect** | Score confidence, retry with adjusted plan if below threshold | `agent.py` |
| **Learn** | Record features + plan + score to memory for future recall | `memory.py` |

**Four pillars:**
- **Tools** — `tools.py`: image preprocessing (OpenCV), OCR (Tesseract), MD-to-docx (pandoc)
- **Intelligence** — `intelligence.py`: GPT-4o vision for analysis and Markdown transcription
- **Memory** — `memory.py`: JSON-backed recall of document types and successful plans
- **Safety** — audit log (JSONL per run), confidence gates, human-in-the-loop editing

### Module Structure

```
backend/
  main.py          — FastAPI app, API routes, SSE streaming
  agent.py         — Agent loop (6 steps, retry logic, audit logging)
  tools.py         — Preprocessing, OCR, Markdown-to-docx
  intelligence.py  — OpenAI GPT-4o vision calls
  memory.py        — JSON-backed agent memory
  baseline.py      — Phase 1 static pipeline (for comparison)
frontend/
  index.html       — Single-page app (Tailwind + KaTeX + marked.js)
```

## Data Handling Policy

This application processes document images that may contain sensitive information.

**What is sent externally:**
- When using full mode, the uploaded image is sent to OpenAI's GPT-4o API for analysis
  and transcription. OpenAI's data usage policies apply.
- A first-run consent dialog informs the user before any data is sent.

**What is stored locally:**
- **Memory** stores only image hashes and document features (type, difficulty, plan used,
  success score). Raw images and extracted text are never stored in memory.
- **Audit logs** (JSONL files in `data/logs/`) record agent reasoning steps for
  explainability. They contain step metadata and reasoning text, not raw document content.
- **Uploaded images** are deleted from the temporary upload directory on server shutdown.
- **Output files** (.md and .docx) persist only in `data/outputs/` until the user
  downloads them.

**Local-only mode:**
- When enabled, no data is sent to any external API. Processing uses Tesseract OCR only.
- Quality is reduced for handwritten documents (Tesseract is designed for printed text).
- The reasoning panel explicitly indicates when local-only mode is active.

## Known Limitations

- **Handwritten OCR accuracy** — Handwritten text, especially cursive or dense notes, is
  inherently difficult for OCR. The agent recognises this difficulty and flags low-confidence
  regions for human review rather than producing confident but wrong output.
- **Diagrams and drawings** — Cannot be converted to text. The agent identifies diagrams
  and inserts descriptive placeholders in the Markdown.
- **Single-page only** — The system processes one image at a time. Multi-page document
  support is not implemented.
- **Equation rendering** — LaTeX equations in Markdown convert to native Word equations
  (OMML) via pandoc. Complex or unusual notation may not render perfectly in Word.

## Ethical Design Decisions

This system sends user document images to a third-party API (OpenAI) for intelligent
processing. We addressed this with three concrete mechanisms:

1. **Informed consent** — A first-run dialog explains what data is sent and where, before
   any processing occurs. Users can opt for local-only mode at any time.
2. **Local-only mode** — A toggle that disables all external API calls. Processing falls
   back to Tesseract OCR. Quality degrades, but no data leaves the machine.
3. **Data minimisation** — Memory stores image hashes and features only, never raw images
   or extracted text. Uploaded images are deleted on shutdown.

This aligns with ACM Code of Ethics principle 1.6 (respect privacy) — we made a best-effort
trade-off between functionality (GPT-4o produces significantly better results) and privacy
(users can opt out), with transparent disclosure of the trade-off.
