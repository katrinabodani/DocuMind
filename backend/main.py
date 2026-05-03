"""
Main FastAPI application.
Serves the API, SSE streaming, and the frontend on a single port.
"""

import os
import json
import shutil
import asyncio
import threading
import uuid
from pathlib import Path
from datetime import datetime

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.responses import StreamingResponse
from dotenv import load_dotenv

from backend import ethics

load_dotenv(Path(__file__).parent.parent / ".env")

app = FastAPI(title="Agentic OCR-to-Word", version="2.0")

BASE_DIR = Path(__file__).parent.parent
UPLOAD_DIR = BASE_DIR / "data" / "uploads"
OUTPUT_DIR = BASE_DIR / "data" / "outputs"
LOG_DIR = BASE_DIR / "data" / "logs"

for d in [UPLOAD_DIR, OUTPUT_DIR, LOG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Store active SSE queues per run
_sse_queues: dict[str, asyncio.Queue] = {}

# Active agent runs keyed by token — used by /api/agent/cancel for the STOP override.
_active_runs: dict[str, threading.Event] = {}


def _save_upload(file: UploadFile) -> str:
    """Save uploaded file and return its path."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = file.filename.replace(" ", "_") if file.filename else "image.jpg"
    dest = UPLOAD_DIR / f"{timestamp}_{safe_name}"
    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)
    return str(dest)


# ── Frontend ──────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    index_path = BASE_DIR / "frontend" / "index.html"
    return HTMLResponse(content=index_path.read_text(encoding="utf-8"), status_code=200)


# ── Phase 1 Baseline ─────────────────────────────────────────────

@app.post("/api/baseline")
async def run_baseline_endpoint(file: UploadFile = File(...)):
    """Phase 1 baseline: Tesseract -> plain docx, no intelligence."""
    image_path = _save_upload(file)

    try:
        from backend.baseline import run_baseline
        result = run_baseline(image_path, str(OUTPUT_DIR))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return {
        "text": result["text"],
        "word_count": result["word_count"],
        "confidence": result.get("confidence", 0.0),
        "docx_url": f"/api/download/{Path(result['docx_path']).name}",
    }


# ── Agent Pipeline ───────────────────────────────────────────────

@app.post("/api/agent")
async def run_agent_endpoint(
    file: UploadFile = File(...),
    local_only: bool = Form(False),
    run_token: str = Form(""),
):
    """Run the agentic OCR pipeline with SSE streaming.

    The frontend may pass a `run_token`; while the run is in flight, the client
    can POST that token to /api/agent/cancel to invoke the STOP override.
    """
    # ── Pre-flight ethical gate: refuse anything that isn't a sane document image.
    image_path = _save_upload(file)
    validation = ethics.validate_image(image_path, declared_mime=file.content_type)
    if not validation["valid"]:
        # Don't keep rejected uploads on disk.
        try:
            Path(image_path).unlink(missing_ok=True)
        except OSError:
            pass
        raise HTTPException(status_code=400, detail={
            "message": "Image failed validation.",
            "validation": validation,
        })

    run_id = None

    # Cooperative-cancel handle for this run.
    cancel_event = threading.Event()
    token = run_token or uuid.uuid4().hex[:12]
    _active_runs[token] = cancel_event

    # Create an SSE queue for this run
    queue = asyncio.Queue()
    loop = asyncio.get_event_loop()

    def log_callback(entry):
        """Thread-safe callback to push log entries to the SSE queue."""
        asyncio.run_coroutine_threadsafe(queue.put(entry), loop)

    def run_in_thread():
        nonlocal run_id
        try:
            from backend.agent import run_agent
            result = run_agent(
                image_path=image_path,
                output_dir=str(OUTPUT_DIR),
                log_callback=log_callback,
                local_only=local_only,
                cancel_event=cancel_event,
            )
            # Send final result as a special log entry
            asyncio.run_coroutine_threadsafe(
                queue.put({
                    "step": "complete",
                    "timestamp": datetime.now().isoformat(),
                    "observation": "Pipeline complete",
                    "decision": "Deliver results",
                    "reasoning": f"Run {result['run_id']} finished with score {result['success_score']:.2f}",
                    "confidence": result["success_score"] * 100,
                    "data": {
                        "run_id": result["run_id"],
                        "markdown": result["markdown"],
                        "docx_url": f"/api/download/{Path(result['docx_path']).name}" if result["docx_path"] else None,
                        "md_url": f"/api/download/{Path(result['md_path']).name}" if result.get("md_path") else None,
                        "success_score": result["success_score"],
                        "image_hash": result.get("image_hash", ""),
                        "needs_review": result["needs_review"],
                        "low_confidence_regions": result["low_confidence_regions"],
                    },
                }),
                loop,
            )
        except Exception as e:
            from backend.agent import AgentCancelled
            is_cancel = isinstance(e, AgentCancelled)
            asyncio.run_coroutine_threadsafe(
                queue.put({
                    "step": "cancelled" if is_cancel else "error",
                    "timestamp": datetime.now().isoformat(),
                    "observation": "User invoked STOP override" if is_cancel
                                   else f"Error: {str(e)[:200]}",
                    "decision": "Run cancelled by user" if is_cancel
                                else "Pipeline failed",
                    "reasoning": (
                        "Human-in-the-loop override honoured. No further processing, "
                        "no learning step, no memory write."
                        if is_cancel else str(e)[:500]
                    ),
                    "confidence": 0,
                    "data": {},
                }),
                loop,
            )
        finally:
            _active_runs.pop(token, None)
            # Signal end of stream
            asyncio.run_coroutine_threadsafe(queue.put(None), loop)

    thread = threading.Thread(target=run_in_thread, daemon=True)
    thread.start()

    async def event_stream():
        while True:
            entry = await queue.get()
            if entry is None:
                break
            yield f"data: {json.dumps(entry)}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-Run-Token": token,
        },
    )


# ── Convert edited Markdown ──────────────────────────────────────

LICENSE_FOOTERS = {
    "none":  "",
    "arr":   "© {year} — All rights reserved. The author retains all copyright in this document.",
    "cc-by": "Licensed under CC BY 4.0 — you are free to share and adapt this work, provided you give appropriate credit.",
    "cc-by-sa": "Licensed under CC BY-SA 4.0 — share and adapt freely, provided you credit the author and distribute derivatives under the same licence.",
    "cc0":   "Released into the public domain under CC0 1.0 — no rights reserved.",
}


def _apply_license(markdown: str, license_id: str) -> str:
    """Append a license footer to the markdown so every export carries it."""
    template = LICENSE_FOOTERS.get(license_id or "none", "")
    if not template:
        return markdown
    footer = template.format(year=datetime.now().year)
    return markdown.rstrip() + "\n\n---\n\n*" + footer + "*\n"


@app.post("/api/convert")
async def convert_markdown(
    markdown: str = Form(...),
    image_hash: str = Form(""),
    license_id: str = Form("none"),
):
    """Convert user-edited Markdown to .docx. Optionally feed correction to memory.

    The markdown the frontend gives us refers to diagram crops via
    `/api/download/{filename}` URLs so the browser can fetch them. Pandoc and
    python-docx can't follow URLs — they need a filesystem path — so we rewrite
    each known prefix to the on-disk path before conversion.
    """
    from backend.tools import markdown_to_docx
    import re

    def _api_url_to_path(match: "re.Match") -> str:
        fname = match.group(1)
        candidate = OUTPUT_DIR / fname
        if candidate.is_file():
            return f"]({candidate.resolve().as_posix()})"
        return match.group(0)

    rewritten = re.sub(
        r"\]\(/api/download/([^)\s]+)\)",
        _api_url_to_path,
        markdown,
    )
    rewritten = _apply_license(rewritten, license_id)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    docx_path = str(OUTPUT_DIR / f"edited_{timestamp}.docx")

    try:
        markdown_to_docx(rewritten, docx_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    # Feed correction back to memory if image_hash provided
    if image_hash:
        from backend.memory import _load, _save
        memory = _load()
        if image_hash in memory:
            memory[image_hash]["corrected"] = True
            memory[image_hash]["success_score"] *= 0.8  # Penalize for needing correction
            _save(memory)

    return {"docx_url": f"/api/download/{Path(docx_path).name}"}


# ── File downloads ───────────────────────────────────────────────

@app.get("/api/download/{filename}")
async def download_file(filename: str):
    """Serve output files. Images are sent inline so the preview can render
    cropped diagrams; everything else is sent as a download attachment."""
    file_path = OUTPUT_DIR / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")

    lower = filename.lower()
    inline = False
    if lower.endswith(".md"):
        media_type = "text/markdown"
    elif lower.endswith(".txt"):
        media_type = "text/plain"
    elif lower.endswith(".html"):
        media_type = "text/html"
    elif lower.endswith(".png"):
        media_type = "image/png"
        inline = True
    elif lower.endswith((".jpg", ".jpeg")):
        media_type = "image/jpeg"
        inline = True
    elif lower.endswith(".webp"):
        media_type = "image/webp"
        inline = True
    else:
        media_type = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"

    return FileResponse(
        str(file_path),
        filename=filename,
        media_type=media_type,
        content_disposition_type="inline" if inline else "attachment",
    )


# ── Audit log download (transparency / explainability) ──────────

@app.get("/api/logs/{run_id}")
async def download_audit_log(run_id: str):
    """Let the user download the JSONL reasoning log for one of their runs.

    Surfaces ACM 1.3 (honesty / explainability) and Section 32 of the brief
    (safety mechanisms — logging).
    """
    # Defend against path-traversal attempts.
    if not run_id.replace("_", "").isalnum():
        raise HTTPException(status_code=400, detail="Invalid run id.")
    log_path = LOG_DIR / f"run_{run_id}.jsonl"
    if not log_path.exists():
        raise HTTPException(status_code=404, detail="Audit log not found.")
    return FileResponse(
        str(log_path),
        filename=f"documind_audit_run_{run_id}.jsonl",
        media_type="application/jsonl",
    )


# ── Memory stats ─────────────────────────────────────────────────

@app.get("/api/memory")
async def get_memory_stats():
    from backend.memory import get_stats
import utils.transport
import utils.session
    return get_stats()


# ── Consent ──────────────────────────────────────────────────────

CONSENT_PATH = BASE_DIR / "data" / ".consent"
MEMORY_PATH = BASE_DIR / "data" / "memory.json"
CONSENT_VERSION = "2026-05-02-v2"


@app.get("/api/consent")
async def check_consent():
    if not CONSENT_PATH.exists():
        return {"consented": False}
    try:
        record = json.loads(CONSENT_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {"consented": False}
    # Force re-consent if the rights document version changed.
    if record.get("version") != CONSENT_VERSION:
        return {"consented": False, "outdated": True}
    return {"consented": True, **record}


@app.post("/api/consent")
async def set_consent(
    choice: str = Form(...),
    rights_acknowledged: bool = Form(False),
    third_party_acknowledged: bool = Form(False),
    own_rights_confirmed: bool = Form(False),
):
    """Record user consent choice with structured rights confirmations.

    `choice`                       — "full" or "local_only"
    `rights_acknowledged`          — user has read the user-rights section
    `third_party_acknowledged`     — user understands data may go to OpenAI in full mode
    `own_rights_confirmed`         — user confirms they have the right to process the image
                                     (IPR — they aren't uploading content they don't own
                                     consent to process)
    """
    if choice not in {"full", "local_only"}:
        raise HTTPException(status_code=400, detail="Invalid choice.")

    CONSENT_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONSENT_PATH.write_text(json.dumps({
        "choice": choice,
        "version": CONSENT_VERSION,
        "rights_acknowledged": bool(rights_acknowledged),
        "third_party_acknowledged": bool(third_party_acknowledged),
        "own_rights_confirmed": bool(own_rights_confirmed),
        "timestamp": datetime.now().isoformat(),
    }, indent=2), encoding="utf-8")
    return {"status": "ok", "choice": choice, "version": CONSENT_VERSION}


# ── Image validation (pre-flight ethical gate) ───────────────────

@app.post("/api/validate-image")
async def validate_image_endpoint(file: UploadFile = File(...)):
    """Validate an uploaded image WITHOUT running the agent.

    The frontend calls this first so it can show the user a transparent
    pre-processing checklist before any AI looks at the image.
    """
    tmp_path = _save_upload(file)
    try:
        result = ethics.validate_image(tmp_path, declared_mime=file.content_type)
    finally:
        # We never persist a validation-only upload — delete it.
        try:
            Path(tmp_path).unlink(missing_ok=True)
        except OSError:
            pass
    return result


# ── Data rights: inventory + erasure ─────────────────────────────

@app.get("/api/data/inventory")
async def data_inventory_endpoint():
    """Show the user exactly what we have stored about them."""
    return ethics.data_inventory(
        upload_dir=UPLOAD_DIR,
        output_dir=OUTPUT_DIR,
        log_dir=LOG_DIR,
        memory_path=MEMORY_PATH,
        consent_path=CONSENT_PATH,
    )


@app.post("/api/data/clear")
async def data_clear_endpoint():
    """Right-to-be-forgotten — wipe uploads, outputs, logs, memory, consent."""
    removed = ethics.clear_all_data(
        upload_dir=UPLOAD_DIR,
        output_dir=OUTPUT_DIR,
        log_dir=LOG_DIR,
        memory_path=MEMORY_PATH,
        consent_path=CONSENT_PATH,
    )
    return {"status": "ok", "removed": removed}


# ── Human-in-the-loop: STOP override ─────────────────────────────

@app.post("/api/agent/cancel")
async def cancel_agent(token: str = Form(...)):
    """Cooperatively cancel a running agent. Honours human-in-the-loop control."""
    event = _active_runs.get(token)
    if event is None:
        return {"status": "not_found", "detail": "No active run with that token."}
    event.set()
    return {"status": "cancel_requested", "token": token}


# ── Cleanup on shutdown ──────────────────────────────────────────

@app.on_event("shutdown")
async def cleanup():
    """Delete uploaded images on shutdown (retention policy)."""
    if UPLOAD_DIR.exists():
        for f in UPLOAD_DIR.iterdir():
            try:
                f.unlink()
            except OSError:
                pass
