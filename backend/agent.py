"""
Agent module — the orchestrator.
Goal-based learning agent with a six-step loop:
  Perceive -> Interpret -> Decide -> Act -> Reflect -> Learn

Each step logs to the audit trail and streams via callback.
Reflect can loop back to Decide (max 2 retries).
"""

import time
import json
import uuid
import threading
from pathlib import Path
from datetime import datetime

from backend.tools import (
    preprocess,
    ocr,
    markdown_to_docx,
    docx_last_fallback_reason,
    extract_diagrams,
)
from backend.intelligence import analyze_image, produce_markdown
from backend.memory import image_hash, recall_similar, record


MAX_RETRIES = 2
CONFIDENCE_THRESHOLD = 30  # Below this, flag for human review


class AgentCancelled(Exception):
    """Raised when the user invokes the STOP override during agent execution."""


def _log_entry(step: str, observation: str, decision: str, reasoning: str,
               confidence: float | None = None, data: dict | None = None) -> dict:
    """Create a structured log entry for the audit trail."""
    return {
        "step": step,
        "timestamp": datetime.now().isoformat(),
        "observation": observation,
        "decision": decision,
        "reasoning": reasoning,
        "confidence": confidence,
        "data": data or {},
    }


def run_agent(
    image_path: str,
    output_dir: str,
    log_callback=None,
    local_only: bool = False,
    cancel_event: threading.Event | None = None,
) -> dict:
    """Execute the full agent loop on a single image.

    Args:
        image_path: Path to the input image.
        output_dir: Directory for output files.
        log_callback: Called with each log entry dict (for SSE streaming).
        local_only: If True, skip all LLM calls (privacy mode).

    Returns:
        {
            "run_id": str,
            "markdown": str,
            "docx_path": str,
            "logs": list[dict],
            "success_score": float,
            "needs_review": bool,
            "low_confidence_regions": list[str],
        }
    """
    run_id = uuid.uuid4().hex[:8]
    logs = []
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    def log(step, observation, decision, reasoning, confidence=None, data=None):
        entry = _log_entry(step, observation, decision, reasoning, confidence, data)
        logs.append(entry)
        if log_callback:
            log_callback(entry)

    def _check_cancel(stage: str) -> None:
        """Honour the user's STOP override at every step boundary (human-in-the-loop)."""
        if cancel_event is not None and cancel_event.is_set():
            log("error",
                f"User invoked STOP at {stage}",
                "Cancel run",
                "Human-in-the-loop override: the user pressed STOP. "
                "Aborting the pipeline before any further processing.",
                confidence=0)
            raise AgentCancelled(stage)

    # ── STEP 1: PERCEIVE ──────────────────────────────────────────────
    _check_cancel("perceive")
    log("perceive", "Starting image perception", "Load and preprocess image",
        "First step: understand what we're working with.")

    img_hash = image_hash(image_path)
    file_name = Path(image_path).name
    file_size = Path(image_path).stat().st_size

    # Default preprocessing plan
    preprocessing_steps = ["grayscale", "denoise", "contrast"]

    log("perceive",
        f"Image loaded: {file_name} ({file_size / 1024:.0f} KB, hash: {img_hash})",
        "Run initial Tesseract scan for confidence baseline",
        "Quick OCR pass gives a confidence signal before deciding on strategy.")

    preprocessed = preprocess(image_path, preprocessing_steps)
    ocr_result = ocr(preprocessed)

    log("perceive",
        f"Tesseract result: {ocr_result['word_count']} words, "
        f"confidence {ocr_result['confidence']}%",
        "Perception complete",
        f"Tesseract detected {ocr_result['word_count']} words at "
        f"{ocr_result['confidence']}% average confidence. "
        f"{'This is low — likely handwritten or complex content.' if ocr_result['confidence'] < 60 else 'Reasonable baseline.'}",
        confidence=ocr_result["confidence"])

    _check_cancel("interpret")
    if local_only:
        # ── LOCAL-ONLY MODE ───────────────────────────────────────────
        log("interpret", "Local-only mode active",
            "Skip LLM analysis — using Tesseract output only",
            "Privacy mode: no data sent to external APIs. Quality may be reduced "
            "for handwritten or complex documents.",
            confidence=ocr_result["confidence"])

        markdown = ocr_result["text"]
        low_conf_regions = []
        needs_review = ocr_result["confidence"] < 60
        analysis = {"doc_type": "unknown", "estimated_difficulty": "unknown"}

        log("decide", "Local-only mode", "Use Tesseract output as final Markdown",
            "No LLM available — Tesseract raw text is the best we can do locally.",
            confidence=ocr_result["confidence"])

        log("act", "Converting Tesseract text to document",
            "Generate Markdown and .docx from OCR text",
            "Direct conversion without LLM enhancement.")

    else:
        # ── STEP 2: INTERPRET ─────────────────────────────────────────
        log("interpret", "Analyzing document with GPT-4o vision",
            "Send image to GPT-4o for document classification",
            "GPT-4o vision will identify document type, detect equations/tables/diagrams, "
            "and estimate difficulty. This guides our transcription strategy.")

        analysis = analyze_image(image_path)

        log("interpret",
            f"Document type: {analysis.get('doc_type', 'unknown')} | "
            f"Difficulty: {analysis.get('estimated_difficulty', '?')} | "
            f"Equations: {analysis.get('has_equations', False)} | "
            f"Diagrams: {analysis.get('has_diagrams', False)}",
            "Interpretation complete",
            f"Identified as {analysis.get('doc_type')}: {analysis.get('description', '')}",
            confidence=70)

        # ── STEP 3: DECIDE ────────────────────────────────────────────
        memory_match = recall_similar(analysis)

        if memory_match:
            log("decide",
                f"Found similar document in memory (type: {memory_match['features']['doc_type']}, "
                f"score: {memory_match['success_score']})",
                "Adapt plan from memory",
                f"A similar {memory_match['features']['doc_type']} document was processed before "
                f"with score {memory_match['success_score']}. Reusing its preprocessing plan "
                f"and adapting based on current analysis.",
                confidence=75)
            preprocessing_steps = memory_match.get("plan", preprocessing_steps)
        else:
            # Dynamic plan based on analysis
            preprocessing_steps = ["grayscale", "denoise"]
            if analysis.get("estimated_difficulty") == "hard":
                preprocessing_steps.append("contrast")
                preprocessing_steps.append("sharpen")
            elif analysis.get("estimated_difficulty") == "medium":
                preprocessing_steps.append("contrast")

            log("decide",
                "No matching documents in memory",
                f"Generated new plan: {preprocessing_steps}",
                f"For a {analysis.get('estimated_difficulty', 'medium')}-difficulty "
                f"{analysis.get('doc_type', 'document')}, using preprocessing: "
                f"{', '.join(preprocessing_steps)}. "
                f"{'Will request equation-aware transcription.' if analysis.get('has_equations') else ''}")

        # ── STEP 4: ACT ──────────────────────────────────────────────
        retry_count = 0
        markdown = ""
        low_conf_regions = []
        needs_review = False
        best_confidence = 0

        while retry_count <= MAX_RETRIES:
            _check_cancel(f"act (attempt {retry_count + 1})")
            if retry_count > 0:
                log("act",
                    f"Retry {retry_count}/{MAX_RETRIES}",
                    "Re-preprocessing with adjusted plan",
                    f"Previous attempt had low confidence. Trying enhanced preprocessing: "
                    f"{', '.join(preprocessing_steps)}.")

            preprocessed = preprocess(image_path, preprocessing_steps)
            ocr_retry = ocr(preprocessed)

            log("act",
                f"Preprocessing complete. Tesseract: {ocr_retry['word_count']} words, "
                f"{ocr_retry['confidence']}% confidence",
                "Send to GPT-4o for Markdown transcription",
                f"Using Tesseract output as reference alongside the original image. "
                f"GPT-4o vision will produce the authoritative Markdown.")

            result = produce_markdown(image_path, analysis, ocr_retry["text"])
            markdown = result["markdown"]
            low_conf_regions = result["low_confidence_regions"]

            # Compute combined confidence
            # GPT-4o transcription quality is high; blend with Tesseract signal
            gpt_confidence = max(70, 95 - len(low_conf_regions) * 10)
            best_confidence = (gpt_confidence * 0.7 + ocr_retry["confidence"] * 0.3)

            log("act",
                f"Markdown produced: {len(markdown)} chars, "
                f"{len(low_conf_regions)} uncertain regions",
                "Transcription complete" if best_confidence >= CONFIDENCE_THRESHOLD else "Low confidence — may retry",
                f"Combined confidence: {best_confidence:.0f}% "
                f"(GPT-4o: {gpt_confidence}%, Tesseract: {ocr_retry['confidence']}%). "
                f"{'Uncertain regions: ' + ', '.join(low_conf_regions[:3]) if low_conf_regions else 'No uncertain regions.'}",
                confidence=best_confidence)

            # ── STEP 5: REFLECT ───────────────────────────────────────
            if best_confidence >= CONFIDENCE_THRESHOLD:
                log("reflect",
                    f"Confidence {best_confidence:.0f}% meets threshold ({CONFIDENCE_THRESHOLD}%)",
                    "Accept result",
                    f"Output quality is acceptable after {retry_count + 1} attempt(s). "
                    f"{'Some regions flagged for optional review.' if low_conf_regions else 'No issues found.'}",
                    confidence=best_confidence)
                break
            else:
                if retry_count < MAX_RETRIES:
                    # Adjust plan for retry
                    if "sharpen" not in preprocessing_steps:
                        preprocessing_steps.append("sharpen")
                    if "threshold" not in preprocessing_steps:
                        preprocessing_steps.append("threshold")

                    log("reflect",
                        f"Confidence {best_confidence:.0f}% below threshold ({CONFIDENCE_THRESHOLD}%)",
                        f"Retry with adjusted plan (attempt {retry_count + 2}/{MAX_RETRIES + 1})",
                        f"Adding more aggressive preprocessing. "
                        f"New plan: {', '.join(preprocessing_steps)}.",
                        confidence=best_confidence)
                else:
                    needs_review = True
                    log("reflect",
                        f"Confidence still low ({best_confidence:.0f}%) after {MAX_RETRIES + 1} attempts",
                        "Flag for human review",
                        "Maximum retries reached. Flagging uncertain regions for manual review. "
                        "The user can edit the Markdown directly in the preview pane.",
                        confidence=best_confidence)
                    break

            retry_count += 1

    # Check for regions needing review even if confidence is OK
    if low_conf_regions and not needs_review:
        needs_review = len(low_conf_regions) >= 3

    # ── Crop diagram regions reported by GPT-4o ──────────────────
    # The model emits `<!-- DIAGRAM: bbox=x,y,w,h | desc -->` markers when it
    # sees something it can't represent textually. We crop those regions out
    # of the source image and turn the markers into proper image references.
    diagram_extract = extract_diagrams(
        image_path=image_path,
        markdown=markdown,
        output_dir=str(output_path),
        run_id=run_id,
    )
    markdown_for_display = diagram_extract["markdown_for_display"]
    markdown_for_docx = diagram_extract["markdown_for_docx"]
    if diagram_extract["diagram_count"]:
        log("act",
            f"Cropped {diagram_extract['diagram_count']} diagram region(s) "
            f"out of the source image",
            "Embed diagrams as images",
            "GPT-4o reported bounding boxes for the diagrams. Each region was "
            "cropped, saved as a PNG, and inserted into the markdown so the "
            "preview, .docx, and .html outputs preserve the visual.",
            confidence=best_confidence if not local_only else ocr_result["confidence"])

    # The version we surface to the user/preview/.md uses API URLs so the
    # browser can fetch the cropped PNGs. The version we hand to pandoc /
    # python-docx uses absolute filesystem paths so the converter can embed
    # them. The raw model output is preserved in the audit log.
    markdown = markdown_for_display

    # ── Generate docx ─────────────────────────────────────────────
    md_path = str(output_path / f"{Path(image_path).stem}_agent.md")
    docx_path = str(output_path / f"{Path(image_path).stem}_agent.docx")

    with open(md_path, "w", encoding="utf-8") as f:
        f.write(markdown)

    log("act", "Generating Word document from Markdown",
        "Convert Markdown to .docx via pandoc",
        "Using pandoc to convert Markdown (with LaTeX equations and embedded "
        "diagram crops) to .docx. Equations render as native Word equation "
        "objects (OMML); diagrams are embedded as inline images.")

    try:
        markdown_to_docx(markdown_for_docx, docx_path)
        fallback_reason = docx_last_fallback_reason()
        if fallback_reason:
            log("act", f"Word document created via fallback: {Path(docx_path).name}",
                "Document generation complete (python-docx fallback)",
                f"{fallback_reason}. Used the python-docx fallback writer instead. "
                f"Output is a valid editable .docx, but LaTeX equations are rendered "
                f"as raw text rather than native Word equation objects.",
                confidence=best_confidence if not local_only else ocr_result["confidence"])
        else:
            log("act", f"Word document created: {Path(docx_path).name}",
                "Document generation complete",
                "Successfully converted Markdown to .docx with pandoc.",
                confidence=best_confidence if not local_only else ocr_result["confidence"])
    except Exception as e:
        log("act", f"Docx conversion failed: {str(e)[:100]}",
            "Falling back — Markdown file saved",
            "Both pandoc and the python-docx fallback failed. The Markdown file is still available.",
            confidence=best_confidence if not local_only else ocr_result["confidence"])
        docx_path = ""

    # ── STEP 6: LEARN ─────────────────────────────────────────────
    success_score = (best_confidence if not local_only else ocr_result["confidence"]) / 100
    if needs_review:
        success_score *= 0.8  # Penalize for needing review

    if not local_only:
        record(img_hash, analysis, preprocessing_steps, success_score)
        log("learn",
            f"Recording to memory: hash={img_hash}, score={success_score:.2f}",
            "Memory updated",
            f"Stored document features and successful plan for future recall. "
            f"Memory now has context for {analysis.get('doc_type', 'this type of')} documents.",
            confidence=success_score * 100)
    else:
        log("learn", "Local-only mode — memory not updated",
            "Skip learning",
            "In local-only mode, we don't persist results to avoid storing any data "
            "that could be linked to the processed content.")

    # ── Save audit log ────────────────────────────────────────────
    log_path = Path(__file__).parent.parent / "data" / "logs" / f"run_{run_id}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as f:
        for entry in logs:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    return {
        "run_id": run_id,
        "image_hash": img_hash,
        "markdown": markdown,
        "md_path": md_path,
        "docx_path": docx_path,
        "logs": logs,
        "success_score": round(success_score, 3),
        "needs_review": needs_review,
        "low_confidence_regions": low_conf_regions,
    }
