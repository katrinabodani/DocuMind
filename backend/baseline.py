"""
Baseline module — Phase 1 static pipeline.
No intelligence, no reasoning, no Markdown intermediate.
Load image -> Tesseract OCR -> dump text into .docx.
Deliberately simple for comparative analysis slides.
"""

import pytesseract
from PIL import Image
from pathlib import Path
from docx import Document
import shutil


def _find_tesseract_cmd() -> str | None:
    candidates = [
        shutil.which("tesseract"),
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files\Tesseract-OCR\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\Tesseract-OCR\tesseract.exe",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return str(Path(candidate))
    return None


TESSERACT_CMD = _find_tesseract_cmd()
if TESSERACT_CMD:
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD


def run_baseline(image_path: str, output_dir: str) -> dict:
    """Run the Phase 1 baseline pipeline.

    Args:
        image_path: Path to input image.
        output_dir: Directory to save the output .docx.

    Returns:
        {
            "text": str,
            "docx_path": str,
            "word_count": int,
            "confidence": float,    # Tesseract average per-word confidence (0-100)
        }
    """
    img = Image.open(image_path)

    text = pytesseract.image_to_string(img)

    # Tesseract per-word confidence — same signal the agent's perceive step uses.
    # We compute it here too so the Phase-1-vs-Phase-2 comparison has a number
    # for the baseline column instead of a dash.
    try:
        tsv = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)
        confidences = []
        for raw_text, raw_conf in zip(tsv["text"], tsv["conf"]):
            if raw_text and raw_text.strip():
                try:
                    c = int(raw_conf)
                except (TypeError, ValueError):
                    continue
                if c > 0:
                    confidences.append(c)
        avg_confidence = round(sum(confidences) / len(confidences), 1) if confidences else 0.0
    except Exception:
        avg_confidence = 0.0

    output_path = Path(output_dir) / (Path(image_path).stem + "_baseline.docx")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    doc = Document()
    doc.add_heading("OCR Output — Phase 1 Baseline", level=1)
    doc.add_paragraph(f"Source: {Path(image_path).name}")
    doc.add_paragraph(f"Tesseract average confidence: {avg_confidence:.1f}%")
    doc.add_paragraph("")

    for paragraph in text.split("\n\n"):
        paragraph = paragraph.strip()
        if paragraph:
            doc.add_paragraph(paragraph)

    doc.save(str(output_path))

    return {
        "text": text,
        "docx_path": str(output_path.resolve()),
        "word_count": len(text.split()),
        "confidence": avg_confidence,
    }
