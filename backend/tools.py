"""
Tools module — pure utility functions with no intelligence.
Preprocessing, OCR, and Markdown-to-docx conversion.
"""

import cv2
import numpy as np
import pytesseract
import pypandoc
from PIL import Image
from pathlib import Path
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


def preprocess(image_path: str, steps: list[str] | None = None) -> np.ndarray:
    """Apply preprocessing steps to an image for OCR.

    Args:
        image_path: Path to the input image.
        steps: List of preprocessing steps to apply.
               Options: "grayscale", "denoise", "threshold", "contrast", "sharpen", "deskew".
               If None, applies ["grayscale", "denoise", "contrast"].
    """
    if steps is None:
        steps = ["grayscale", "denoise", "contrast"]

    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    for step in steps:
        if step == "grayscale":
            if len(img.shape) == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        elif step == "denoise":
            if len(img.shape) == 2:
                img = cv2.fastNlMeansDenoising(img, h=10)
            else:
                img = cv2.fastNlMeansDenoisingColored(img, h=10)
        elif step == "threshold":
            if len(img.shape) == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            img = cv2.adaptiveThreshold(
                img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
            )
        elif step == "contrast":
            if len(img.shape) == 2:
                img = cv2.equalizeHist(img)
            else:
                lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)
                l = cv2.equalizeHist(l)
                img = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
        elif step == "sharpen":
            kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
            img = cv2.filter2D(img, -1, kernel)
        elif step == "deskew":
            if len(img.shape) == 3:
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            else:
                gray = img
            coords = np.column_stack(np.where(gray > 0))
            if len(coords) > 0:
                angle = cv2.minAreaRect(coords)[-1]
                if angle < -45:
                    angle = -(90 + angle)
                else:
                    angle = -angle
                if abs(angle) > 0.5:
                    h, w = img.shape[:2]
                    center = (w // 2, h // 2)
                    M = cv2.getRotationMatrix2D(center, angle, 1.0)
                    img = cv2.warpAffine(
                        img, M, (w, h),
                        flags=cv2.INTER_CUBIC,
                        borderMode=cv2.BORDER_REPLICATE,
                    )

    return img


def ocr(image: np.ndarray, config: str = "--oem 3 --psm 6") -> dict:
    """Run Tesseract OCR on a preprocessed image.

    Returns:
        {
            "text": str,           # Full extracted text
            "confidence": float,   # Average confidence (0-100)
            "word_count": int,     # Number of words detected
            "details": list[dict]  # Per-word: {text, conf, bbox}
        }
    """
    pil_image = Image.fromarray(image)

    tsv_data = pytesseract.image_to_data(pil_image, config=config, output_type=pytesseract.Output.DICT)

    words = []
    confidences = []
    for i in range(len(tsv_data["text"])):
        text = tsv_data["text"][i].strip()
        conf = int(tsv_data["conf"][i])
        if text and conf > 0:
            words.append({
                "text": text,
                "conf": conf,
                "bbox": {
                    "x": tsv_data["left"][i],
                    "y": tsv_data["top"][i],
                    "w": tsv_data["width"][i],
                    "h": tsv_data["height"][i],
                },
            })
            confidences.append(conf)

    full_text = pytesseract.image_to_string(pil_image, config=config).strip()
    avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0

    return {
        "text": full_text,
        "confidence": round(avg_confidence, 1),
        "word_count": len(words),
        "details": words,
    }


# ── Diagram extraction ──────────────────────────────────────────────

_DIAGRAM_BBOX_RE = __import__("re").compile(
    r"<!--\s*DIAGRAM:\s*bbox=\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*\|\s*(.+?)\s*-->",
    flags=__import__("re").DOTALL,
)


def extract_diagrams(
    image_path: str,
    markdown: str,
    output_dir: str,
    run_id: str,
    api_url_prefix: str = "/api/download/",
) -> dict:
    """Crop diagram regions reported by the model out of the source image.

    Looks for `<!-- DIAGRAM: bbox=x,y,w,h | description -->` markers (fractional
    coords in [0, 1]). For each one, crops the region from `image_path`, writes
    `{run_id}_diagram_{n}.png` into `output_dir`, and returns two rewritten
    versions of the markdown:

      * `markdown_for_docx`     — image syntax with absolute filesystem paths,
                                  ready for pandoc / python-docx
      * `markdown_for_display`  — image syntax with `/api/download/...` URLs,
                                  ready for the browser preview

    Diagram markers without a bbox are left untouched so the existing text-only
    rendering path still works.
    """
    import re
    from PIL import Image as _Image

    matches = list(_DIAGRAM_BBOX_RE.finditer(markdown))
    if not matches:
        return {
            "markdown_for_docx": markdown,
            "markdown_for_display": markdown,
            "diagram_count": 0,
            "saved_paths": [],
        }

    try:
        with _Image.open(image_path) as src:
            src = src.convert("RGB")
            iw, ih = src.size
            output = Path(output_dir)
            output.mkdir(parents=True, exist_ok=True)

            md_docx = markdown
            md_display = markdown
            saved: list[str] = []

            for i, m in enumerate(matches, start=1):
                try:
                    x_f, y_f, w_f, h_f = map(float, m.group(1, 2, 3, 4))
                except ValueError:
                    continue
                desc = m.group(5).strip().replace("\n", " ")

                # Clamp to [0, 1] then convert to pixel rect.
                x_f = max(0.0, min(1.0, x_f))
                y_f = max(0.0, min(1.0, y_f))
                w_f = max(0.0, min(1.0 - x_f, w_f))
                h_f = max(0.0, min(1.0 - y_f, h_f))

                left = int(round(x_f * iw))
                top = int(round(y_f * ih))
                right = int(round((x_f + w_f) * iw))
                bottom = int(round((y_f + h_f) * ih))

                if right - left < 8 or bottom - top < 8:
                    # Bbox is degenerate. Drop the marker entirely so we don't
                    # leave a broken image reference in the output.
                    md_docx = md_docx.replace(m.group(0),
                                              f"<!-- DIAGRAM: {desc} -->", 1)
                    md_display = md_display.replace(m.group(0),
                                                    f"<!-- DIAGRAM: {desc} -->", 1)
                    continue

                crop = src.crop((left, top, right, bottom))
                fname = f"{run_id}_diagram_{i}.png"
                crop_path = output / fname
                crop.save(crop_path, format="PNG", optimize=True)
                saved.append(str(crop_path.resolve()))

                alt = re.sub(r"[\[\]]", "", desc)
                fs_path = crop_path.resolve().as_posix()
                marker_docx = f"![Diagram: {alt}]({fs_path})"
                marker_display = f"![Diagram: {alt}]({api_url_prefix}{fname})"

                md_docx = md_docx.replace(m.group(0), marker_docx, 1)
                md_display = md_display.replace(m.group(0), marker_display, 1)

            return {
                "markdown_for_docx": md_docx,
                "markdown_for_display": md_display,
                "diagram_count": len(saved),
                "saved_paths": saved,
            }
    except Exception:
        # Cropping is best-effort — never let it break the run.
        return {
            "markdown_for_docx": markdown,
            "markdown_for_display": markdown,
            "diagram_count": 0,
            "saved_paths": [],
        }


_LAST_DOCX_FALLBACK_REASON: str = ""


def docx_last_fallback_reason() -> str:
    """Return the reason the last markdown_to_docx call had to use the python-docx
    fallback path, or '' if pandoc was used. Lets the agent log it."""
    return _LAST_DOCX_FALLBACK_REASON


def markdown_to_docx(md_string: str, output_path: str) -> str:
    """Convert Markdown (with LaTeX equations) to .docx.

    Tries pandoc first (handles LaTeX equations as native Word OMML). Falls back
    to a python-docx writer if pandoc isn't installed or fails — that path
    produces a valid editable .docx but renders equations as raw LaTeX text.
    """
    global _LAST_DOCX_FALLBACK_REASON
    _LAST_DOCX_FALLBACK_REASON = ""

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    try:
        pypandoc.convert_text(
            md_string,
            "docx",
            format="markdown+tex_math_dollars",
            outputfile=str(output),
        )
        return str(output.resolve())
    except Exception as e:
        # Most common reason: pandoc binary is not installed on this machine.
        _LAST_DOCX_FALLBACK_REASON = f"pandoc unavailable ({type(e).__name__}: {str(e)[:80]})"
        _simple_markdown_to_docx(md_string, output)
        return str(output.resolve())


def _simple_markdown_to_docx(md_string: str, output: Path) -> None:
    """Minimal Markdown -> .docx converter using python-docx.

    Supports: ATX headings, paragraphs, bullet/numbered lists, bold/italic/code
    inline, pipe tables, blockquotes, and the LOW_CONFIDENCE / DIAGRAM markers
    the agent emits. LaTeX equations are written as plain italic text since
    python-docx has no OMML translator.
    """
    import re
    from docx import Document
    from docx.shared import Inches

    doc = Document()
    lines = md_string.split("\n")

    table_rows: list[list[str]] = []

    def _flush_table():
        nonlocal table_rows
        if not table_rows:
            return
        # Drop separator rows like "|---|---|"
        cleaned = [
            row for row in table_rows
            if not all(set(c.replace(" ", "")) <= set("-:") and c.replace(" ", "") for c in row)
        ]
        if cleaned:
            ncols = max(len(r) for r in cleaned)
            tbl = doc.add_table(rows=len(cleaned), cols=ncols)
            try:
                tbl.style = "Light Grid Accent 1"
            except KeyError:
                pass
            for ri, row in enumerate(cleaned):
                for ci in range(ncols):
                    text = row[ci] if ci < len(row) else ""
                    cell = tbl.rows[ri].cells[ci]
                    cell.text = ""
                    _add_runs(cell.paragraphs[0], text)
        table_rows = []

    for raw in lines:
        line = raw.rstrip()
        stripped = line.strip()

        # Pipe tables
        if stripped.startswith("|") and stripped.endswith("|") and stripped.count("|") >= 2:
            cols = [c.strip() for c in stripped.strip("|").split("|")]
            table_rows.append(cols)
            continue
        elif table_rows:
            _flush_table()

        # Blank line
        if not stripped:
            continue

        # Standalone markdown image — `![alt](path)` on its own line
        m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$", stripped)
        if m:
            alt = m.group(1).strip()
            src = m.group(2).strip()
            local_path = Path(src)
            placed = False
            if local_path.is_file():
                try:
                    p = doc.add_paragraph()
                    p.add_run().add_picture(str(local_path), width=Inches(5.5))
                    placed = True
                    if alt:
                        cap = doc.add_paragraph()
                        cap_run = cap.add_run(alt)
                        cap_run.italic = True
                except Exception:
                    placed = False
            if not placed:
                p = doc.add_paragraph()
                p.add_run(f"[Image: {alt or src}]").italic = True
            continue

        # ATX heading
        if stripped.startswith("#"):
            level = 0
            while level < len(stripped) and stripped[level] == "#" and level < 6:
                level += 1
            text = stripped[level:].strip()
            if text:
                doc.add_heading(text, level=max(1, level))
            continue

        # Agent-emitted markers
        m = re.match(r"<!--\s*LOW_CONFIDENCE:\s*(.+?)\s*-->", stripped)
        if m:
            p = doc.add_paragraph()
            run = p.add_run("⚠ Low confidence — review: ")
            run.bold = True
            p.add_run(m.group(1)).italic = True
            continue
        m = re.match(r"<!--\s*DIAGRAM:\s*(.+?)\s*-->", stripped)
        if m:
            p = doc.add_paragraph()
            run = p.add_run("[Diagram] ")
            run.bold = True
            p.add_run(m.group(1)).italic = True
            continue

        # Blockquote
        if stripped.startswith(">"):
            text = stripped.lstrip("> ").strip()
            p = doc.add_paragraph(style="Intense Quote") if "Intense Quote" in [s.name for s in doc.styles] else doc.add_paragraph()
            _add_runs(p, text)
            continue

        # Bullet list
        if stripped.startswith(("- ", "* ", "+ ")):
            p = doc.add_paragraph(style="List Bullet")
            _add_runs(p, stripped[2:].strip())
            continue

        # Numbered list
        m = re.match(r"^(\d+)\.\s+(.*)", stripped)
        if m:
            p = doc.add_paragraph(style="List Number")
            _add_runs(p, m.group(2))
            continue

        # Plain paragraph
        p = doc.add_paragraph()
        _add_runs(p, stripped)

    _flush_table()
    doc.save(str(output))


def _add_runs(paragraph, text: str) -> None:
    """Tokenise inline markdown — bold, italic, code, math — into docx runs."""
    import re
    pattern = re.compile(
        r"(\*\*[^*]+\*\*"      # **bold**
        r"|__[^_]+__"          # __bold__
        r"|\*[^*]+\*"          # *italic*
        r"|_[^_]+_"            # _italic_
        r"|`[^`]+`"            # `code`
        r"|\$\$[^$]+\$\$"      # $$math$$
        r"|\$[^$\n]+\$)"       # $math$
    )
    pos = 0
    for m in pattern.finditer(text):
        if m.start() > pos:
            paragraph.add_run(text[pos:m.start()])
        token = m.group(1)
        if token.startswith("**") or token.startswith("__"):
            paragraph.add_run(token[2:-2]).bold = True
        elif token.startswith("`"):
            run = paragraph.add_run(token[1:-1])
            run.font.name = "Consolas"
        elif token.startswith("$$"):
            paragraph.add_run(token).italic = True
        elif token.startswith("$"):
            paragraph.add_run(token).italic = True
        else:  # *italic* or _italic_
            paragraph.add_run(token[1:-1]).italic = True
        pos = m.end()
    if pos < len(text):
        paragraph.add_run(text[pos:])
