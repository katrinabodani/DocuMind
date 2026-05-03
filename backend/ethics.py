"""
Ethics module — human-centric ethical safeguards.

Implements the three concrete pillars surfaced in the UI:
  1. Input validation     — refuse anything that does not look like a document image.
  2. Data inventory       — show the user exactly what we have stored about them.
  3. Right to be forgotten — wipe memory, uploads, outputs, and audit logs on demand.

Aligned with:
  - ACM Code of Ethics 1.6 (respect privacy)
  - ACM Code of Ethics 1.7 (honor confidentiality)
  - PECA 2016 (Pakistan) — unauthorized use of identity information
  - GDPR Art. 5 (data minimisation), Art. 17 (right to erasure)
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Iterable

from PIL import Image


ALLOWED_MIME_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp"}
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024   # 10 MB
MIN_DIMENSION_PX = 80                    # smaller than this can't possibly be a readable document
MAX_DIMENSION_PX = 8000                  # upper bound — anything larger is suspicious / wasteful

# Anything below this stddev across pixel intensities looks like a blank page.
BLANK_STDDEV_THRESHOLD = 8.0


def validate_image(file_path: str, declared_mime: str | None = None) -> dict:
    """Validate an uploaded image against safety, format, and content sanity rules.

    Returns a dict shaped like:
        {
          "valid": bool,
          "checks": [{"id", "label", "status": "pass"|"warn"|"fail", "detail"}],
          "errors": [str],
          "warnings": [str],
        }
    """
    checks: list[dict] = []
    errors: list[str] = []
    warnings: list[str] = []

    p = Path(file_path)

    # 1. Existence
    if not p.exists():
        return {
            "valid": False,
            "checks": [{"id": "exists", "label": "File received", "status": "fail",
                        "detail": "File not found on server."}],
            "errors": ["File not found."],
            "warnings": [],
        }
    checks.append({"id": "exists", "label": "File received", "status": "pass",
                   "detail": p.name})

    # 2. Extension whitelist
    ext = p.suffix.lower()
    if ext in ALLOWED_EXTENSIONS:
        checks.append({"id": "extension", "label": "File type allowed",
                       "status": "pass", "detail": f"{ext} accepted"})
    else:
        checks.append({"id": "extension", "label": "File type allowed",
                       "status": "fail",
                       "detail": f"{ext or 'unknown'} is not in the allowed list "
                                 f"({', '.join(sorted(ALLOWED_EXTENSIONS))})."})
        errors.append("Only JPG, PNG, or WEBP images are accepted.")

    # 3. MIME type if the browser sent one
    if declared_mime:
        if declared_mime.lower() in ALLOWED_MIME_TYPES:
            checks.append({"id": "mime", "label": "MIME type recognised",
                           "status": "pass", "detail": declared_mime})
        else:
            checks.append({"id": "mime", "label": "MIME type recognised",
                           "status": "fail",
                           "detail": f"{declared_mime} is not an accepted image MIME type."})
            errors.append("File MIME type rejected.")

    # 4. File size
    size = p.stat().st_size
    if size == 0:
        checks.append({"id": "size", "label": "File size within limits",
                       "status": "fail", "detail": "File is empty."})
        errors.append("Empty file.")
    elif size > MAX_FILE_SIZE_BYTES:
        checks.append({"id": "size", "label": "File size within limits",
                       "status": "fail",
                       "detail": f"{size / 1024 / 1024:.1f} MB exceeds the "
                                 f"{MAX_FILE_SIZE_BYTES // 1024 // 1024} MB limit."})
        errors.append("File exceeds the 10 MB limit.")
    else:
        checks.append({"id": "size", "label": "File size within limits",
                       "status": "pass",
                       "detail": f"{size / 1024:.0f} KB"})

    # 5. Decodable image + dimensions + content sanity (only if upstream checks passed)
    if not errors:
        try:
            with Image.open(p) as img:
                img.verify()
            with Image.open(p) as img:
                width, height = img.size
                fmt = (img.format or "").upper()

                if width < MIN_DIMENSION_PX or height < MIN_DIMENSION_PX:
                    checks.append({"id": "dimensions",
                                   "label": "Dimensions reasonable",
                                   "status": "fail",
                                   "detail": f"{width}x{height} is too small to be a "
                                             f"readable document."})
                    errors.append("Image is too small to be a readable document.")
                elif width > MAX_DIMENSION_PX or height > MAX_DIMENSION_PX:
                    checks.append({"id": "dimensions",
                                   "label": "Dimensions reasonable",
                                   "status": "warn",
                                   "detail": f"{width}x{height} is very large; "
                                             f"processing may be slow."})
                    warnings.append("Very large image — processing may be slow.")
                else:
                    checks.append({"id": "dimensions",
                                   "label": "Dimensions reasonable",
                                   "status": "pass",
                                   "detail": f"{width}x{height}px"})

                # Content sanity — blank page detection
                try:
                    grayscale = img.convert("L")
                    stat_pixels = list(grayscale.getdata())
                    if stat_pixels:
                        n = len(stat_pixels)
                        mean = sum(stat_pixels) / n
                        variance = sum((p - mean) ** 2 for p in stat_pixels) / n
                        stddev = variance ** 0.5
                        if stddev < BLANK_STDDEV_THRESHOLD:
                            checks.append({"id": "content",
                                           "label": "Image has document-like content",
                                           "status": "warn",
                                           "detail": "Image looks blank or near-uniform; "
                                                     "the agent may produce no output."})
                            warnings.append("Image looks blank or near-uniform.")
                        else:
                            checks.append({"id": "content",
                                           "label": "Image has document-like content",
                                           "status": "pass",
                                           "detail": f"Pixel variance OK "
                                                     f"(stddev={stddev:.1f})"})
                except Exception:
                    # Blank-detection is a soft check; don't fail the whole validation.
                    checks.append({"id": "content",
                                   "label": "Image has document-like content",
                                   "status": "warn",
                                   "detail": "Could not inspect pixel content."})

                checks.append({"id": "format",
                               "label": "Image decoded successfully",
                               "status": "pass",
                               "detail": f"Decoded as {fmt or 'image'}."})
        except Exception as e:
            checks.append({"id": "format",
                           "label": "Image decoded successfully",
                           "status": "fail",
                           "detail": f"Could not decode as an image: {str(e)[:120]}"})
            errors.append("File is not a valid image.")

    return {
        "valid": not errors,
        "checks": checks,
        "errors": errors,
        "warnings": warnings,
    }


# ── Data inventory & erasure ─────────────────────────────────────────

def _safe_count(d: Path, pattern: str = "*") -> int:
    if not d.exists():
        return 0
    return sum(1 for x in d.glob(pattern) if x.is_file())


def data_inventory(
    upload_dir: Path,
    output_dir: Path,
    log_dir: Path,
    memory_path: Path,
    consent_path: Path,
) -> dict:
    """Tell the user what we are currently storing about them."""
    memory_entries = 0
    if memory_path.exists():
        try:
            import json
            memory_entries = len(json.loads(memory_path.read_text(encoding="utf-8") or "{}"))
        except Exception:
            memory_entries = 0

    return {
        "uploads": {
            "count": _safe_count(upload_dir),
            "description": "Document images you uploaded. Auto-deleted on shutdown.",
        },
        "outputs": {
            "count": _safe_count(output_dir, "*.docx") + _safe_count(output_dir, "*.md"),
            "description": "Markdown and Word files produced for you.",
        },
        "audit_logs": {
            "count": _safe_count(log_dir, "*.jsonl"),
            "description": "Per-run reasoning logs (no raw image content). For explainability.",
        },
        "memory_entries": {
            "count": memory_entries,
            "description": "Image hashes + plan features only. No images, no text.",
        },
        "consent_recorded": consent_path.exists(),
    }


def clear_all_data(
    upload_dir: Path,
    output_dir: Path,
    log_dir: Path,
    memory_path: Path,
    consent_path: Path,
) -> dict:
    """Right-to-be-forgotten — wipe everything we have stored locally.

    We deliberately keep the directories themselves (server keeps running) and
    only delete file contents.
    """
    removed = {"uploads": 0, "outputs": 0, "logs": 0,
               "memory": False, "consent": False}

    def _wipe(directory: Path) -> int:
        if not directory.exists():
            return 0
        n = 0
        for entry in directory.iterdir():
            try:
                if entry.is_file() or entry.is_symlink():
                    entry.unlink()
                    n += 1
                elif entry.is_dir():
                    shutil.rmtree(entry, ignore_errors=True)
                    n += 1
            except OSError:
                pass
        return n

    removed["uploads"] = _wipe(upload_dir)
    removed["outputs"] = _wipe(output_dir)
    removed["logs"] = _wipe(log_dir)

    if memory_path.exists():
        try:
            memory_path.unlink()
            removed["memory"] = True
        except OSError:
            pass

    # Sustainability stats live next to memory.json — wipe them too.
    stats_path = memory_path.with_name("memory_stats.json")
    if stats_path.exists():
        try:
            stats_path.unlink()
        except OSError:
            pass

    if consent_path.exists():
        try:
            consent_path.unlink()
            removed["consent"] = True
        except OSError:
            pass

    return removed
