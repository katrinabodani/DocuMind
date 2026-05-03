"""
Intelligence module — all OpenAI / GPT-4o calls.
Two calls: analyze_image (structured JSON) and produce_markdown.
"""

import base64
import json
from pathlib import Path
from openai import OpenAI


def _get_client() -> OpenAI:
    return OpenAI()


def _encode_image(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def analyze_image(image_path: str) -> dict:
    """Call GPT-4o vision to analyze an image and return structured metadata.

    Returns:
        {
            "doc_type": str,          # e.g. "handwritten_notes", "letter", "simple_text"
            "has_equations": bool,
            "has_tables": bool,
            "has_diagrams": bool,
            "has_multiple_columns": bool,
            "estimated_difficulty": str,  # "easy", "medium", "hard"
            "language": str,
            "description": str,       # Brief description of content
            "special_instructions": str  # Hints for the produce_markdown call
        }
    """
    client = _get_client()
    b64 = _encode_image(image_path)

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a document analysis expert. Analyze the image and return "
                    "ONLY valid JSON with these exact keys: doc_type, has_equations, "
                    "has_tables, has_diagrams, has_multiple_columns, estimated_difficulty, "
                    "language, description, special_instructions. "
                    "doc_type should be one of: handwritten_notes, printed_text, letter, "
                    "simple_text, scientific_document, mixed. "
                    "estimated_difficulty: easy, medium, or hard. "
                    "special_instructions: advice for accurate transcription."
                ),
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "high"},
                    },
                    {"type": "text", "text": "Analyze this document image. Return JSON only."},
                ],
            },
        ],
        max_tokens=500,
        temperature=0,
    )

    raw = response.choices[0].message.content.strip()
    # Strip markdown code fences if present
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1] if "\n" in raw else raw[3:]
        if raw.endswith("```"):
            raw = raw[:-3]
        raw = raw.strip()

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {
            "doc_type": "unknown",
            "has_equations": False,
            "has_tables": False,
            "has_diagrams": False,
            "has_multiple_columns": False,
            "estimated_difficulty": "medium",
            "language": "English",
            "description": "Could not parse analysis response.",
            "special_instructions": raw[:200],
        }


def produce_markdown(
    image_path: str,
    analysis: dict,
    tesseract_text: str = "",
) -> dict:
    """Call GPT-4o vision to produce Markdown transcription of the image.

    Uses analysis metadata to guide transcription quality.
    Annotates low-confidence regions with <!-- LOW_CONFIDENCE: ... --> comments.

    Returns:
        {
            "markdown": str,
            "low_confidence_regions": list[str],
            "notes": str
        }
    """
    client = _get_client()
    b64 = _encode_image(image_path)

    system_prompt = (
        "You are an expert document transcriber. Convert the handwritten/printed content "
        "in this image to clean, well-structured Markdown.\n\n"
        "Rules:\n"
        "- Preserve document structure: headings (#, ##), lists, paragraphs.\n"
        "- Render mathematical and chemical equations as LaTeX using $...$ (inline) or $$...$$ (block).\n"
        "- Render tables as Markdown tables.\n"
        "- For diagrams, drawings, charts, or sketches that cannot be represented as text, "
        "insert a marker WITH a normalized bounding box so the region can be cropped "
        "from the source image:\n"
        "    <!-- DIAGRAM: bbox=X,Y,W,H | [description of what the diagram shows] -->\n"
        "  where X, Y, W, H are decimal fractions of the image dimensions in [0.0, 1.0] "
        "(X,Y = top-left corner; W,H = width and height). "
        "Be generous — include 2-3% padding around the diagram. "
        "If you genuinely cannot estimate the bbox, omit it: "
        "<!-- DIAGRAM: [description] -->\n"
        "- If any region is hard to read or you are uncertain, wrap it in: "
        "<!-- LOW_CONFIDENCE: [your best guess] -->\n"
        "- Use bold (**text**) for headings or emphasized text in the original.\n"
        "- Use color indicators where the original uses colored text: "
        "mark section headers that appear in red/colored ink with ## or ### headings.\n"
        "- Do NOT add content that is not in the image.\n"
        "- Do NOT explain what you're doing — just output the Markdown.\n"
    )

    context_parts = []
    if analysis.get("special_instructions"):
        context_parts.append(f"Analysis hints: {analysis['special_instructions']}")
    if analysis.get("has_equations"):
        context_parts.append("This document contains equations — render them as LaTeX.")
    if analysis.get("has_multiple_columns"):
        context_parts.append("This document has multiple columns — transcribe left column first, then right.")
    if tesseract_text:
        context_parts.append(
            f"Tesseract OCR produced this rough text (use as a reference, not as ground truth):\n"
            f"---\n{tesseract_text[:1500]}\n---"
        )

    user_text = "Transcribe this document image to Markdown."
    if context_parts:
        user_text += "\n\n" + "\n".join(context_parts)

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "high"},
                    },
                    {"type": "text", "text": user_text},
                ],
            },
        ],
        max_tokens=4096,
        temperature=0,
    )

    markdown = response.choices[0].message.content.strip()

    # Strip markdown code fences if GPT wrapped the output
    if markdown.startswith("```markdown"):
        markdown = markdown[len("```markdown"):].strip()
    if markdown.startswith("```"):
        markdown = markdown[3:].strip()
    if markdown.endswith("```"):
        markdown = markdown[:-3].strip()

    # Extract low-confidence regions
    import re
    low_conf = re.findall(r"<!-- LOW_CONFIDENCE: (.+?) -->", markdown)

    return {
        "markdown": markdown,
        "low_confidence_regions": low_conf,
        "notes": f"Transcribed {analysis.get('doc_type', 'unknown')} document. "
                 f"Found {len(low_conf)} uncertain region(s).",
    }
