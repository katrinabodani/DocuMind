"""
Test both pipelines against all images in Data/.
Saves results to test_outputs/ for slide evidence.
"""

import os
import sys
import json
import shutil
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

from backend.baseline import run_baseline
from backend.agent import run_agent

DATA_DIR = (Path(__file__).parent.parent / "Data").resolve()
OUTPUT_DIR = (Path(__file__).parent / "test_outputs").resolve()
OUTPUT_DIR.mkdir(exist_ok=True)

images = sorted(DATA_DIR.glob("*.jpeg")) + sorted(DATA_DIR.glob("*.jpg")) + sorted(DATA_DIR.glob("*.png"))

results = []

for i, img_path in enumerate(images, 1):
    print(f"\n{'='*60}")
    print(f"[{i}/{len(images)}] {img_path.name}")
    print(f"{'='*60}")

    # ── Baseline ──
    print("  Running baseline...")
    try:
        baseline = run_baseline(str(img_path), str(OUTPUT_DIR))
        baseline_status = f"{baseline['word_count']} words"
    except Exception as e:
        baseline = {"text": "", "word_count": 0, "docx_path": ""}
        baseline_status = f"ERROR: {str(e)}"
    print(f"  Baseline: {baseline_status}")

    # ── Agent ──
    print("  Running agent...")
    try:
        def log_cb(entry):
            print(f"    [{entry['step']:>10}] {entry['decision'][:60]}")

        agent = run_agent(str(img_path), str(OUTPUT_DIR), log_callback=log_cb)
        agent_status = (
            f"score={agent['success_score']:.2f}, "
            f"md={len(agent['markdown'])} chars, "
            f"review={'YES' if agent['needs_review'] else 'no'}, "
            f"low_conf={len(agent['low_confidence_regions'])}"
        )
    except Exception as e:
        agent = {"markdown": "", "success_score": 0, "needs_review": True,
                 "low_confidence_regions": [], "docx_path": "", "run_id": "error"}
        agent_status = f"ERROR: {str(e)[:80]}"
    print(f"  Agent: {agent_status}")

    results.append({
        "filename": img_path.name,
        "baseline_words": baseline.get("word_count", 0),
        "baseline_docx": Path(baseline.get("docx_path", "")).name if baseline.get("docx_path") else "none",
        "agent_score": agent.get("success_score", 0),
        "agent_md_length": len(agent.get("markdown", "")),
        "agent_needs_review": agent.get("needs_review", True),
        "agent_low_conf": len(agent.get("low_confidence_regions", [])),
        "agent_run_id": agent.get("run_id", ""),
        "agent_docx": Path(agent.get("docx_path", "")).name if agent.get("docx_path") else "none",
    })

# ── Summary ──
print(f"\n{'='*60}")
print("SUMMARY")
print(f"{'='*60}")
print(f"{'Filename':<55} {'Base':>5} {'Score':>6} {'Review':>7}")
print("-" * 80)
for r in results:
    print(f"{r['filename']:<55} {r['baseline_words']:>5} {r['agent_score']:>6.2f} {'YES' if r['agent_needs_review'] else 'no':>7}")

# Save summary JSON
with open(OUTPUT_DIR / "test_summary.json", "w") as f:
    json.dump(results, f, indent=2)

print(f"\nResults saved to {OUTPUT_DIR}/")
print(f"Logs in data/logs/")
