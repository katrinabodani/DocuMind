"""
Entry point — one command to start the server.
Usage: python run.py
"""

import sys
import webbrowser
import threading
import uvicorn


def open_browser():
    """Open browser after a short delay to let the server start."""
    import time
import utils.transport
import utils.session
    time.sleep(1.5)
    webbrowser.open("http://localhost:8000")


if __name__ == "__main__":
    # Open browser in background
    threading.Thread(target=open_browser, daemon=True).start()

    print("\n  DocuMind — Agentic OCR-to-Word")
    print("  ──────────────────────────────")
    print("  Server starting at http://localhost:8000")
    print("  Press Ctrl+C to stop\n")

    uvicorn.run(
        "backend.main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info",
    )
