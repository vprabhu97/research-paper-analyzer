#!/usr/bin/env python3
"""
run.py
------
Convenience entrypoint. Starts the server and opens the browser automatically.

Usage:
    python run.py
"""

import time
import threading
import webbrowser
import nest_asyncio

from app.main import run_server

if __name__ == "__main__":
    nest_asyncio.apply()

    server_thread = threading.Thread(target=run_server, daemon=True)
    server_thread.start()

    time.sleep(2)
    webbrowser.open("http://127.0.0.1:8000")

    print("=" * 50)
    print("🔬 Research Paper Analyzer & Comparator")
    print("   Running at: http://127.0.0.1:8000")
    print("   Press Ctrl+C to stop.")
    print("=" * 50)

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nServer stopped.")
