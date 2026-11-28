#!/usr/bin/env python
"""
Start the FastAPI backend server.

    python scripts/run_server.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import uvicorn
from src.utils.config import load_config

if __name__ == "__main__":
    cfg = load_config()["api"]
    uvicorn.run(
        "backend.main:app",
        host=cfg["host"],
        port=cfg["port"],
        reload=True,
        log_level="info",
    )
