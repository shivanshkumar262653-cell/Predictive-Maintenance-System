#!/usr/bin/env python
"""
Training Script
================
Prepares data, trains the ANN, evaluates it, and saves everything.
Run from the project root:

    python scripts/train.py
"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.trainer import ModelTrainer
from src.utils.logger import logger


if __name__ == "__main__":
    logger.info("="*60)
    logger.info("Predictive Maintenance Intelligence System - Training")
    logger.info("DATA: SYNTHETIC (clearly labelled)")
    logger.info("="*60)
    trainer = ModelTrainer()
    metrics = trainer.run()
    logger.info("="*60)
    logger.info("FINAL TEST METRICS")
    for k, v in metrics.items():
        if isinstance(v, float):
            logger.info("  %-20s %s", k, round(v, 4))
    logger.info("="*60)
    logger.info("Model saved. Run 'python scripts/run_server.py' to start the API.")
