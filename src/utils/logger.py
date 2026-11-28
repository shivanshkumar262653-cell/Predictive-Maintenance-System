"""Centralised structured logger."""
import logging
import sys


def _build_logger() -> logging.Logger:
    log = logging.getLogger("pmis")
    if not log.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        log.addHandler(handler)
        log.setLevel(logging.INFO)
    return log


logger = _build_logger()
