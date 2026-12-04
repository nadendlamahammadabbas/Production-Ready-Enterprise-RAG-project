"""Canonical core logging module (re-exports from src.monitoring.logger)."""

from src.monitoring.logger import configure_logging, get_logger

__all__ = ["configure_logging", "get_logger"]
