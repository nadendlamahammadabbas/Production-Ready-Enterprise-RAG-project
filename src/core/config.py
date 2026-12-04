"""Canonical core configuration module (re-exports Settings from src.config)."""

from src.config import Settings, get_settings

__all__ = ["Settings", "get_settings"]
