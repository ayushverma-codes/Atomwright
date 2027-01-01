"""Workspace storage (projects, runs, locks, atomic writes). Grows in Phase 2; atomic writes land first."""
from .atomic import atomic_write_text

__all__ = ["atomic_write_text"]
