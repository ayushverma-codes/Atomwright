"""HTTP API: app factory, error envelope, request context, routes (MERGE_CONTRACT §3)."""
from .app import create_app
from .errors import ApiError

__all__ = ["ApiError", "create_app"]
