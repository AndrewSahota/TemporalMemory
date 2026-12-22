from __future__ import annotations

import hashlib


def stable_id(prefix: str, *parts: str) -> str:
    """Deterministic identifier from parts, safe to recompute on re-import."""
    digest = hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()
    return f"{prefix}-{digest[:24]}"
