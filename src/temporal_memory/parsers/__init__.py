from __future__ import annotations

from pathlib import Path

from temporal_memory.models import ParsedDocument
from temporal_memory.parsers.markdown import parse_markdown
from temporal_memory.parsers.whatsapp import parse_whatsapp


def parse_document(
    path: Path, document_id: str, source_type: str, timezone: str = "Asia/Kolkata"
) -> ParsedDocument:
    """Dispatch on the stored source type; never guess from the file name."""
    if source_type == "whatsapp":
        return parse_whatsapp(path, document_id, timezone)
    if source_type == "markdown":
        return parse_markdown(path, document_id, timezone)
    raise ValueError(f"unsupported source type: {source_type}")
