from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from temporal_memory.ids import stable_id
from temporal_memory.models import ParsedDocument, ParsedMessage

SECTION_RE = re.compile(r"^(?P<hashes>#{1,6})\s+(?P<title>.*)$")
EXPORTED_RE = re.compile(
    r"Exported on:\s*(?P<day>\d{1,2})/(?P<month>\d{1,2})/(?P<year>\d{4}),\s*"
    r"(?P<hour>\d{1,2}):(?P<minute>\d{2}):(?P<second>\d{2})"
)


def _exported_at(text: str, path: Path, timezone: str) -> datetime:
    match = EXPORTED_RE.search(text)
    if match:
        return datetime(
            int(match.group("year")),
            int(match.group("month")),
            int(match.group("day")),
            int(match.group("hour")),
            int(match.group("minute")),
            int(match.group("second")),
            tzinfo=ZoneInfo(timezone),
        )
    return datetime.fromtimestamp(path.stat().st_mtime, tz=ZoneInfo(timezone))


def parse_markdown(
    path: Path, document_id: str, timezone: str = "Asia/Kolkata"
) -> ParsedDocument:
    path = Path(path)
    text = path.read_text(encoding="utf-8", errors="replace")
    sent_at = _exported_at(text, path, timezone)

    sections: list[tuple[int, str, list[str]]] = []
    current: tuple[int, str, list[str]] | None = None
    for line in text.splitlines():
        heading = SECTION_RE.match(line)
        if heading:
            if current is not None:
                sections.append(current)
            current = (len(heading.group("hashes")), heading.group("title"), [])
        elif current is not None:
            current[2].append(line)
    if current is not None:
        sections.append(current)

    # A lone h1 is usually the export title; when h2+ sections exist, keep only
    # those. A document that only uses h1 still gets parsed as content.
    if any(level >= 2 for level, _, _ in sections):
        sections = [section for section in sections if section[0] >= 2]

    messages: list[ParsedMessage] = []
    for _, title, body_lines in sections:
        body = "\n".join(body_lines).strip()
        if not body:
            continue
        index = len(messages)
        messages.append(
            ParsedMessage(
                id=stable_id(
                    "msg", document_id, str(index), sent_at.isoformat(), "document", body
                ),
                source_order=index,
                sender="document",
                sent_at=sent_at,
                text=body,
                is_system=False,
            )
        )

    return ParsedDocument(
        id=document_id,
        file_name=path.name,
        source_type="markdown",
        conversation_id=path.stem,
        messages=tuple(messages),
        metadata={"parser": "markdown-v1", "timezone": timezone},
    )
