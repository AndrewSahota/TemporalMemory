from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from temporal_memory.ids import stable_id
from temporal_memory.models import ParsedDocument, ParsedMessage

INLINE_RE = re.compile(
    r"^(?P<d1>\d{1,2})/(?P<d2>\d{1,2})/(?P<year>\d{2,4}),\s*"
    r"(?P<hour>\d{1,2}):(?P<minute>\d{2})(?::(?P<second>\d{2}))?\s*"
    r"[^A-Za-z0-9]*(?P<ampm>[AaPp]\.?[Mm]\.?)?\s*-\s*(?P<body>.*)$"
)
SECTION_DATE_RE = re.compile(
    r"^\s*---\s*(?P<d1>\d{1,2})/(?P<d2>\d{1,2})/(?P<year>\d{2,4})\s*---\s*$"
)
SECTION_MESSAGE_RE = re.compile(
    r"^\[(?P<hour>\d{1,2}):(?P<minute>\d{2})(?::(?P<second>\d{2}))?\s*"
    r"[^A-Za-z0-9]*(?P<ampm>[AaPp]\.?[Mm]\.?)?\]\s?(?P<body>.*)$"
)


@dataclass
class _Draft:
    sent_at: datetime
    sender: str | None
    text: str
    is_system: bool


def _year(raw: str) -> int:
    year = int(raw)
    if len(raw) == 2:
        year += 2000 if year <= 68 else 1900
    return year


def _date_from(payload: re.Match[str], order: str) -> date:
    first, second = int(payload.group("d1")), int(payload.group("d2"))
    day, month = (first, second) if order == "DMY" else (second, first)
    return date(_year(payload.group("year")), month, day)


def _detect_order(lines: list[str]) -> str:
    first_over_12 = False
    second_over_12 = False
    for line in lines:
        match = INLINE_RE.match(line) or SECTION_DATE_RE.match(line)
        if not match:
            continue
        if int(match.group("d1")) > 12:
            first_over_12 = True
        if int(match.group("d2")) > 12:
            second_over_12 = True
    if first_over_12 and not second_over_12:
        return "DMY"
    if second_over_12 and not first_over_12:
        return "MDY"
    return "DMY"


def _combine(day: date, payload: re.Match[str], timezone: ZoneInfo) -> datetime:
    hour = int(payload.group("hour"))
    minute = int(payload.group("minute"))
    second = int(payload.group("second") or 0)
    ampm = (payload.group("ampm") or "").lower().replace(".", "")
    if ampm:
        if hour == 12:
            hour = 0
        if ampm == "pm":
            hour += 12
    if hour > 23 or minute > 59 or second > 59:
        raise ValueError("invalid time in chat export")
    return datetime(day.year, day.month, day.day, hour, minute, second, tzinfo=timezone)


def _split_body(body: str) -> tuple[str | None, str, bool]:
    sender, separator, text = body.partition(": ")
    if separator and sender.strip():
        return sender.strip(), text, False
    return None, body, True


def parse_whatsapp(
    path: Path, document_id: str, timezone: str = "Asia/Kolkata", date_order: str = "auto"
) -> ParsedDocument:
    """Parse inline and sectioned WhatsApp exports.

    Date order is detected per file: Instagram exports are month-first, WhatsApp
    exports are day-first. A file whose dates are all ambiguous defaults to DMY.
    """
    path = Path(path)
    timezone_info = ZoneInfo(timezone)
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    order = _detect_order(lines) if date_order == "auto" else date_order.upper()
    if order not in {"DMY", "MDY"}:
        raise ValueError("date_order must be auto, DMY, or MDY")

    drafts: list[_Draft] = []
    current_date: date | None = None
    used_sections = False

    for line in lines:
        if not line.strip():
            continue

        section_date = SECTION_DATE_RE.match(line)
        if section_date:
            current_date = _date_from(section_date, order)
            used_sections = True
            continue

        inline = INLINE_RE.match(line)
        if inline:
            sent_at = _combine(_date_from(inline, order), inline, timezone_info)
            sender, text, is_system = _split_body(inline.group("body"))
            drafts.append(_Draft(sent_at, sender, text, is_system))
            continue

        section_message = SECTION_MESSAGE_RE.match(line)
        if section_message and current_date is not None:
            sent_at = _combine(current_date, section_message, timezone_info)
            sender, text, is_system = _split_body(section_message.group("body"))
            drafts.append(_Draft(sent_at, sender, text, is_system))
            continue

        if drafts:
            drafts[-1].text = f"{drafts[-1].text}\n{line}"

    messages = tuple(
        ParsedMessage(
            id=stable_id(
                "msg",
                document_id,
                str(index),
                draft.sent_at.isoformat(),
                draft.sender or "",
                draft.text,
            ),
            source_order=index,
            sender=draft.sender,
            sent_at=draft.sent_at,
            text=draft.text,
            is_system=draft.is_system,
        )
        for index, draft in enumerate(drafts)
    )

    return ParsedDocument(
        id=document_id,
        file_name=path.name,
        source_type="whatsapp",
        conversation_id=path.stem,
        messages=messages,
        metadata={
            "timezone": timezone,
            "date_order": order,
            "parser": "whatsapp-v1",
            "format": "sectioned" if used_sections else "inline",
        },
    )
