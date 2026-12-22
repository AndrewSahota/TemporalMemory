import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from temporal_memory.parsers.whatsapp import parse_whatsapp

TZ = ZoneInfo("Asia/Kolkata")


def write(tmp_path, body):
    path = tmp_path / "chat.txt"
    path.write_text(body, encoding="utf-8")
    return path


def test_parses_dmy_date(tmp_path):
    path = write(tmp_path, "4/10/23, 9:16 AM - Bob: Hello\n")
    doc = parse_whatsapp(path, "doc-test")
    assert doc.messages[0].sent_at == datetime(2023, 10, 4, 9, 16, tzinfo=TZ)
    assert doc.messages[0].sender == "Bob"
    assert doc.messages[0].text == "Hello"


def test_normalizes_unicode_time(tmp_path):
    path = write(tmp_path, "12/04/2025, 2:27\ufffd?_\u202fpm - Alice: Hi\n")
    doc = parse_whatsapp(path, "doc-test")
    assert doc.messages[0].sent_at == datetime(2025, 4, 12, 14, 27, tzinfo=TZ)


def test_multiline_message(tmp_path):
    path = write(tmp_path, "4/10/23, 9:16 AM - Bob: First line\nsecond line\n")
    doc = parse_whatsapp(path, "doc-test")
    assert doc.messages[0].text == "First line\nsecond line"


def test_system_message(tmp_path):
    path = write(
        tmp_path,
        "4/10/23, 9:16 AM - Messages and calls are end-to-end encrypted.\n"
        "4/10/23, 9:17 AM - Alice: Hello\n",
    )
    doc = parse_whatsapp(path, "doc-test")
    assert doc.messages[0].is_system is True
    assert doc.messages[0].sender is None
    assert doc.messages[1].sender == "Alice"


def test_detects_mdy_when_second_field_exceeds_twelve(tmp_path):
    path = write(
        tmp_path,
        "4/10/23, 9:16 AM - A: first\n"
        "4/15/23, 9:17 AM - A: second\n",
    )
    doc = parse_whatsapp(path, "doc-test")
    assert doc.messages[0].sent_at == datetime(2023, 4, 10, 9, 16, tzinfo=TZ)
    assert doc.messages[1].sent_at == datetime(2023, 4, 15, 9, 17, tzinfo=TZ)
    assert doc.metadata["date_order"] == "MDY"


def test_sectioned_export_with_date_separator(tmp_path):
    path = write(
        tmp_path,
        "\n--- 21/03/2024 ---\n\n"
        "[2:41\ufffd?_\u202fpm] Messages and calls are end-to-end encrypted.\n"
        "[2:42\ufffd?_\u202fpm] Bob: Hello\n",
    )
    doc = parse_whatsapp(path, "doc-test")
    assert len(doc.messages) == 2
    assert doc.messages[0].is_system is True
    assert doc.messages[1].sender == "Bob"
    assert doc.messages[1].sent_at == datetime(2024, 3, 21, 14, 42, tzinfo=TZ)


REAL_PROTOTYPE = Path(__file__).parent.parent / "data" / "inbox" / "sample_chat.txt"


@pytest.mark.integration
@pytest.mark.skipif(
    os.environ.get("RUN_PARSER_INTEGRATION") != "1" or not REAL_PROTOTYPE.exists(),
    reason="set RUN_PARSER_INTEGRATION=1 and place the real exports in data/inbox",
)
def test_real_prototype_file():
    doc = parse_whatsapp(REAL_PROTOTYPE, "doc-real")
    assert len(doc.messages) > 100
    assert all(message.sent_at and message.sent_at.tzinfo for message in doc.messages)
    assert all(message.sender for message in doc.messages if not message.is_system)
