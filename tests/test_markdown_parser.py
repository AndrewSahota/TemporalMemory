from temporal_memory.parsers import parse_document
from temporal_memory.parsers.markdown import parse_markdown


def test_markdown_sections(tmp_path):
    path = tmp_path / "Understanding_1.md"
    path.write_text(
        "# Copy of Understanding\n\nExported on: 16/04/2026, 17:08:59\n\n"
        "## First\nAlpha\n\n## Second\nBeta\n",
        encoding="utf-8",
    )
    doc = parse_markdown(path, "doc-md")
    assert doc.source_type == "markdown"
    assert [m.text for m in doc.messages] == ["Alpha", "Beta"]
    assert doc.messages[0].sender == "document"
    assert doc.messages[0].sent_at.year == 2026


def test_markdown_h1_only_document_is_content(tmp_path):
    path = tmp_path / "Only.md"
    path.write_text("# Notes\nAlpha\n", encoding="utf-8")
    doc = parse_markdown(path, "doc-h1")
    assert [message.text for message in doc.messages] == ["Alpha"]


def test_dispatch_uses_source_type(tmp_path):
    path = tmp_path / "chat.txt"
    path.write_text("4/10/23, 9:16 AM - Bob: Hello\n", encoding="utf-8")
    doc = parse_document(path, "doc-txt", "whatsapp")
    assert doc.source_type == "whatsapp"
    assert doc.messages[0].sender == "Bob"
