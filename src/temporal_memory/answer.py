from __future__ import annotations

import re

from temporal_memory.llm import ChatClient
from temporal_memory.models import AnswerResult, Citation, Passage

INSUFFICIENT_EVIDENCE = "I don't have enough evidence to answer that."
CITATION_RE = re.compile(r"\[(\d+)\]")
RETRY_INSTRUCTION = (
    "Your previous answer failed citation validation. "
    "Cite every factual sentence using the numbered passages."
)

SYSTEM_RULES = f"""Use only the evidence passages.
Every factual sentence needs a [n] citation.
Do not use outside knowledge.
Do not invent dates, feelings, or events.
If the evidence is insufficient, reply exactly with: {INSUFFICIENT_EVIDENCE}
Keep names and original Hinglish phrases."""


class CitationError(RuntimeError):
    pass


def parse_citation_indices(answer: str, passage_count: int) -> list[int]:
    indices: list[int] = []
    for match in CITATION_RE.finditer(answer):
        index = int(match.group(1))
        if index < 1 or index > passage_count:
            raise CitationError(f"citation [{index}] is outside 1..{passage_count}")
        if index not in indices:
            indices.append(index)
    return indices


def build_answer_prompt(
    question: str, passages: list[Passage], max_passages: int = 10
) -> list[dict[str, str]]:
    lines = []
    for index, passage in enumerate(passages[:max_passages], start=1):
        lines.append(
            f"[{index}] ({passage.timestamp or 'unknown-time'}, "
            f"{passage.sender or 'unknown-sender'}, "
            f"{passage.document_id or 'unknown-document'}) {passage.text}"
        )
    user = f"Question: {question}\n\nEvidence:\n" + "\n".join(lines)
    return [
        {"role": "system", "content": SYSTEM_RULES},
        {"role": "user", "content": user},
    ]


def _validated_result(answer: str, passages: list[Passage]) -> AnswerResult:
    if answer.strip() == INSUFFICIENT_EVIDENCE:
        return AnswerResult(
            answer=INSUFFICIENT_EVIDENCE, citations=(), passages=tuple(passages)
        )

    indices = parse_citation_indices(answer, len(passages))
    if not indices:
        raise CitationError("answer has no citations")

    citations = []
    for index in indices:
        passage = passages[index - 1]
        citations.append(
            Citation(
                index=index,
                passage_id=passage.id,
                message_id=passage.message_ids[0] if passage.message_ids else None,
                document_id=passage.document_id,
                timestamp=passage.timestamp,
                sender=passage.sender,
                quote=passage.quote,
                file_name=passage.file_name,
            )
        )
    return AnswerResult(
        answer=answer, citations=tuple(citations), passages=tuple(passages)
    )


async def answer_question(
    question: str,
    passages: list[Passage],
    chat_client: ChatClient,
    max_passages: int = 10,
) -> AnswerResult:
    if not passages:
        return AnswerResult(
            answer=INSUFFICIENT_EVIDENCE, citations=(), passages=()
        )

    selected = passages[:max_passages]
    messages = build_answer_prompt(question, selected, max_passages)
    answer = await chat_client.complete(messages)
    try:
        return _validated_result(answer, selected)
    except CitationError:
        retry_messages = [
            *messages,
            {"role": "user", "content": RETRY_INSTRUCTION},
        ]
        answer = await chat_client.complete(retry_messages)
        return _validated_result(answer, selected)
