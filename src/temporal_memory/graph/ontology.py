from __future__ import annotations

from pydantic import BaseModel, Field


class Person(BaseModel):
    """A human participant in the archive.

    ``name`` is Graphiti's built-in entity name, so it must not be redeclared
    as a custom attribute (Graphiti rejects protected attribute names).
    """

    aliases: list[str] | None = Field(
        default=None,
        description="Other names, nicknames, or spellings used in the chats.",
    )
    role: str | None = Field(
        default=None, description="Explicit role or relationship to the owner, if stated."
    )


class Event(BaseModel):
    """A dated occurrence, plan, trip, exam, celebration, or conflict."""

    occurred_at: str | None = Field(
        default=None,
        description="Date or period explicitly stated in the episode; never inferred.",
    )
    description: str | None = Field(
        default=None, description="What happened, using only details in the episode."
    )
    participants: list[str] | None = Field(
        default=None, description="People explicitly involved in the event."
    )
    location: str | None = Field(
        default=None, description="Place explicitly named in the episode."
    )


class EmotionalState(BaseModel):
    """An explicitly expressed feeling, with its trigger and intensity.

    All attributes are optional: the entity name and the connecting fact carry
    the information, and a model must be able to omit anything it cannot state
    from the episode.
    """

    person: str | None = Field(
        default=None, description="Person who expressed the feeling."
    )
    feeling: str | None = Field(
        default=None, description="The emotion named or clearly expressed."
    )
    trigger: str | None = Field(
        default=None, description="What the episode says triggered the feeling."
    )
    intensity: str | None = Field(
        default=None, description="Stated intensity or the original wording describing it."
    )
    expressed: bool = Field(
        default=True, description="True when the feeling was stated by the person."
    )
    inferred: bool = Field(
        default=False,
        description="True only when the text strongly supports an unstated feeling.",
    )


class RelationshipDynamic(BaseModel):
    """A recurring pattern between people, such as pursuit/withdrawal."""

    participants: list[str] | None = Field(
        default=None, description="People involved in the dynamic."
    )
    pattern: str | None = Field(
        default=None, description="The recurring behavior or interaction pattern."
    )
    trigger: str | None = Field(
        default=None, description="Situation that tends to start the pattern."
    )
    effect: str | None = Field(
        default=None, description="Effect the pattern has on the people involved."
    )


class BehavioralPattern(BaseModel):
    """A repeated behavior with a trigger and effect."""

    person: str | None = Field(
        default=None, description="Person who performs the behavior, if specific."
    )
    trigger: str | None = Field(
        default=None, description="Situation that precedes the behavior."
    )
    effect: str | None = Field(
        default=None, description="Consequence or response the behavior produces."
    )


class Commitment(BaseModel):
    """A promise, plan, or obligation, with an owner and optional due date."""

    owner: str | None = Field(
        default=None, description="Person who made the commitment."
    )
    due_at: str | None = Field(
        default=None, description="Explicitly stated due date or deadline, if any."
    )
    status: str | None = Field(
        default=None, description="Stated status such as pending, done, or cancelled."
    )


class Conflict(BaseModel):
    """A disagreement or rupture, with a trigger and resolution if present."""

    participants: list[str] | None = Field(
        default=None, description="People involved in the conflict."
    )
    trigger: str | None = Field(
        default=None, description="What started the conflict, if stated."
    )
    resolution: str | None = Field(
        default=None, description="How it was resolved, if the episode says so."
    )


class Topic(BaseModel):
    """A recurring subject that connects events and people."""

    description: str | None = Field(
        default=None, description="What the topic covers in this archive."
    )


ENTITY_TYPES: dict[str, type[BaseModel]] = {
    "Person": Person,
    "Event": Event,
    "EmotionalState": EmotionalState,
    "RelationshipDynamic": RelationshipDynamic,
    "BehavioralPattern": BehavioralPattern,
    "Commitment": Commitment,
    "Conflict": Conflict,
    "Topic": Topic,
}

ONTOLOGY_INSTRUCTIONS = """
Extract a temporal relationship graph from personal chat messages.

Rules:
- Extract only what is explicitly supported by the episode.
- Never invent dates, feelings, or intentions.
- Use canonical person names; record aliases.
- Prefer specific, evidence-backed facts over generic summaries.
- Keep quotes short.
- Preserve the original language for Hinglish/Hindi phrases; do not translate names.
- Capture an EmotionalState whenever a person names or clearly expresses a feeling, even
  once — slang, Hinglish expressions, and emphatic reactions count (for example "I'm so
  done", "hyped", "stressed"). Distinguish an expressed emotion from an inferred one; set
  inferred=true only when the text strongly supports it.
- Create a Commitment for every promise, plan, offer, bet, or obligation, however informal
  ("I'll send it tomorrow", "let's meet Friday"); record the owner and any stated due date.
- Create a Conflict for any argument, disagreement, cold shoulder, or tension between
  people, even mild or joking-turned-serious.
- Create a RelationshipDynamic when an interaction pattern with a clear trigger and effect
  is visible in the episode (for example teasing, pursuit/withdrawal, avoidant behaviour);
  it does not need to have recurred yet. Create a BehavioralPattern the same way for a
  person's repeated behaviour with its trigger and effect.
- Capture commitments and conflicts with their source episode.
- Do not merge two different people with similar names without evidence.
""".strip()
