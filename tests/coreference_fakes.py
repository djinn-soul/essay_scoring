"""Shared spaCy-like fakes for coreference tests."""

from __future__ import annotations

from dataclasses import dataclass, field


class FakeMorph:
    """Minimal morphology stub."""

    def __init__(self, data: dict[str, list[str]] | None = None) -> None:
        self.data = data or {}

    def get(self, key: str, default: list[str] | None = None) -> list[str]:
        return self.data.get(key, default or [])


@dataclass
class FakeSentence:
    """Minimal sentence span."""

    start: int
    end: int


@dataclass
class FakeToken:
    """Minimal spaCy-like token stub."""

    text: str
    lemma_: str
    pos_: str
    tag_: str
    dep_: str = ""
    ent_type_: str = ""
    ent_iob_: str = "O"
    i: int = 0
    idx: int = 0
    head: object | None = None
    children: list["FakeToken"] = field(default_factory=list)
    sent: FakeSentence | None = None
    morph: FakeMorph = field(default_factory=FakeMorph)
    subtree: list["FakeToken"] = field(default_factory=list)
    like_num: bool = False
    similarity_value: float = 0.0

    def __post_init__(self) -> None:
        if self.head is None:
            self.head = self
        if not self.subtree:
            self.subtree = [self]

    def similarity(self, other: "FakeToken") -> float:
        return self.similarity_value

    def __getitem__(self, index: int) -> "FakeToken":
        return self


class FakeDoc:
    """Minimal spaCy-like doc stub."""

    def __init__(self, tokens: list[FakeToken], sentences: list[FakeSentence]) -> None:
        self.tokens = tokens
        self._sents = sentences
        for token in tokens:
            token.sent = next((sentence for sentence in sentences if sentence.start <= token.i < sentence.end), sentences[0])

    @property
    def sents(self) -> list[FakeSentence]:
        return self._sents

    def __getitem__(self, index: int) -> FakeToken:
        return self.tokens[index]
