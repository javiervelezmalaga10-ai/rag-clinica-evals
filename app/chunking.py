"""Split markdown documents into section-level chunks with stable ids."""

import re
from dataclasses import asdict, dataclass
from pathlib import Path

from .text import slugify

MAX_CHARS = 900


@dataclass
class Chunk:
    id: str  # "<doc>#<section-slug>[-n]"
    doc: str
    title: str
    section: str
    text: str

    def to_dict(self) -> dict:
        return asdict(self)

    def for_embedding(self) -> str:
        return f"{self.title}. {self.section}. {self.text}"


def _split_long(text: str, limit: int = MAX_CHARS) -> list[str]:
    if len(text) <= limit:
        return [text]
    parts, current = [], ""
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        if current and len(current) + len(sentence) + 1 > limit:
            parts.append(current.strip())
            current = ""
        current += " " + sentence
    if current.strip():
        parts.append(current.strip())
    return parts


def chunk_markdown(doc: str, markdown: str) -> list[Chunk]:
    title_match = re.search(r"^# (.+)$", markdown, re.M)
    title = title_match.group(1).strip() if title_match else doc
    chunks: list[Chunk] = []
    for block in re.split(r"^## ", markdown, flags=re.M)[1:]:
        heading, _, body = block.partition("\n")
        body = " ".join(line.strip() for line in body.strip().splitlines() if line.strip())
        if not body:
            continue
        pieces = _split_long(body)
        for n, piece in enumerate(pieces):
            suffix = f"-{n + 1}" if len(pieces) > 1 else ""
            chunks.append(Chunk(f"{doc}#{slugify(heading)}{suffix}", doc, title, heading.strip(), piece))
    return chunks


def load_chunks(docs_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(Path(docs_dir).glob("*.md")):
        chunks.extend(chunk_markdown(path.stem, path.read_text(encoding="utf-8")))
    return chunks
