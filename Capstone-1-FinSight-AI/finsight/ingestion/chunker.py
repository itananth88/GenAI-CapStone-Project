"""Structure-aware chunking.

1. Split each page on markdown headings so a chunk never mixes two sections.
2. Keep tables whole (splitting a table destroys its meaning) and tag them type=table.
3. Recursively split long sections on paragraph -> line -> sentence boundaries
   with overlap, so no fact is cut in half.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

from finsight.ingestion.loaders import LoadedDocument

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)
TABLE_BLOCK_RE = re.compile(r"(?:^\|.*\|[ \t]*\n?){2,}", re.MULTILINE)
SEPARATORS = ["\n\n", "\n", ". ", " "]


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    metadata: dict = field(default_factory=dict)


def _split_recursive(text: str, size: int, overlap: int, seps: list[str] = SEPARATORS) -> list[str]:
    """[W1] TODO - Recursive character splitting (Module 6, Session 4: chunking strategies).

    Requirements (see tests/test_chunker.py):
      - If `text` fits in `size`, return [text] (or [] if empty).
      - Otherwise split on the FIRST separator in `seps` that occurs in the text
        (paragraph -> line -> sentence -> word) and greedily pack parts into pieces <= size.
      - A part that is itself longer than `size` must be split recursively with the remaining separators.
      - Consecutive pieces should share ~`overlap` characters so facts are not cut in half.
      - If no separator exists, fall back to a fixed-size sliding window.
      - Every returned piece must be <= size characters and stripped.
    """
    text = text.strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]

    if seps:
        sep = next((s for s in seps if s in text), None)
        if sep is not None:
            parts = [p for p in text.split(sep) if p.strip()]
            pieces: list[str] = []
            for part in parts:
                part = part.strip()
                if len(part) > size:
                    pieces.extend(_split_recursive(part, size, overlap, seps[1:]))
                elif pieces and len(pieces[-1]) + len(sep) + len(part) <= size:
                    pieces[-1] = (pieces[-1] + sep + part).strip()
                else:
                    pieces.append(part)
            if overlap > 0:
                overlapped: list[str] = []
                for i, piece in enumerate(pieces):
                    if i > 0:
                        tail = overlapped[-1][-overlap:].strip()
                        piece = (tail + sep + piece).strip()
                        if len(piece) > size:
                            piece = _split_recursive(piece, size, 0, seps[1:])[0] if seps[1:] else piece[-size:]
                    overlapped.append(piece)
                pieces = overlapped
            return [p.strip() for p in pieces if p.strip() and len(p.strip()) <= size]

    step = max(1, size - max(0, overlap))
    return [text[i : i + size].strip() for i in range(0, len(text), step) if text[i : i + size].strip()]


def _sections(text: str) -> list[tuple[str, str]]:
    """[W1] TODO - Split a page into (heading_path, body) pairs using markdown headings.

    Example: '## Financial Highlights' followed by '### Asset Quality' gives the heading path
    'Report > Financial Highlights > Asset Quality' for the text under it.
      - Use HEADING_RE. Keep a stack of (level, title); pop deeper-or-equal levels on a new heading.
      - Text before the first heading gets the heading path "".
      - Skip sections whose body is empty/whitespace.
      - If there are no headings at all, return [("", text)].
    """
    text = text.strip()
    if not text:
        return []
    matches = list(HEADING_RE.finditer(text))
    if not matches:
        return [("", text)]

    stack: list[tuple[int, str]] = []
    sections: list[tuple[str, str]] = []

    first_text = text[: matches[0].start()].strip()
    if first_text:
        sections.append(("", first_text))

    for i, match in enumerate(matches):
        level = len(match.group(1))
        title = match.group(2).strip()
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        body_start = match.end()
        body_end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[body_start:body_end].strip()
        if body:
            sections.append((" > ".join(title for _, title in stack), body))
    return sections


def chunk_document(doc: LoadedDocument, size: int = 900, overlap: int = 150) -> list[Chunk]:
    chunks: list[Chunk] = []

    def add(text: str, page: int, section: str, kind: str) -> None:
        # Prefix the section path so the embedding "knows" where the text came from.
        content = f"[{section}]\n{text}" if section else text
        cid = hashlib.sha1(f"{doc.doc_id}:{page}:{len(chunks)}:{text[:50]}".encode()).hexdigest()[:16]
        chunks.append(
            Chunk(
                chunk_id=cid,
                doc_id=doc.doc_id,
                text=content,
                metadata={
                    "doc_id": doc.doc_id,
                    "title": doc.title,
                    "source": doc.source,
                    "page": page,
                    "section": section,
                    "type": kind,
                },
            )
        )

    for page in doc.pages:
        for section, body in _sections(page.text):
            for table in TABLE_BLOCK_RE.findall(body):
                add(table.strip(), page.page, section, "table")
            prose = TABLE_BLOCK_RE.sub("\n", body)
            for piece in _split_recursive(prose, size, overlap):
                if len(piece) >= 40:  # drop stray fragments like lone headers/page numbers
                    add(piece, page.page, section, "text")
        for table in page.tables:
            add(table, page.page, "", "table")
    return chunks
