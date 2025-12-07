"""Document-specific chunking utilities.

Overview
========
Document-specific chunking tailors the segmentation process to the intrinsic
structure of an input file. Instead of slicing text with fixed rules, the
chunker below adapts to headings, bullets, tables, or other structural cues so
that meaningful sections remain intact. This improves retrieval and generation
quality for RAG workflows.

Advantages
----------
- Customizable: adapts to legal, financial, or technical document formats.
- Preserves semantic context by keeping logically related spans together.
- Improved retrieval accuracy because natural document divisions are honored.

Disadvantages
-------------
- Complex implementation that must understand each format.
- Time-consuming because every document family may need its own heuristic
  tuning.
- Often depends on preprocessing via PDF/markdown parsers before chunking.

Best Use Cases
--------------
- Legal contracts that must respect clause boundaries.
- Technical manuals with multi-level section hierarchies.
- Reports that mix tables, charts, and narrative analysis.
- Multimedia or code-heavy documents that embed snippets alongside prose.

Implementation Notes
--------------------
- Uses lightweight NLP heuristics to tag headings, tables, bullets, and code
  fences.
- Can optionally load a SentenceTransformer model to score semantic similarity
  when structure is ambiguous, creating higher quality splits.
- Leverages ``PyPDF2`` for PDF extraction and raw markdown parsing for ``.md``
  documents.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, List, Optional, Sequence

from .hybrid_chunking import Chunk

try:  # Optional dependency for PDF parsing
    from PyPDF2 import PdfReader
except ImportError:  # pragma: no cover - optional path
    PdfReader = None

try:  # Optional dependency for semantic similarity
    from sentence_transformers import SentenceTransformer
except ImportError:  # pragma: no cover - optional path
    SentenceTransformer = None


@dataclass
class StructuredElement:
    """Intermediate representation for detected document elements."""

    kind: str
    text: str
    level: int = 0
    page: Optional[int] = None
    line_start: Optional[int] = None
    line_end: Optional[int] = None
    metadata: dict = field(default_factory=dict)


class DocumentChunker:
    """Chunk documents by respecting their native structure and semantics."""

    def __init__(
        self,
        max_chars: int = 1200,
        min_chars: int = 280,
        overlap: int = 120,
        enable_embeddings: bool = False,
        embed_model_name: str = "all-MiniLM-L6-v2",
        semantic_similarity_threshold: float = 0.65,
    ) -> None:
        self.max_chars = max_chars
        self.min_chars = min_chars
        self.overlap = overlap
        self.enable_embeddings = enable_embeddings
        self.semantic_similarity_threshold = semantic_similarity_threshold
        self.embedder = None

        if self.enable_embeddings:
            if SentenceTransformer is None:  # pragma: no cover - optional path
                raise ImportError(
                    "sentence-transformers is required when enable_embeddings is True"
                )
            self.embedder = SentenceTransformer(embed_model_name)

    def chunk_file(self, file_path: str) -> List[Chunk]:
        """Chunk a PDF or Markdown file path into structure-aware spans."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        suffix = path.suffix.lower()
        if suffix == ".pdf":
            elements = self._load_pdf_elements(path)
        elif suffix in {".md", ".markdown"}:
            elements = self._load_markdown_elements(path)
        else:
            raise ValueError(
                "Unsupported file type. Provide a .pdf or .md document."
            )

        normalized_elements = list(self._normalize_elements(elements))
        return self._elements_to_chunks(normalized_elements, source=str(path))

    # ------------------------------------------------------------------
    # Loading and detection
    # ------------------------------------------------------------------
    def _load_pdf_elements(self, path: Path) -> List[StructuredElement]:
        if PdfReader is None:
            raise ImportError("PyPDF2 is required to process PDF documents")

        reader = PdfReader(str(path))
        elements: List[StructuredElement] = []
        for page_index, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            base_meta = {
                "source_type": "pdf",
                "page": page_index,
                "file_ext": ".pdf",
            }
            elements.extend(
                self._tag_lines(
                    lines=page_text.splitlines(),
                    is_markdown=False,
                    base_meta=base_meta,
                )
            )
        return elements

    def _load_markdown_elements(self, path: Path) -> List[StructuredElement]:
        text = path.read_text(encoding="utf-8")
        base_meta = {
            "source_type": "markdown",
            "page": 1,
            "file_ext": path.suffix.lower(),
        }
        return self._tag_lines(text.splitlines(), is_markdown=True, base_meta=base_meta)

    def _tag_lines(
        self,
        lines: Sequence[str],
        is_markdown: bool,
        base_meta: dict,
    ) -> List[StructuredElement]:
        elements: List[StructuredElement] = []
        buffer: List[str] = []
        buffer_kind: Optional[str] = None
        buffer_level = 0
        buffer_start = 1
        inside_code_block = False

        def flush(last_line: int) -> None:
            nonlocal buffer, buffer_kind, buffer_level, buffer_start
            if not buffer:
                return
            text = "\n".join(buffer).rstrip()
            if not text:
                buffer = []
                buffer_kind = None
                return
            meta = {**base_meta}
            meta.update({
                "line_start": buffer_start,
                "line_end": last_line,
            })
            elements.append(
                StructuredElement(
                    kind=buffer_kind or "paragraph",
                    text=text,
                    level=buffer_level,
                    page=base_meta.get("page"),
                    line_start=buffer_start,
                    line_end=last_line,
                    metadata=meta,
                )
            )
            buffer = []
            buffer_kind = None

        for idx, raw_line in enumerate(lines, start=1):
            classification = self._classify_line(
                raw_line,
                is_markdown=is_markdown,
                inside_code=inside_code_block,
            )
            kind = classification["kind"]

            if kind == "blank":
                flush(idx)
                continue

            if kind == "code_fence_open":
                flush(idx - 1)
                inside_code_block = True
                buffer_kind = "code"
                buffer_level = 0
                buffer_start = idx
                buffer.append(raw_line.rstrip())
                continue

            if kind == "code_fence_close":
                buffer.append(raw_line.rstrip())
                flush(idx)
                inside_code_block = False
                continue

            if kind == "heading":
                flush(idx - 1)
                meta = {**base_meta}
                meta.update(
                    {
                        "line_start": idx,
                        "line_end": idx,
                        "header_text": classification.get("header_text"),
                    }
                )
                elements.append(
                    StructuredElement(
                        kind="heading",
                        text=classification.get("text", raw_line.strip()),
                        level=classification.get("level", 1),
                        page=base_meta.get("page"),
                        line_start=idx,
                        line_end=idx,
                        metadata=meta,
                    )
                )
                continue

            line_text = classification.get("text", raw_line.rstrip())
            level = classification.get("level", 0)

            if buffer_kind not in (None, kind):
                flush(idx - 1)

            if not buffer:
                buffer_kind = kind
                buffer_level = level
                buffer_start = idx
            buffer.append(line_text)

        flush(len(lines))
        return elements

    def _classify_line(
        self,
        line: str,
        is_markdown: bool,
        inside_code: bool,
    ) -> dict:
        stripped = line.rstrip()
        bare = stripped.strip()

        if inside_code:
            if bare.startswith("```"):
                return {"kind": "code_fence_close"}
            return {"kind": "code", "text": stripped}

        if not bare:
            return {"kind": "blank"}

        if is_markdown and bare.startswith("```"):
            return {"kind": "code_fence_open"}

        if is_markdown and bare.startswith("#"):
            level = len(bare) - len(bare.lstrip("#"))
            header_text = bare.lstrip("#").strip()
            return {
                "kind": "heading",
                "level": max(level, 1),
                "text": stripped,
                "header_text": header_text or stripped,
            }

        if re.match(r"^[A-Z0-9][A-Z0-9 .:/-]{3,}$", bare):
            # Treat all-caps lines in PDFs as headings.
            return {
                "kind": "heading",
                "level": 1,
                "text": bare,
                "header_text": bare.title(),
            }

        if bare[0:1] in {"-", "*", "+"}:
            return {"kind": "bullet", "text": stripped}

        if re.match(r"^\d+[\.)]", bare):
            return {"kind": "bullet", "text": stripped}

        if "|" in bare and bare.count("|") >= 2:
            return {"kind": "table", "text": stripped}

        if "\u2022" in bare:
            # Bullet character detected in extracted PDFs.
            cleaned = bare.replace("\u2022", "-")
            return {"kind": "bullet", "text": cleaned}

        return {"kind": "paragraph", "text": stripped}

    # ------------------------------------------------------------------
    # Normalization and chunking
    # ------------------------------------------------------------------
    def _normalize_elements(
        self, elements: Iterable[StructuredElement]
    ) -> Iterator[StructuredElement]:
        for element in elements:
            text = element.text.strip()
            if not text:
                continue
            if len(text) <= self.max_chars:
                yield element
                continue
            for segment in self._semantic_split_block(text):
                if not segment:
                    continue
                yield StructuredElement(
                    kind=element.kind,
                    text=segment,
                    level=element.level,
                    page=element.page,
                    line_start=element.line_start,
                    line_end=element.line_end,
                    metadata={**element.metadata, "split_from": element.kind},
                )

    def _semantic_split_block(self, text: str) -> List[str]:
        sentences = self._sentence_tokenize(text)
        if not sentences:
            return [text]

        vectors = None
        if self.enable_embeddings and self.embedder is not None:
            vectors = self.embedder.encode(sentences)

        segments: List[str] = []
        buffer: List[str] = []
        buffer_len = 0
        last_vector_idx: Optional[int] = None

        for idx, sentence in enumerate(sentences):
            cleaned = sentence.strip()
            if not cleaned:
                continue
            candidate_len = len(cleaned) + 1  # Account for a space
            similarity_break = False

            if (
                vectors is not None
                and buffer
                and last_vector_idx is not None
            ):
                similarity = self._cosine_similarity(
                    vectors[last_vector_idx],
                    vectors[idx],
                )
                similarity_break = similarity < self.semantic_similarity_threshold

            exceeds_limit = buffer and buffer_len + candidate_len > self.max_chars
            if (similarity_break and buffer_len >= self.min_chars) or exceeds_limit:
                segments.append(" ".join(buffer).strip())
                buffer = []
                buffer_len = 0

            buffer.append(cleaned)
            buffer_len += candidate_len
            last_vector_idx = idx

        if buffer:
            segments.append(" ".join(buffer).strip())

        return segments or [text]

    def _sentence_tokenize(self, text: str) -> List[str]:
        pattern = r"(?<=[.!?])\s+"
        splits = re.split(pattern, text)
        return [segment.strip() for segment in splits if segment.strip()]

    def _cosine_similarity(self, vec_a, vec_b) -> float:
        dot = sum(a * b for a, b in zip(vec_a, vec_b))
        norm_a = math.sqrt(sum(a * a for a in vec_a))
        norm_b = math.sqrt(sum(b * b for b in vec_b))
        if not norm_a or not norm_b:
            return 0.0
        return dot / (norm_a * norm_b)

    def _elements_to_chunks(
        self,
        elements: Sequence[StructuredElement],
        source: str,
    ) -> List[Chunk]:
        chunks: List[Chunk] = []
        buffer: List[str] = []
        buffer_meta: List[dict] = []
        heading_path: List[str] = []
        current_start = 0
        current_len = 0

        def flush(force: bool = False) -> None:
            nonlocal buffer, buffer_meta, current_start, current_len
            if not buffer:
                return
            if not force and current_len < self.min_chars and chunks:
                return
            text = "\n".join(buffer).strip()
            if not text:
                buffer = []
                buffer_meta = []
                current_len = 0
                return
            chunk_metadata = self._build_chunk_metadata(
                buffer_meta,
                heading_path,
                source,
            )
            chunk = Chunk(
                content=text,
                start_index=current_start,
                end_index=current_start + len(text),
                header=heading_path[-1] if heading_path else None,
                level=len(heading_path),
                chunk_type="document_specific",
                metadata=chunk_metadata,
            )
            chunks.append(chunk)

            if self.overlap > 0 and text:
                overlap_text = text[-self.overlap :]
                buffer = [overlap_text]
                buffer_meta = [{"element_type": "overlap"}]
                current_len = len(overlap_text)
                current_start = max(chunk.end_index - len(overlap_text), 0)
            else:
                buffer = []
                buffer_meta = []
                current_len = 0
                current_start = chunk.end_index

        for element in elements:
            if element.kind == "heading":
                heading_label = (
                    element.metadata.get("header_text")
                    or element.text.strip("# ")
                    or element.text
                )
                if element.level > 0:
                    heading_path = heading_path[: element.level - 1]
                heading_path.append(heading_label)

            rendered = element.text.strip()
            if not rendered:
                continue
            addition = rendered + "\n"
            addition_len = len(addition)

            if buffer and current_len + addition_len > self.max_chars:
                flush(force=True)

            buffer.append(rendered)
            buffer_meta.append(
                {
                    **element.metadata,
                    "element_type": element.kind,
                    "level": element.level,
                }
            )
            current_len += addition_len
        flush(force=True)
        return chunks

    def _build_chunk_metadata(
        self,
        buffer_meta: Sequence[dict],
        heading_path: Sequence[str],
        source: str,
    ) -> dict:
        pages = sorted({meta.get("page") for meta in buffer_meta if meta.get("page")})
        element_types = sorted(
            {meta.get("element_type") for meta in buffer_meta if meta.get("element_type")}
        )
        return {
            "source_file": source,
            "element_types": element_types,
            "structure_path": heading_path[-3:],
            "pages": pages,
            "document_specific": True,
        }


def chunk_document(file_path: str, **kwargs) -> List[Chunk]:
    """Convenience helper mirroring :class:`DocumentChunker` usage."""
    return DocumentChunker(**kwargs).chunk_file(file_path)
