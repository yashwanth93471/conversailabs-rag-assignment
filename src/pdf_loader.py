"""Parse judgment PDFs into per-page text records."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import fitz  # PyMuPDF


@dataclass(frozen=True)
class PageText:
    """Text of a single PDF page. `page` is 1-indexed, as humans read it."""

    doc: str    # original filename, e.g. "02_Maneka_Gandhi_vs_Union_of_India.pdf"
    case: str   # human-readable case name, e.g. "Maneka Gandhi vs Union of India"
    page: int
    text: str


_WHITESPACE = re.compile(r"[ \t]+")
_BLANK_LINES = re.compile(r"\n{3,}")
_PAGE_RANGE = re.compile(r"[_\-\s]*p?\d{3,6}\s*[-–]\s*p?\d{3,6}$", re.IGNORECASE)
_PAGE_RANGE_CAPTURE = re.compile(
    r"[_\-\s]*(p?\d{3,6}\s*[-–]\s*p?\d{3,6})$", re.IGNORECASE
)
_LEADING_INDEX = re.compile(r"^\d+[_\-\s]+")


def case_name_from_filename(filename: str) -> str:
    """'02_Maneka_Gandhi_vs_Union_of_India_p0683-p0794.pdf'
       -> 'Maneka Gandhi vs Union of India'

    Filenames carry the source reporter's page range as a suffix. It is
    stripped: it adds noise to every embedding and is not the page number
    we cite.
    """
    stem = Path(filename).stem
    stem = _PAGE_RANGE.sub("", stem)      # trailing range first
    stem = _LEADING_INDEX.sub("", stem)   # then the leading index
    return re.sub(r"[_\-]+", " ", stem).strip()


def page_range_from_filename(filename: str) -> str:
    """'..._p0683-p0794.pdf' -> 'p0683-p0794', or '' if absent."""
    match = _PAGE_RANGE_CAPTURE.search(Path(filename).stem)
    return match.group(1) if match else ""


def resolve_case_names(filenames: list[str]) -> dict[str, str]:
    """Map filename -> case name, disambiguating collisions with the page range.

    Two distinct judgments can share a derived name (e.g. the two Common
    Cause matters). Left unresolved, their embed_text prefixes are
    byte-identical and a citation cannot tell a reader which judgment it
    came from.
    """
    base = {f: case_name_from_filename(f) for f in filenames}
    counts: dict[str, int] = {}
    for name in base.values():
        counts[name] = counts.get(name, 0) + 1

    resolved: dict[str, str] = {}
    for filename, name in base.items():
        if counts[name] > 1:
            suffix = page_range_from_filename(filename)
            resolved[filename] = f"{name} [{suffix}]" if suffix else name
        else:
            resolved[filename] = name
    return resolved


def _normalise(raw: str) -> str:
    text = raw.replace("\r\n", "\n").replace("\xa0", " ")
    text = _WHITESPACE.sub(" ", text)
    text = _BLANK_LINES.sub("\n\n", text)
    return text.strip()


def load_pdf(path: Path, case: str | None = None) -> list[PageText]:
    """Return one PageText per non-empty page of a single PDF.

    `case` is the collision-resolved name from `resolve_case_names`. When
    omitted it falls back to the name derived from this filename alone.
    """
    try:
        document = fitz.open(path)
    except Exception as exc:  # corrupt / encrypted / not a PDF
        raise RuntimeError(f"Could not open {path.name}: {exc}") from exc

    if case is None:
        case = case_name_from_filename(path.name)
    pages: list[PageText] = []
    with document:
        for index, page in enumerate(document):
            text = _normalise(page.get_text("text"))
            if not text:
                continue  # blank or image-only page
            # index + 1: PyMuPDF is 0-indexed, PDF readers are 1-indexed.
            pages.append(PageText(doc=path.name, case=case, page=index + 1, text=text))
    return pages


def load_all(pdf_dir: Path) -> list[PageText]:
    """Load every PDF in a directory. Skips unreadable files with a warning."""
    files = sorted(pdf_dir.glob("*.pdf"))
    if not files:
        raise FileNotFoundError(f"No PDFs found in {pdf_dir.resolve()}")

    # Resolved once across the whole directory: a collision is only visible
    # when every filename is in hand.
    names = resolve_case_names([path.name for path in files])

    pages: list[PageText] = []
    for path in files:
        try:
            loaded = load_pdf(path, case=names[path.name])
        except RuntimeError as exc:
            print(f"  [skip] {exc}")
            continue
        if not loaded:
            print(f"  [warn] {path.name}: no extractable text (scanned?)")
            continue
        pages.extend(loaded)
        print(f"  [ok]   {path.name}: {len(loaded)} pages")
    return pages
