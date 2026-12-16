"""Resume text extraction (PDF / DOCX / TXT) and lightweight parsing."""
from __future__ import annotations

import io
import re
from pathlib import Path

from .skills import Vocabulary

_EXP = re.compile(r"(\d{1,2})(?:\.\d)?\s*\+?\s*(?:years?|yrs?)\s*(?:of\s+)?(?:professional\s+|relevant\s+|work\s+)?"
                  r"(?:experience|exp)\b", re.I)
_EDU = [
    (5, re.compile(r"\b(ph\.?\s?d|doctorate|master'?s?|m\.?\s?tech|m\.?\s?sc|mba|mca|m\.?\s?com|m\.s\.|m\.e\b|"
                   r"post\s?graduate)\b", re.I)),
    (4, re.compile(r"\b(bachelor'?s?|b\.?\s?tech|b\.?\s?sc|bca|b\.?\s?com|bba|b\.e\b|b\.e\.|undergraduate)\b", re.I)),
    (3, re.compile(r"\b(diploma|associate'?s?\s+degree|polytechnic|vocational|iti)\b", re.I)),
    (2, re.compile(r"\b(high\s+school|12th|hsc|10th|ssc|secondary\s+school)\b", re.I)),
]


def extract_text(data: bytes, filename: str) -> str:
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("Install pypdf to read PDF resumes: pip install pypdf") from e
        reader = PdfReader(io.BytesIO(data))
        return "\n".join((p.extract_text() or "") for p in reader.pages)
    if ext == ".docx":
        try:
            import docx
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("Install python-docx to read DOCX resumes: pip install python-docx") from e
        d = docx.Document(io.BytesIO(data))
        parts = [p.text for p in d.paragraphs]
        for t in d.tables:
            for row in t.rows:
                parts.append(" | ".join(c.text for c in row.cells))
        return "\n".join(parts)
    return data.decode("utf-8", errors="replace")


def read_resume_file(path: str | Path) -> str:
    p = Path(path)
    return extract_text(p.read_bytes(), p.name)


def parse_resume(text: str, vocab: Vocabulary) -> dict:
    zone = None
    for z, rx in _EDU:
        if rx.search(text):
            zone = z
            break
    yrs = [int(m.group(1)) for m in _EXP.finditer(text)]
    return {
        "skills": vocab.extract(text),
        "education_zone": zone,
        "years_experience": float(max(yrs)) if yrs else None,
        "n_chars": len(text),
    }
