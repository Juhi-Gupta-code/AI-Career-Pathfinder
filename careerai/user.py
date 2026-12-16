"""Turn raw user inputs (typed skills, resume, questionnaire, education) into a UserProfile."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from .resume_parser import parse_resume
from .skills import Vocabulary, implied_skills, normalize_phrase

LEVELS = {"beginner": 0.5, "basic": 0.5, "intermediate": 0.75, "advanced": 1.0, "expert": 1.0,
          "1": 0.4, "2": 0.55, "3": 0.7, "4": 0.85, "5": 1.0}
_LEVEL_RE = re.compile(r"^(.*?)\s*[:(\-]\s*(beginner|basic|intermediate|advanced|expert|[1-5])\s*\)?\s*$", re.I)
_SPLIT = re.compile(r"[,;|\n\r\t•·●▪◦]+")

EDUCATION_ZONES = {
    "high school": 2, "diploma / associate": 3, "bachelor's degree": 4, "master's / phd": 5,
}


@dataclass
class UserProfile:
    explicit: dict                      # skill key -> credit (what the user stated / resume shows)
    skills: dict                        # explicit + implied O*NET-level skills
    text: str = ""
    riasec: np.ndarray | None = None
    big5: np.ndarray | None = None
    holland_code: str = ""
    education_zone: int | None = None
    years_experience: float | None = None
    unknown_skills: list = field(default_factory=list)
    resume_skill_count: int = 0
    raw_skills: str = ""                # the skills exactly as typed, used for wording-based matching


def parse_skill_text(vocab: Vocabulary, text: str) -> tuple[dict, list]:
    """Parse "python, sql:advanced, machine learning (beginner)". Returns (key->credit, unrecognised items)."""
    out: dict[str, float] = {}
    unknown: list[str] = []
    for item in _SPLIT.split(text or ""):
        item = item.strip()
        if not item:
            continue
        credit = 1.0
        m = _LEVEL_RE.match(item)
        if m:
            item, credit = m.group(1).strip(), LEVELS[m.group(2).lower()]
        keys = vocab.extract(item, list_mode=True)
        if not keys:
            norm = normalize_phrase(item)
            if norm and len(norm.split()) <= 4 and len(norm) >= 2:
                keys = [norm]
                unknown.append(item)
        for k in keys:
            out[k] = max(out.get(k, 0.0), credit)
    return out, unknown


def expand(vocab: Vocabulary, explicit: dict) -> dict:
    full = dict(explicit)
    for k, c in explicit.items():
        for t, m in implied_skills(vocab, k).items():
            full[t] = max(full.get(t, 0.0), c * m)
    return full


def user_from_skill_keys(vocab: Vocabulary, keys, credit: float = 1.0) -> UserProfile:
    explicit = {k: credit for k in keys}
    return UserProfile(explicit=explicit, skills=expand(vocab, explicit))


def build_user_profile(vocab: Vocabulary, skills_text: str = "", resume_text: str = "", questionnaire: dict | None = None,
                       education: str | None = None, years_experience: float | None = None) -> UserProfile:
    explicit, unknown = parse_skill_text(vocab, skills_text)
    zone, yrs, n_resume = None, None, 0
    if resume_text.strip():
        info = parse_resume(resume_text, vocab)
        n_resume = len(info["skills"])
        for k in info["skills"]:
            explicit[k] = max(explicit.get(k, 0.0), 0.9)   # evidenced but level unknown
        zone, yrs = info["education_zone"], info["years_experience"]
    if education:
        zone = EDUCATION_ZONES.get(education.lower(), zone)
    if years_experience is not None:
        yrs = years_experience
    q = questionnaire or {}
    return UserProfile(explicit=explicit, skills=expand(vocab, explicit), text=resume_text,
                       riasec=q.get("riasec"), big5=q.get("big5"), holland_code=q.get("holland_code", ""),
                       education_zone=zone, years_experience=yrs, unknown_skills=unknown,
                       resume_skill_count=n_resume, raw_skills=skills_text or "")
