"""Skill vocabulary and extraction from free text / typed lists."""
from __future__ import annotations

import re

from .skill_ontology import AMBIGUOUS_PHRASES, CATEGORY_IMPLIES, IMPLIES, ONTOLOGY, SOFT_ELEMENTS

_TOKEN = re.compile(r"[a-z0-9][a-z0-9+#./]*")
_LIST_SPLIT = re.compile(r"[,;|\n\r\t•·●▪◦]+")
_LISTY_CHARS = re.compile(r"[,;|•·●▪◦]")


def normalize_phrase(text: str) -> str:
    """Lower-case, hyphens/underscores to spaces, keep + # . / inside tokens."""
    t = str(text).lower().replace("-", " ").replace("_", " ")
    toks = [x.rstrip("./") for x in _TOKEN.findall(t)]
    return " ".join(x for x in toks if x)


class Vocabulary:
    """Maps surface phrases to canonical skill keys (normalised strings)."""

    def __init__(self) -> None:
        self.phrase_to_key: dict[str, str] = {}
        self.display: dict[str, str] = {}
        self.kind: dict[str, str] = {}       # key -> "hard" | "soft"
        self.category: dict[str, str] = {}   # key -> ontology category
        self.ambiguous: set[str] = set()
        self._max_n = 1

    # ----- building
    def add(self, name: str, aliases=(), kind: str = "hard", category: str | None = None) -> str | None:
        key = normalize_phrase(name)
        if not key:
            return None
        self.display.setdefault(key, name)
        self.kind.setdefault(key, kind)
        if category:
            self.category.setdefault(key, category)
        self._add_phrase(key, key)
        for a in aliases:
            self._add_phrase(normalize_phrase(a), key)
        return key

    def _add_phrase(self, phrase: str, key: str) -> None:
        if not phrase:
            return
        self.phrase_to_key.setdefault(phrase, key)
        self._max_n = max(self._max_n, phrase.count(" ") + 1)

    def name(self, key: str) -> str:
        return self.display.get(key) or key.title()

    def is_soft(self, key: str) -> bool:
        return self.kind.get(key) == "soft"

    # ----- extraction
    def _scan(self, tokens: list[str], listy: bool, out: dict[str, None]) -> None:
        toks: list[str] = []
        for t in tokens:
            if "/" in t and t not in self.phrase_to_key:
                toks.extend(p for p in t.split("/") if p)
            else:
                toks.append(t)
        i, n = 0, len(toks)
        while i < n:
            hit = False
            for k in range(min(self._max_n, n - i), 0, -1):
                ph = " ".join(toks[i:i + k])
                key = self.phrase_to_key.get(ph)
                if key is None and k == 1 and len(ph) > 3 and ph.endswith("s"):
                    ph = ph[:-1]
                    key = self.phrase_to_key.get(ph)
                if key is None:
                    continue
                if ph in self.ambiguous and not listy:
                    continue
                out.setdefault(key, None)
                i += k
                hit = True
                break
            if not hit:
                i += 1

    def extract(self, text: str, list_mode: bool = False) -> list[str]:
        """Return ordered unique skill keys found in ``text``.

        list_mode=True treats separators (comma, newline, ...) as item boundaries and
        enables ambiguous short skills such as "R", "C" or "Go".
        """
        out: dict[str, None] = {}
        if not text:
            return []
        if list_mode:
            for item in _LIST_SPLIT.split(str(text)):
                norm = normalize_phrase(item)
                if not norm:
                    continue
                self._scan(norm.split(), True, out)
        else:
            for line in str(text).splitlines():
                listy = len(_LISTY_CHARS.findall(line)) >= 2
                norm = normalize_phrase(line)
                if norm:
                    self._scan(norm.split(), listy, out)
        return list(out)


def build_curated_vocab() -> Vocabulary:
    v = Vocabulary()
    for name, meta in ONTOLOGY.items():
        v.add(name, meta["aliases"], kind="soft" if meta["category"] == "soft" else "hard",
              category=meta["category"])
    v.ambiguous = set(AMBIGUOUS_PHRASES)
    return v


def is_soft_element(name: str) -> bool:
    return name.lower() in SOFT_ELEMENTS


def implied_skills(vocab: Vocabulary, key: str) -> dict[str, float]:
    """O*NET-level skills implied by a (curated) skill key, with credit multipliers."""
    out: dict[str, float] = {}
    name = vocab.name(key)
    cat = vocab.category.get(key)
    for target, c in CATEGORY_IMPLIES.get(cat, {}).items():
        out[normalize_phrase(target)] = max(out.get(normalize_phrase(target), 0.0), c)
    for target, c in IMPLIES.get(name, {}).items():
        out[normalize_phrase(target)] = max(out.get(normalize_phrase(target), 0.0), c)
    return out
