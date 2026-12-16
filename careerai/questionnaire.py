"""Personality & interest questionnaire.

18 items measure Holland RIASEC interests (3 per type); 10 items measure Big Five style
traits (2 per trait, one reverse-scored). Answers are 1-5 (strongly disagree .. strongly agree).
This is a short screening tool for career exploration, not a clinical or validated psychometric test.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np

from .onet_loader import BIG5, RIASEC


@dataclass(frozen=True)
class Item:
    id: str
    text: str
    dim: str
    reverse: bool = False


_R = [("Repairing or building things with my hands or tools.",),
      ("Working outdoors or with machines and equipment.",),
      ("Assembling, testing or fixing a physical device or system.",)]
_I = [("Researching how things work and solving analytical puzzles.",),
      ("Running experiments or analysing data to find patterns.",),
      ("Reading scientific or technical material out of curiosity.",)]
_A = [("Designing, drawing, writing or composing something original.",),
      ("Expressing ideas through visuals, music or storytelling.",),
      ("Working where imagination matters more than fixed rules.",)]
_S = [("Teaching, coaching or mentoring other people.",),
      ("Helping people with personal, learning or health problems.",),
      ("Working in a team whose main goal is supporting others.",)]
_E = [("Leading a team or persuading others to back my idea.",),
      ("Starting a venture or selling a product or idea.",),
      ("Making business decisions with real impact, even when risky.",)]
_C = [("Organising records, schedules and data accurately.",),
      ("Following clear procedures and checking details carefully.",),
      ("Working with spreadsheets, budgets or documentation.",)]

ITEMS: list[Item] = []
for dim, group in zip(RIASEC, (_R, _I, _A, _S, _E, _C)):
    for n, (t,) in enumerate(group, 1):
        ITEMS.append(Item(f"{dim[0]}{n}", f"I would enjoy: {t[0].lower() + t[1:]}", dim))

_BIG = {
    "Openness": ("I enjoy trying unfamiliar ideas, tools and approaches.",
                 "I prefer sticking to methods I already know well."),
    "Conscientiousness": ("I plan ahead and finish what I start.",
                          "I often leave tasks until the last minute."),
    "Extraversion": ("I feel energised when working with many people.",
                     "I prefer working quietly on my own for long stretches."),
    "Agreeableness": ("I try to understand other people's feelings and help them.",
                      "I put my own goals ahead of other people's needs."),
    "Stability": ("I stay calm under pressure.", "I worry a lot or get stressed easily."),
}
for dim, (pos, neg) in _BIG.items():
    ITEMS.append(Item(f"{dim[0]}P", pos, dim, False))
    ITEMS.append(Item(f"{dim[0]}N", neg, dim, True))

SCALE = {1: "Strongly disagree", 2: "Disagree", 3: "Neutral", 4: "Agree", 5: "Strongly agree"}


def score_questionnaire(answers: dict[str, int]) -> dict:
    """answers: item id -> 1..5. Unanswered items are ignored. Returns 0-1 scores."""
    by_dim: dict[str, list[float]] = {}
    for it in ITEMS:
        a = answers.get(it.id)
        if a is None:
            continue
        a = min(5, max(1, int(a)))
        v = (6 - a if it.reverse else a)
        by_dim.setdefault(it.dim, []).append((v - 1) / 4.0)
    riasec = np.array([np.mean(by_dim[d]) if d in by_dim else np.nan for d in RIASEC])
    big5 = np.array([np.mean(by_dim[d]) if d in by_dim else np.nan for d in BIG5])
    code = "".join(RIASEC[i][0] for i in np.argsort(-np.nan_to_num(riasec, nan=-1))[:3]) if not np.isnan(riasec).all() else ""
    return {"riasec": None if np.isnan(riasec).any() else riasec,
            "big5": None if np.isnan(big5).any() else big5,
            "holland_code": code}


def scores_from_vectors(riasec: dict[str, float] | None = None, big5: dict[str, float] | None = None) -> dict:
    """Quick mode: provide 0-1 (or 1-5) scores directly instead of answering items."""
    def vec(d, names):
        if not d:
            return None
        arr = np.array([float(d.get(n, np.nan)) for n in names])
        if np.nanmax(arr) > 1.0:
            arr = (arr - 1) / 4.0
        return None if np.isnan(arr).any() else arr
    r = vec(riasec, RIASEC)
    code = "".join(RIASEC[i][0] for i in np.argsort(-r)[:3]) if r is not None else ""
    return {"riasec": r, "big5": vec(big5, BIG5), "holland_code": code}


def random_answers(seed: int | None = None) -> dict[str, int]:
    rng = random.Random(seed)
    return {it.id: rng.randint(1, 5) for it in ITEMS}
