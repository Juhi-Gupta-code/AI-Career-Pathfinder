"""Offline sanity evaluation.

There is no ground-truth "correct career" in the datasets, so we use proxy metrics:
  1. Resume-category classifier accuracy (computed at build time, held-out split).
  2. Self-retrieval: simulate a candidate who knows a random 60% of a career's core skills
     plus a few unrelated skills, and check whether that career is ranked in the top-k.
  3. Ablation: how much each component contributes to self-retrieval.
These measure discriminative power and internal consistency. They do NOT prove that
recommendations lead to good outcomes; validate with real users (see README).
"""
from __future__ import annotations

import numpy as np

from . import config
from .recommender import CareerRecommender
from .user import user_from_skill_keys


def self_retrieval(rec: CareerRecommender, n: int = 200, keep: float = 0.6, noise: int = 3,
                   seed: int = 0, weights: dict | None = None) -> dict:
    rng = np.random.default_rng(seed)
    db = rec.db
    pool = [k for d in db.hard for k in d]
    eligible = [i for i, d in enumerate(db.hard) if len(d) >= 8]
    ids = rng.choice(eligible, size=min(n, len(eligible)), replace=False)
    ranks = []
    for i in ids:
        core = [k for k, _ in sorted(db.hard[i].items(), key=lambda x: -x[1])[:config.CORE_SKILLS_PER_CAREER]
                if db.vocab.category.get(k) != "onet_element"]
        if len(core) < 3:
            continue
        have = list(rng.choice(core, size=max(2, int(round(keep * len(core)))), replace=False))
        have += list(rng.choice(pool, size=noise, replace=False))
        user = user_from_skill_keys(db.vocab, have)
        final, *_ = rec.score_all(user, weights)
        ranks.append(int((final > final[i]).sum()) + 1)
    r = np.array(ranks)
    return {"n": int(len(r)), "hit@1": float(np.mean(r <= 1)), "hit@3": float(np.mean(r <= 3)),
            "hit@5": float(np.mean(r <= 5)), "mrr": float(np.mean(1.0 / r)), "median_rank": float(np.median(r))}


def ablation(rec: CareerRecommender, n: int = 150, seed: int = 0) -> dict:
    """Self-retrieval with individual components switched off (set weight to 0)."""
    out = {"full": self_retrieval(rec, n, seed=seed)}
    for comp in ("skills", "text", "classifier"):
        out[f"without_{comp}"] = self_retrieval(rec, n, seed=seed, weights={comp: 0.0})
    return out
