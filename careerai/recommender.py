"""Hybrid career recommender: skills + resume text + resume classifier + interests + personality + readiness."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from . import config
from .classifier import ResumeClassifier
from .onet_loader import RIASEC
from .profiles import CareerDB, analyze, career_doc
from .user import UserProfile

COMPONENT_LABELS = {
    "skills": "Skill match", "text": "Profile / resume similarity", "classifier": "Resume-category model",
    "interests": "Interests (RIASEC)", "bigfive": "Personality fit", "readiness": "Education readiness",
}


@dataclass
class Recommendation:
    rank: int
    career_id: int
    soc: str
    title: str
    description: str
    score: float                         # 0-100 blended match score (not a probability)
    components: dict                     # component -> 0..1
    coverage: float                      # share of the career's core-skill weight the user already has
    core_total: int
    core_matched: int
    matched: list = field(default_factory=list)
    partial: list = field(default_factory=list)
    missing: list = field(default_factory=list)       # actionable skills to learn (priority ordered)
    missing_areas: list = field(default_factory=list)  # broader O*NET knowledge areas
    soft_focus: list = field(default_factory=list)
    why: list = field(default_factory=list)
    job_zone: float | None = None
    holland: str = ""
    imputed: list = field(default_factory=list)
    aliases: list = field(default_factory=list)
    confidence: str = ""                 # High / Medium / Low, from the blended score

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Result:
    recs: list
    weights_used: dict
    notes: list
    resume_category: str | None = None


class CareerRecommender:
    def __init__(self, db: CareerDB, classifier: ResumeClassifier | None = None, weights: dict | None = None):
        self.db, self.clf = db, classifier
        self.w = {**config.DEFAULT_WEIGHTS, **(weights or {})}
        keys = sorted({k for d in db.hard for k in d})
        self.skill_index = {k: i for i, k in enumerate(keys)}
        r, c, v, rc, cc, vc = [], [], [], [], [], []
        for i, d in enumerate(db.hard):
            ordered = sorted(d.items(), key=lambda x: -x[1])
            for rank, (k, w) in enumerate(ordered):
                r.append(i); c.append(self.skill_index[k]); v.append(w)
                if rank < config.CORE_SKILLS_PER_CAREER:
                    rc.append(i); cc.append(self.skill_index[k]); vc.append(w)
        shape = (db.n, max(1, len(keys)))
        self.Wcore = csr_matrix((vc, (rc, cc)), shape=shape)
        self.core_sum = np.asarray(self.Wcore.sum(1)).ravel()
        # full skill matrix + idf, so a skill that appears in nearly every career counts for less
        fr, fc, fv = [], [], []
        for i, d in enumerate(db.hard):
            for k, w in d.items():
                fr.append(i); fc.append(self.skill_index[k]); fv.append(w)
        self.Wfull = csr_matrix((fv, (fr, fc)), shape=shape)
        df = np.asarray((self.Wfull > 0).sum(0)).ravel()
        self.idf = np.log((1 + db.n) / (1 + df)) + 1.0
        docs = [career_doc(t, d, h) for t, d, h in zip(db.careers["title"], db.careers["description"], db.hard)]
        self.tfidf = TfidfVectorizer(analyzer=analyze, sublinear_tf=True)
        self.X = self.tfidf.fit_transform(docs)
        self.jz = db.careers["job_zone"].to_numpy(dtype=float)
        self.personality_ok = bool(not np.isnan(db.big5).any())
        self.classifier_ok = bool(classifier is not None and db.cat_affinity is not None
                                  and list(classifier.classes) == list(db.classes))

    # ------------------------------------------------------------------ scoring
    @staticmethod
    def _fit(u: np.ndarray, M: np.ndarray) -> np.ndarray:
        uc = u - u.mean()
        Mc = M - M.mean(axis=1, keepdims=True)
        denom = np.linalg.norm(uc) * np.linalg.norm(Mc, axis=1)
        return np.clip((Mc @ uc) / np.maximum(denom, 1e-9), 0.0, 1.0)

    def _user_vector(self, user: UserProfile) -> np.ndarray:
        u = np.zeros(len(self.skill_index))
        for k, c in user.skills.items():
            j = self.skill_index.get(k)
            if j is not None and c >= 0.3:
                u[j] = c
        return u

    def components(self, user: UserProfile) -> tuple[dict, str | None, list]:
        db, comps, notes, top_cat = self.db, {}, [], None
        u = self._user_vector(user)
        n_typed = max(1, len(user.explicit))
        n_known_typed = sum(1 for k in user.explicit if k in self.skill_index)
        # Skill matching needs enough recognised skills. If most of what was typed is outside the O*NET
        # vocabulary, one generic hit (e.g. "design" from "curriculum design") must not decide the ranking.
        trust_skills = user.resume_skill_count >= 3 or (n_known_typed >= 2 and n_known_typed >= 0.5 * n_typed) \
            or (not user.explicit and bool(u.any()))
        if u.any() and trust_skills:
            # coverage: how much of the career's core skill list the user has
            cover = np.clip((self.Wcore @ u) / np.maximum(self.core_sum, 1e-9), 0, 1)
            # relevance: how strongly the career values the skills the user actually has
            ui = u * self.idf
            rel = np.asarray(self.Wfull @ ui).ravel() / max(ui.sum(), 1e-9)
            rel = np.clip(rel / 0.85, 0, 1)        # fixed scale: a weak match must not be shown as ~100%
            comps["skills"] = 0.8 * rel + 0.2 * cover
        n_known = int((u > 0).sum())
        # Typed skills the O*NET vocabulary does not know (lesson planning, patient care ...) can only be
        # matched through wording, so the text component is used for them (and for very short skill lists).
        need_text = bool(user.explicit) and (n_known < 3 or len(user.unknown_skills) > 0)
        if user.text.strip() or need_text:
            toks = " ".join([k.replace(" ", "_") for k in user.explicit] + list(user.explicit))
            base = user.text if user.text.strip() else user.raw_skills.replace(",", " ")
            sims = cosine_similarity(self.tfidf.transform([base.lower() + " " + toks]), self.X).ravel()
            comps["text"] = np.clip(sims / max(sims.max(), 0.25), 0, 1)
        if self.classifier_ok and (user.text.strip() or user.explicit):
            txt = user.text if user.text.strip() else ", ".join(db.vocab.name(k) for k in user.explicit)
            p = self.clf.predict_proba(txt)
            if p.max() >= 0.25:          # only used when the model is actually confident
                sc = p @ db.cat_affinity
                comps["classifier"] = sc / max(sc.max(), 1e-9) * min(1.0, p.max() / 0.6)
                top_cat = str(self.clf.classes[int(np.argmax(p))])
        if user.riasec is not None and np.std(user.riasec) > 1e-6:
            comps["interests"] = self._fit(user.riasec, db.riasec)
        elif user.riasec is not None:
            notes.append("Interest answers were all identical, so the interest component was ignored.")
        if user.big5 is not None and self.personality_ok and np.std(user.big5) > 1e-6:   # skipped silently when no work-style data
            comps["bigfive"] = self._fit(user.big5, db.big5)
        if user.education_zone:
            gap = self.jz - user.education_zone
            fit = np.where(gap <= 0, 1.0 - 0.05 * np.minimum(-gap, 4), np.maximum(0.0, 1.0 - 0.4 * gap))
            comps["readiness"] = np.where(np.isnan(self.jz), 0.7, fit)
        return comps, top_cat, notes

    def score_all(self, user: UserProfile, weights: dict | None = None):
        comps, top_cat, notes = self.components(user)
        w = {**self.w, **(weights or {})}
        if "text" in comps and not user.text.strip() and user.unknown_skills and not (weights and "text" in weights):
            w["text"] = 0.45      # typed skills the vocabulary doesn't know are only visible to the wording match
        active = {k: w[k] for k in comps if w.get(k, 0) > 0}
        if not active:
            raise ValueError("No usable input: provide skills, a resume, or questionnaire answers.")
        total = sum(active.values())
        final = sum(active[k] * comps[k] for k in active) / total
        return final, comps, {k: v / total for k, v in active.items()}, top_cat, notes

    # ------------------------------------------------------------------ recommendation
    def recommend(self, user: UserProfile, top_k: int = 5, weights: dict | None = None) -> Result:
        final, comps, used, top_cat, notes = self.score_all(user, weights)
        order = np.argsort(-final)[:config.MMR_CANDIDATES]
        S = cosine_similarity(self.X[order])
        chosen: list[int] = []
        remaining = list(range(len(order)))
        while remaining and len(chosen) < top_k:
            best, best_adj = None, -1e9
            for r in remaining:
                pen = max((S[r, c] for c in chosen), default=0.0)
                adj = final[order[r]] - config.MMR_PENALTY * max(0.0, pen - config.MMR_SIM_THRESHOLD)
                if adj > best_adj:
                    best, best_adj = r, adj
            chosen.append(best)
            remaining.remove(best)
        recs = [self._build(rank, int(order[r]), final, comps, user, top_cat)
                for rank, r in enumerate(chosen, 1)]
        if len(used) == 1 and "skills" in used:
            notes.append("Only skills were provided. Add a resume and the questionnaire for a better-grounded result.")
        return Result(recs=recs, weights_used=used, notes=notes, resume_category=top_cat)

    def _build(self, rank: int, i: int, final, comps: dict, user: UserProfile, top_cat) -> Recommendation:
        db, vocab = self.db, self.db.vocab
        hard = db.hard[i]
        ordered = sorted(hard.items(), key=lambda x: -x[1])
        core_keys = {k for k, _ in ordered[:config.CORE_SKILLS_PER_CAREER]}
        wmax = ordered[0][1] if ordered else 1.0
        matched, partial, missing, areas = [], [], [], []
        for k, w in ordered:
            credit = user.skills.get(k, 0.0)
            is_area = vocab.category.get(k) == "onet_element"
            item = {"skill": vocab.name(k), "key": k, "weight": round(w, 3), "core": k in core_keys,
                    "type": "area" if is_area else "skill"}
            if credit >= 0.7:
                matched.append({**item, "credit": round(credit, 2)})
            elif credit >= 0.3:
                partial.append({**item, "credit": round(credit, 2)})
            elif is_area:
                areas.append(item)
            else:
                rel = w / wmax
                missing.append({**item, "priority": "High" if rel >= 0.75 else "Medium" if rel >= 0.5 else "Low"})
        soft = [{"skill": vocab.name(k), "weight": round(w, 3), "evidenced": user.skills.get(k, 0) >= 0.5}
                for k, w in sorted(db.soft[i].items(), key=lambda x: -x[1])[:6]]
        core_matched = sum(1 for k in core_keys if user.skills.get(k, 0) >= 0.7)
        cov = float(comps["skills"][i]) if "skills" in comps else 0.0
        row = db.careers.iloc[i]
        top_r = [RIASEC[j][0] for j in np.argsort(-db.riasec[i])[:3]]
        rec = Recommendation(
            rank=rank, career_id=i, soc=row.soc, title=row.title, description=row.description,
            score=round(100 * float(final[i]), 1),
            components={k: round(float(v[i]), 3) for k, v in comps.items()},
            coverage=round(cov, 3), core_total=len(core_keys), core_matched=core_matched,
            matched=matched, partial=partial, missing=missing, missing_areas=areas[:5], soft_focus=soft,
            job_zone=None if np.isnan(self.jz[i]) else float(self.jz[i]), holland="".join(top_r),
            imputed=[s for s in row.imputed.split(",") if s], aliases=list(row.aliases),
        )
        rec.confidence = "High" if rec.score >= 60 else "Medium" if rec.score >= 40 else "Low"
        rec.why = self._why(rec, user, top_cat)
        return rec

    @staticmethod
    def _why(rec: Recommendation, user: UserProfile, top_cat) -> list:
        why = []
        if "skills" in rec.components:
            top = ", ".join(m["skill"] for m in rec.matched if m["type"] == "skill")[:120]
            why.append(f"You already cover {rec.core_matched} of {rec.core_total} core skills ({rec.coverage:.0%} weighted)"
                       + (f": {top}." if top else "."))
        if "interests" in rec.components:
            why.append(f"Interests: your Holland code {user.holland_code or '-'} vs this career's {rec.holland} "
                       f"(fit {rec.components['interests']:.0%}).")
        if "bigfive" in rec.components:
            why.append(f"Work-style / personality fit {rec.components['bigfive']:.0%} (approximate, from O*NET work styles).")
        if "classifier" in rec.components and top_cat:
            why.append(f"Your profile reads like a '{top_cat}' resume in the training data.")
        if "readiness" in rec.components and rec.job_zone:
            why.append(f"Typical preparation level (Job Zone {int(rec.job_zone)}) vs your education: "
                       f"{rec.components['readiness']:.0%} fit.")
        if rec.imputed:
            why.append("Some of this career's profile was inferred from similar careers: " + ", ".join(rec.imputed) + ".")
        return why
