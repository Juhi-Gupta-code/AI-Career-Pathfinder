"""Fusion of the three datasets into one career knowledge base, with gap filling.

Evidence sources
  O*NET           -> occupations, skills, knowledge, tools, interests (RIASEC), work styles, job zone
  Career dataset  -> extra roles and skills (roles missing from O*NET become new careers)
  Resume dataset  -> skills that real candidates in each field actually list

Gap filling (what existing O*NET-only or single-dataset recommenders leave empty)
  1. Roles absent from O*NET get personality / interest / job-zone profiles imputed from
     their nearest neighbours in skill space.
  2. Occupations with thin skill lists borrow skills from related occupations (down-weighted).
  3. Skill demand is updated with empirical resume evidence, not only O*NET survey data.
  4. Generic O*NET skills and everyday skills are bridged (e.g. "Python" implies "Programming").
"""
from __future__ import annotations

import re

import math
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .config import MAX_HARD_SKILLS_PER_CAREER, MAX_SOFT_SKILLS_PER_CAREER
from .onet_loader import BIG5, RIASEC, OnetData
from .skills import Vocabulary, build_curated_vocab, is_soft_element, normalize_phrase

TOKEN_PATTERN = r"[a-z0-9_+#./]+"
_TOKEN_RE = re.compile(TOKEN_PATTERN)


def stem_token(t: str) -> str:
    """Light normalisation so 'chefs'='chef', 'accountants'='accountant', and 'writing'/'writer'/'write' agree."""
    if len(t) > 4 and t.endswith("ies"):
        t = t[:-3] + "y"
    elif len(t) > 4 and t.endswith("sses"):
        t = t[:-2]
    elif len(t) > 3 and t.endswith("s") and not t.endswith(("ss", "us", "is")):
        t = t[:-1]
    if t.isalpha() and len(t) >= 5:
        for _ in range(3):
            for suf in ("ing", "er", "or", "ed", "e"):
                if t.endswith(suf) and len(t) - len(suf) >= 4:
                    t = t[: -len(suf)]
                    if len(t) > 4 and t[-1] == t[-2] and t[-1] not in "aeiouls":
                        t = t[:-1]                      # planning -> plann -> plan
                    break
            else:
                break
    return t


def analyze(text: str) -> list[str]:
    """Tokeniser shared by every career-text TF-IDF: lower-case, drop stop words, normalise plurals."""
    out = []
    for t in _TOKEN_RE.findall(str(text).lower()):
        t = t.strip("./")
        if t and t not in ENGLISH_STOP_WORDS:
            out.append(stem_token(t))
    return out


def noisy_or(a: float, b: float) -> float:
    return 1.0 - (1.0 - a) * (1.0 - b)


def _add(d: dict, key: str, w: float) -> None:
    d[key] = noisy_or(d.get(key, 0.0), min(max(w, 0.0), 0.98))


def career_doc(title: str, desc: str, hard: dict, reps: int = 3) -> str:
    toks = [str(title).lower()] * 2 + [str(desc).lower()]
    for k, w in sorted(hard.items(), key=lambda x: -x[1])[:30]:
        toks += [k.replace(" ", "_")] * max(1, int(round(w * reps)))
    return " ".join(toks)


@dataclass
class CareerDB:
    careers: pd.DataFrame            # career_id (index), soc, title, description, job_zone, source, imputed
    hard: list                       # per career: {skill_key: weight}
    soft: list
    riasec: np.ndarray               # (n, 6)
    big5: np.ndarray                 # (n, 5)
    vocab: Vocabulary
    classes: list                    # resume categories (classifier output order)
    cat_affinity: np.ndarray | None  # (n_classes, n_careers), rows sum to 1
    skill_df: dict                   # skill key -> number of careers requiring it
    stats: dict

    @property
    def n(self) -> int:
        return len(self.careers)


def build_vocab(onet: OnetData) -> tuple[Vocabulary, dict]:
    """Curated skills + O*NET elements + O*NET tools; returns (vocab, tool-example -> skill keys)."""
    curated = build_curated_vocab()
    vocab = build_curated_vocab()
    for d in onet.hard.values():
        for name in d:
            vocab.add(name, kind="hard", category="onet_element")
    for d in onet.soft.values():
        for name in d:
            vocab.add(name, kind="soft", category="onet_element")
    canon: dict[str, list[str]] = {}
    stop = {"email", "mail", "internet", "web", "word", "windows", "office", "other", "software", "tool", "tools"}
    for d in onet.tech.values():
        for ex in d:
            if ex in canon:
                continue
            keys = curated.extract(ex, list_mode=True)
            if keys:
                canon[ex] = keys
                continue
            norm = normalize_phrase(ex)
            if 2 <= len(norm) <= 40 and norm.count(" ") <= 3 and norm not in stop:
                k = vocab.add(ex, kind="hard")
                canon[ex] = [k]
            else:
                canon[ex] = []
    return vocab, canon


class CareerBuilder:
    def __init__(self, onet: OnetData, vocab: Vocabulary, canon: dict, log=print):
        self.onet, self.vocab, self.canon, self.log = onet, vocab, canon, log
        self.meta: list[dict] = []
        self.hard: list[dict] = []
        self.soft: list[dict] = []
        self.riasec: list[np.ndarray] = []
        self.big5: list[np.ndarray] = []
        self.imputed: list[set] = []
        self.classes: list[str] = []
        self.cat_affinity: np.ndarray | None = None
        self.stats: dict = {}

    # ------------------------------------------------------------------ base (O*NET)
    def add_base(self) -> None:
        onet = self.onet
        ri = onet.riasec.reindex(onet.occupations["soc"]).values if onet.riasec is not None else None
        bi = onet.workstyle.reindex(onet.occupations["soc"]).values if onet.workstyle is not None else None
        for i, row in enumerate(onet.occupations.itertuples(index=False)):
            soc = row.soc
            hard: dict[str, float] = {}
            for name, w in sorted(onet.hard.get(soc, {}).items(), key=lambda x: -x[1])[:14]:
                if w >= 0.35:
                    _add(hard, normalize_phrase(name), w)
            for ex, w in sorted(onet.tech.get(soc, {}).items(), key=lambda x: -x[1])[:60]:
                for key in self.canon.get(ex, []):
                    _add(hard, key, min(0.9, w))
            hard = dict(sorted(hard.items(), key=lambda x: -x[1])[:MAX_HARD_SKILLS_PER_CAREER])
            soft = {normalize_phrase(n): w for n, w in
                    sorted(onet.soft.get(soc, {}).items(), key=lambda x: -x[1])[:MAX_SOFT_SKILLS_PER_CAREER]}
            jz = float(onet.job_zone.get(soc, np.nan)) if onet.job_zone is not None else np.nan
            self.meta.append(dict(soc=soc, title=row.title, description=row.description, job_zone=jz,
                                  source="onet", aliases=[]))
            self.hard.append(hard)
            self.soft.append(soft)
            self.riasec.append(ri[i] if ri is not None else np.full(6, np.nan))
            self.big5.append(bi[i] if bi is not None else np.full(5, np.nan))
            self.imputed.append(set())
        self.stats["onet_occupations"] = len(self.meta)

    # ------------------------------------------------------------------ helpers
    def _docs(self) -> list[str]:
        return [career_doc(m["title"], m["description"], h) for m, h in zip(self.meta, self.hard)]

    def _tfidf(self):
        vec = TfidfVectorizer(analyzer=analyze, sublinear_tf=True, min_df=1)
        X = vec.fit_transform(self._docs())
        return vec, X

    # ------------------------------------------------------------------ career dataset
    def add_career_dataset(self, df: pd.DataFrame, title_match: float = 0.55) -> None:
        """Merge roles/skills from the career dataset; unknown roles become new careers."""
        grp: dict[str, dict] = {}
        for r in df.itertuples(index=False):
            g = grp.setdefault(normalize_phrase(r.role) or r.role, dict(role=r.role, n=0, skills=Counter(), desc=""))
            g["n"] += 1
            for item in r.skills.replace("\n", ",").split(","):
                item = item.strip()
                if not item:
                    continue
                keys = self.vocab.extract(item, list_mode=True)
                if not keys:
                    norm = normalize_phrase(item)
                    if 2 <= len(norm) <= 40 and norm.count(" ") <= 3:
                        keys = [self.vocab.add(item.strip().title() if item.islower() else item.strip())]
                for k in keys:
                    g["skills"][k] += 1
            if not g["desc"] and getattr(r, "description", ""):
                g["desc"] = str(r.description)[:600]

        titles = [m["title"].lower() for m in self.meta]
        tv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
        tv.fit(titles + [g["role"].lower() for g in grp.values()])
        T = tv.transform(titles)
        vec, X = self._tfidf()
        merged = added = 0
        new_rows = []
        for g in grp.values():
            ts = cosine_similarity(tv.transform([g["role"].lower()]), T).ravel()
            doc = g["role"].lower() + " " + " ".join(k.replace(" ", "_") for k in g["skills"])
            ds = cosine_similarity(vec.transform([doc]), X).ravel()
            comb = 0.6 * ts + 0.4 * ds
            j = int(np.argmax(comb))
            weights = {k: 0.45 + 0.4 * (c / g["n"]) for k, c in g["skills"].items()}
            if ts[j] >= title_match or (comb[j] >= 0.40 and ts[j] >= 0.30):
                for k, w in weights.items():
                    target = self.soft[j] if self.vocab.is_soft(k) else self.hard[j]
                    _add(target, k, w * 0.9)
                if g["role"].lower() != self.meta[j]["title"].lower():
                    self.meta[j]["aliases"].append(g["role"])
                merged += 1
            else:
                new_rows.append((g, weights))
        for n, (g, weights) in enumerate(new_rows):
            hard = {k: w for k, w in weights.items() if not self.vocab.is_soft(k)}
            soft = {k: w for k, w in weights.items() if self.vocab.is_soft(k)}
            self.meta.append(dict(soc=f"EXT-{n:03d}", title=g["role"], description=g["desc"] or g["role"],
                                  job_zone=np.nan, source="career_dataset", aliases=[]))
            self.hard.append(hard)
            self.soft.append(soft)
            self.riasec.append(np.full(6, np.nan))
            self.big5.append(np.full(5, np.nan))
            self.imputed.append(set())
            added += 1
        self.stats["career_roles_merged_into_onet"] = merged
        self.stats["career_roles_added_as_new"] = added
        self.log(f"  career dataset: {merged} roles merged into O*NET, {added} added as new careers")

    # ------------------------------------------------------------------ curated extra roles
    def add_extra_roles(self, df: pd.DataFrame) -> None:
        """Add roles that O*NET has no title for (Software Engineer, ML Engineer, DevOps ...).

        They are appended as new careers; no existing O*NET career is changed. Skills are listed most
        important first and weighted by position. Interests and work-style are imputed from the nearest
        careers like any other thin profile.
        """
        added = 0
        for r in df.itertuples(index=False):
            title = str(r.title).strip()
            if not title:
                continue
            items = [x.strip() for x in str(r.skills).split(",") if x.strip()]
            hard: dict[str, float] = {}
            n = max(1, len(items) - 1)
            for rank, item in enumerate(items):
                keys = self.vocab.extract(item, list_mode=True)
                if not keys:
                    keys = [self.vocab.add(item)]
                for k in keys:
                    if k and not self.vocab.is_soft(k):
                        _add(hard, k, 0.92 - 0.35 * rank / n)
            aliases = [a.strip() for a in str(getattr(r, "aliases", "")).split(";") if a.strip()]
            jz = float(r.job_zone) if str(r.job_zone).strip() not in ("", "nan") else np.nan
            self.meta.append(dict(soc=f"XTR-{added:03d}", title=title, description=str(r.description),
                                  job_zone=jz, source="curated", aliases=aliases))
            self.hard.append(hard)
            self.soft.append({})
            self.riasec.append(np.full(6, np.nan))
            self.big5.append(np.full(5, np.nan))
            self.imputed.append(set())
            added += 1
        self.stats["extra_roles_added"] = added
        self.log(f"  extra roles: {added} curated careers added (O*NET careers unchanged)")

    # ------------------------------------------------------------------ resume dataset
    def add_resume_evidence(self, resumes: pd.DataFrame, classes: list[str], max_docs: int = 3000,
                            min_freq: float = 0.15, top_careers: int = 3, min_rel: float = 0.6) -> None:
        per = max(30, max_docs // max(1, resumes["category"].nunique()))
        sample = pd.concat([g.sample(min(len(g), per), random_state=0) for _, g in resumes.groupby("category")])
        counts: dict[str, Counter] = {c: Counter() for c in classes}
        sizes: dict[str, int] = {c: 0 for c in classes}
        for cat, text in zip(sample["category"], sample["text"]):
            if cat not in counts:
                continue
            sizes[cat] += 1
            counts[cat].update(k for k in self.vocab.extract(text) if not self.vocab.is_soft(k))
        vec, X = self._tfidf()
        # Distinctive words of each category, taken from the resume text itself (not only known skills):
        # class-mean TF-IDF minus overall mean TF-IDF. This is what lets "CHEF" resumes (kitchen, menu,
        # culinary ...) find the right occupations even though a chef's skills are not in any tool list.
        rv = TfidfVectorizer(analyzer=analyze, sublinear_tf=True, min_df=3, max_df=0.5)
        RX = rv.fit_transform(sample["text"])
        terms = np.array(rv.get_feature_names_out())
        overall = np.asarray(RX.mean(0)).ravel()
        cats = sample["category"].to_numpy()
        cat_docs = []
        for c in classes:
            n = max(1, sizes[c])
            toks = [c.lower().replace("-", " ").replace("_", " ")] * 3
            for k, cnt in counts[c].most_common(40):
                toks += [k.replace(" ", "_")] * max(1, int(round(10 * cnt / n)))
            mask = cats == c
            if mask.any():
                lift = np.asarray(RX[mask].mean(0)).ravel() - overall
                for j in np.argsort(-lift)[:40]:
                    if lift[j] > 0:
                        toks += [terms[j]] * max(1, int(round(lift[j] * 120)))
            cat_docs.append(" ".join(toks))
        A = cosine_similarity(vec.transform(cat_docs), X)
        keep = np.zeros_like(A)
        for r in range(A.shape[0]):
            idx = np.argsort(-A[r])[:10]
            keep[r, idx] = A[r, idx]
        rowsum = keep.sum(1, keepdims=True)
        self.cat_affinity = np.divide(keep, rowsum, out=np.zeros_like(keep), where=rowsum > 0)
        self.classes = list(classes)
        edges = 0
        for ci, c in enumerate(classes):
            n = max(1, sizes[c])
            if A[ci].max() <= 0:
                continue
            for j in np.argsort(-A[ci])[:top_careers]:
                rel = A[ci, j] / A[ci].max()
                if rel < min_rel:
                    continue
                for k, cnt in counts[c].items():
                    f = cnt / n
                    if f >= min_freq:
                        _add(self.hard[j], k, 0.45 * min(1.0, f / 0.6) * rel)
                        edges += 1
        self.stats["resume_skill_edges_added"] = edges
        self.log(f"  resume dataset: {len(sample)} resumes -> {edges} empirical skill edges across careers")

    # ------------------------------------------------------------------ gap filling
    def fill_gaps(self, min_hard: int = 8, k: int = 4) -> None:
        vec, X = self._tfidf()
        S = cosine_similarity(X)
        np.fill_diagonal(S, 0.0)
        soc_idx = {m["soc"]: i for i, m in enumerate(self.meta)}
        thin = 0
        for i in range(len(self.meta)):
            if len(self.hard[i]) >= min_hard:
                continue
            rel = [soc_idx[s] for s in self.onet.related.get(self.meta[i]["soc"], []) if s in soc_idx]
            nbrs = rel[:k] if rel else list(np.argsort(-S[i])[:k])
            for j in nbrs:
                for key, w in sorted(self.hard[j].items(), key=lambda x: -x[1])[:8]:
                    if key not in self.hard[i]:
                        _add(self.hard[i], key, w * 0.45)
            self.imputed[i].add("skills")
            thin += 1
        imp_p = imp_z = imp_s = 0
        R, B = np.array(self.riasec), np.array(self.big5)
        jz = np.array([m["job_zone"] for m in self.meta], dtype=float)
        for i in range(len(self.meta)):
            order_i = np.argsort(-S[i])          # all careers, most similar first
            top = order_i[:k + 3]
            need_r, need_b = np.isnan(R[i]).any(), np.isnan(B[i]).any()
            need_z = np.isnan(jz[i])
            if need_r:
                src = [j for j in order_i if not np.isnan(R[j]).any()][:k]
                if src:
                    w = S[i, src]
                    self.riasec[i] = (R[src] * w[:, None]).sum(0) / max(w.sum(), 1e-9)
                    self.imputed[i].add("interests"); imp_p += 1
                else:
                    self.riasec[i] = np.nanmean(R, axis=0)
            if need_b:
                src = [j for j in order_i if not np.isnan(B[j]).any()][:k]
                if src:
                    w = S[i, src]
                    self.big5[i] = (B[src] * w[:, None]).sum(0) / max(w.sum(), 1e-9)
                    self.imputed[i].add("personality")
                elif not np.isnan(B).all():
                    self.big5[i] = np.nanmean(B, axis=0)
            if need_z:
                src = [j for j in order_i if not np.isnan(jz[j])][:k]
                if src:
                    self.meta[i]["job_zone"] = float(round(np.average(jz[src], weights=S[i, src] + 1e-9)))
                    self.imputed[i].add("job_zone"); imp_z += 1
            if not self.soft[i]:
                for j in top[:k]:
                    for key, w in self.soft[j].items():
                        _add(self.soft[i], key, w * 0.7)
                self.soft[i] = dict(sorted(self.soft[i].items(), key=lambda x: -x[1])[:MAX_SOFT_SKILLS_PER_CAREER])
                self.imputed[i].add("soft_skills"); imp_s += 1
        self.stats.update(thin_profiles_filled=thin, interests_imputed=imp_p, job_zone_imputed=imp_z,
                          soft_skills_imputed=imp_s)
        self.log(f"  gap filling: {thin} thin skill profiles, {imp_p} interest profiles, {imp_z} job zones, "
                 f"{imp_s} soft-skill sets imputed from neighbours")

    # ------------------------------------------------------------------ finalize
    def finalize(self) -> CareerDB:
        n = len(self.meta)
        df_count: Counter = Counter()
        for h in self.hard:
            df_count.update(h.keys())
        logn = math.log(max(n, 2))
        hard_final = []
        for h in self.hard:
            adj = {}
            for k, w in h.items():
                idf = math.log(n / df_count[k]) / logn if df_count[k] else 1.0
                adj[k] = w * (0.65 + 0.35 * idf)
            hard_final.append(dict(sorted(adj.items(), key=lambda x: -x[1])[:MAX_HARD_SKILLS_PER_CAREER]))
        careers = pd.DataFrame(self.meta)
        careers["imputed"] = [",".join(sorted(s)) for s in self.imputed]
        careers["n_hard_skills"] = [len(h) for h in hard_final]
        careers.index.name = "career_id"
        self.stats["total_careers"] = n
        return CareerDB(careers=careers, hard=hard_final, soft=self.soft, riasec=np.array(self.riasec, dtype=float),
                        big5=np.array(self.big5, dtype=float), vocab=self.vocab, classes=self.classes,
                        cat_affinity=self.cat_affinity, skill_df=dict(df_count), stats=self.stats)
