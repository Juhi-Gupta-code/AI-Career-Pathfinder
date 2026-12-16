"""Loader for the O*NET database (tab-separated text release, or the Excel release).

Expected files (any sub-folder under data/onet is searched):
  Occupation Data, Skills, Knowledge, Technology Skills, Interests, Work Styles,
  Job Zones, Related Occupations.
Only "Occupation Data" is mandatory; every other file just enriches the profile.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .skill_ontology import SOFT_ELEMENTS

RIASEC = ["Realistic", "Investigative", "Artistic", "Social", "Enterprising", "Conventional"]
BIG5 = ["Openness", "Conscientiousness", "Extraversion", "Agreeableness", "Stability"]

# O*NET Work Styles are not a personality inventory. This is a documented, approximate
# mapping onto Big Five dimensions; edit it if your O*NET release uses different names.
WORKSTYLE_TO_BIG5 = {
    "innovation": "Openness", "analytical thinking": "Openness",
    "dependability": "Conscientiousness", "attention to detail": "Conscientiousness",
    "achievement/effort": "Conscientiousness", "persistence": "Conscientiousness",
    "integrity": "Conscientiousness",
    "leadership": "Extraversion", "social orientation": "Extraversion", "initiative": "Extraversion",
    "cooperation": "Agreeableness", "concern for others": "Agreeableness",
    "stress tolerance": "Stability", "self-control": "Stability", "adaptability/flexibility": "Stability",
}


@dataclass
class OnetData:
    occupations: pd.DataFrame                     # soc, title, description
    hard: dict = field(default_factory=dict)      # soc -> {element: weight 0-1}
    soft: dict = field(default_factory=dict)
    tech: dict = field(default_factory=dict)      # soc -> {example: weight 0-1}
    riasec: pd.DataFrame | None = None            # index soc, columns RIASEC (0-1)
    workstyle: pd.DataFrame | None = None         # index soc, columns BIG5 (0-1)
    job_zone: pd.Series | None = None             # soc -> 1..5
    related: dict = field(default_factory=dict)   # soc -> [related soc]
    files_used: dict = field(default_factory=dict)      # logical name -> file name
    files_missing: list = field(default_factory=list)   # optional files that were not found
    notes: list = field(default_factory=list)           # data-handling notes shown in the build log


# File-name aliases: the official O*NET text release and the CSV re-exports found on Kaggle use different names.
STEM_ALIASES = {
    "Occupation Data": {"occupation data", "occupation_data"},
    "Skills": {"skills", "essential_skills"},
    "Knowledge": {"knowledge"},
    "Technology Skills": {"technology skills", "technology_skills", "software_skills"},
    "Interests": {"interests", "career_interest_types"},
    "Work Styles": {"work styles", "work_styles", "workstyles"},
    "Job Zones": {"job zones", "job_zones"},
    "Related Occupations": {"related occupations", "related_occupations"},
    "Education": {"education", "education, training, and experience", "education_training_and_experience"},
}


def _find(onet_dir: Path, stem: str) -> Path | None:
    names = STEM_ALIASES.get(stem, {stem.lower()})
    for ext in (".txt", ".csv", ".xlsx"):
        for p in sorted(onet_dir.rglob(f"*{ext}")):
            if p.stem.lower().strip() in names:
                return p
    return None


def _read_table(onet_dir: Path, stem: str) -> pd.DataFrame | None:
    p = _find(onet_dir, stem)
    if p is None:
        return None
    if p.suffix.lower() == ".xlsx":
        return pd.read_excel(p, dtype=str)
    if p.suffix.lower() == ".txt":      # official release: tab separated, quotes are literal text
        return pd.read_csv(p, sep="\t", dtype=str, quoting=csv.QUOTE_NONE, encoding="utf-8",
                           encoding_errors="replace", on_bad_lines="skip")
    return pd.read_csv(p, dtype=str, encoding="utf-8", encoding_errors="replace", on_bad_lines="skip")


def _col(df: pd.DataFrame, *names: str) -> str | None:
    lower = {c.lower().strip(): c for c in df.columns}
    for n in names:
        if n in lower:
            return lower[n]
    return None


def _element_weights(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    soc, name = _col(df, "o*net-soc code"), _col(df, "element name")
    scale, val = _col(df, "scale id"), _col(df, "data value")
    d = df[[soc, name, scale, val]].copy()
    d.columns = ["soc", "name", "scale", "val"]
    d["val"] = pd.to_numeric(d["val"], errors="coerce")
    sup, nr = _col(df, "recommend suppress"), _col(df, "not relevant")
    if sup:   # O*NET flags unreliable estimates; drop them
        d = d[~(df[sup].astype(str).str.upper() == "Y")]
    if nr:    # elements flagged "not relevant" for an occupation are removed for both scales
        bad = df.loc[df[nr].astype(str).str.upper() == "Y", [soc, name]].drop_duplicates()
        bad_keys = set(zip(bad[soc], bad[name]))
        d = d[[(a, b) not in bad_keys for a, b in zip(d["soc"], d["name"])]]
    p = d.pivot_table(index=["soc", "name"], columns="scale", values="val", aggfunc="mean")
    imp = ((p["IM"] - 1) / 4).clip(0, 1) if "IM" in p else None
    lvl = (p["LV"] / 7).clip(0, 1) if "LV" in p else None
    if imp is not None and lvl is not None:
        w = (0.6 * imp + 0.4 * lvl).fillna(imp)
    else:
        w = imp if imp is not None else lvl
    out: dict[str, dict[str, float]] = {}
    for (s, n), v in w.dropna().items():
        out.setdefault(s, {})[n] = float(v)
    return out


def load_onet(onet_dir: str | Path) -> OnetData:
    onet_dir = Path(onet_dir)
    occ = _read_table(onet_dir, "Occupation Data")
    if occ is None:
        raise FileNotFoundError(
            f"O*NET 'Occupation Data' file not found under {onet_dir}. Download the O*NET database "
            "(text or Excel release) from https://www.onetcenter.org/database.html and unzip it there, "
            "or run `python scripts/make_sample_data.py` to generate a small synthetic demo set.")
    occupations = pd.DataFrame({
        "soc": occ[_col(occ, "o*net-soc code")],
        "title": occ[_col(occ, "title")],
        "description": occ[_col(occ, "description")].fillna(""),
    }).drop_duplicates("soc").reset_index(drop=True)
    data = OnetData(occupations=occupations)
    data.files_used["Occupation Data"] = _find(onet_dir, "Occupation Data").name
    for stem in ("Skills", "Knowledge", "Technology Skills", "Interests", "Work Styles", "Job Zones",
                 "Related Occupations", "Education"):
        f = _find(onet_dir, stem)
        if f is None:
            data.files_missing.append(stem)
        else:
            data.files_used[stem] = f.name

    for stem, is_skill in (("Skills", True), ("Knowledge", False)):
        df = _read_table(onet_dir, stem)
        if df is None:
            continue
        for soc, d in _element_weights(df).items():
            for name, w in d.items():
                if is_skill and name.lower() in SOFT_ELEMENTS:
                    data.soft.setdefault(soc, {})[name] = w
                else:
                    data.hard.setdefault(soc, {})[name] = w

    tech = _read_table(onet_dir, "Technology Skills")
    if tech is not None:
        soc, ex = _col(tech, "o*net-soc code"), _col(tech, "example", "workplace example")
        hot, dem = _col(tech, "hot technology"), _col(tech, "in demand")
        for _, r in tech.iterrows():
            w = 0.55
            if hot and str(r[hot]).strip().upper() == "Y":
                w += 0.2
            if dem and str(r[dem]).strip().upper() == "Y":
                w += 0.2
            e = str(r[ex]).strip()
            if e and e.lower() != "nan":
                d = data.tech.setdefault(r[soc], {})
                d[e] = max(d.get(e, 0.0), w)

    interests = _read_table(onet_dir, "Interests")
    if interests is not None:
        sc = _col(interests, "scale id")
        if sc:
            interests = interests[interests[sc] == "OI"]
        d = pd.DataFrame({"soc": interests[_col(interests, "o*net-soc code")],
                          "name": interests[_col(interests, "element name")],
                          "val": pd.to_numeric(interests[_col(interests, "data value")], errors="coerce")})
        d["val"] = ((d["val"] - 1) / 6).clip(0, 1)
        piv = d.pivot_table(index="soc", columns="name", values="val", aggfunc="mean")
        data.riasec = piv.reindex(columns=RIASEC)

    ws = _read_table(onet_dir, "Work Styles")
    if ws is not None:
        sc = _col(ws, "scale id")
        if sc:
            ws = ws[ws[sc] == "IM"]
        d = pd.DataFrame({"soc": ws[_col(ws, "o*net-soc code")],
                          "name": ws[_col(ws, "element name")].str.lower().str.strip(),
                          "val": pd.to_numeric(ws[_col(ws, "data value")], errors="coerce")})
        d["trait"] = d["name"].map(WORKSTYLE_TO_BIG5)
        d = d.dropna(subset=["trait", "val"])
        d["val"] = ((d["val"] - 1) / 4).clip(0, 1)
        if len(d):
            data.workstyle = d.pivot_table(index="soc", columns="trait", values="val",
                                           aggfunc="mean").reindex(columns=BIG5)

    jz = _read_table(onet_dir, "Job Zones")
    if jz is not None:
        data.job_zone = pd.Series(pd.to_numeric(jz[_col(jz, "job zone")], errors="coerce").values,
                                  index=jz[_col(jz, "o*net-soc code")].values)
        data.job_zone = data.job_zone[~data.job_zone.index.duplicated()]

    if data.job_zone is None:
        edu = _read_table(onet_dir, "Education")
        if edu is not None:
            data.job_zone = job_zone_from_education(edu)
            data.notes.append("Job Zones file not found: preparation level (1-5) derived from the "
                              "'Required Level of Education' survey data.")
    if "Work Styles" in data.files_missing:
        data.notes.append("Work Styles file not found: personality (Big Five) scoring is disabled until it is added.")

    rel = _read_table(onet_dir, "Related Occupations")
    if rel is not None:
        a, b = _col(rel, "o*net-soc code"), _col(rel, "related o*net-soc code")
        for s, g in rel.groupby(a):
            data.related[s] = list(g[b])
    return data


# O*NET "Required Level of Education" categories (1..12) -> Job Zone style preparation level (1..5)
_EDU_CAT_TO_ZONE = {1: 1, 2: 2, 3: 3, 4: 3, 5: 3, 6: 4, 7: 4, 8: 5, 9: 5, 10: 5, 11: 5, 12: 5}


def job_zone_from_education(edu: pd.DataFrame) -> pd.Series:
    """Median respondent education category per occupation, mapped to a 1-5 preparation level."""
    soc, name = _col(edu, "o*net-soc code"), _col(edu, "element name")
    cat, val, scale = _col(edu, "category"), _col(edu, "data value"), _col(edu, "scale id")
    sup = _col(edu, "recommend suppress")
    d = edu[edu[name].astype(str).str.contains("Required Level of Education", case=False, na=False)]
    if scale:
        d = d[d[scale] == "RL"]
    if sup:
        d = d[~(d[sup].astype(str).str.upper() == "Y")]
    d = pd.DataFrame({"soc": d[soc], "cat": pd.to_numeric(d[cat], errors="coerce"),
                      "v": pd.to_numeric(d[val], errors="coerce")}).dropna()
    out = {}
    for s_, g in d.groupby("soc"):
        g = g.sort_values("cat")
        total = g["v"].sum()
        if total <= 0:
            continue
        cum = g["v"].cumsum() / total
        median_cat = int(g.loc[cum >= 0.5, "cat"].iloc[0])
        out[s_] = float(_EDU_CAT_TO_ZONE.get(median_cat, np.nan))
    return pd.Series(out, dtype=float)
