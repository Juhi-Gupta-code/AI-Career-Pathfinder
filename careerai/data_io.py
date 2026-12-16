"""Loaders for the two Kaggle datasets (schemas are auto-detected).

Resume dataset: a CSV with a text column (Resume_str / Resume / ...) and a Category column.
Career dataset: a CSV with a role/career column and one or more skill columns. Datasets
with several rows per role (e.g. one row per student) are aggregated automatically.
If auto-detection fails for your file, pass the column names explicitly.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RESUME_TEXT_COLS = ("resume_str", "resume", "resume_text", "text", "cv", "resume_html")
RESUME_CAT_COLS = ("category", "label", "job_category", "class", "domain")
CAREER_ROLE_COLS = ("job_role", "job role", "role", "career", "job_title", "job title", "title", "occupation",
                    "career_path", "recommended career", "career choice", "suggested job role", "job")
CAREER_DESC_COLS = ("description", "job_description", "job description", "summary", "about", "interests",
                    "interest", "hobbies")


TABLE_EXTS = (".csv", ".xlsx", ".xls")


def find_csv(path: str | Path) -> Path | None:
    """First table file (csv / xlsx) at a path or inside a folder."""
    p = Path(path)
    if p.is_file():
        return p
    if p.is_dir():
        files = sorted(f for f in p.iterdir() if f.suffix.lower() in TABLE_EXTS and not f.name.startswith("~$"))
        return files[0] if files else None
    return None


def _pick(columns, candidates):
    lower = {c.lower().strip(): c for c in columns}
    for c in candidates:
        if c in lower:
            return lower[c]
    return None


def _read_csv(p: Path) -> pd.DataFrame:
    if p.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(p)
    for enc in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(p, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Cannot decode {p}")


def load_resumes(path: str | Path, text_col: str | None = None, cat_col: str | None = None,
                 min_chars: int = 80) -> pd.DataFrame | None:
    """Load + clean the resume dataset. A cleaning report is attached as ``df.attrs["quality"]``.

    Cleaning: drop empty/too-short texts, drop rows without a category, normalise category names,
    collapse whitespace, and remove exact duplicate resumes (duplicates that land in both the train
    and the test split would inflate accuracy).
    """
    p = find_csv(path)
    if p is None:
        return None
    df = _read_csv(p)
    tc = text_col or _pick(df.columns, RESUME_TEXT_COLS)
    cc = cat_col or _pick(df.columns, RESUME_CAT_COLS)
    if tc is None or cc is None:
        raise ValueError(f"Could not detect resume text/category columns in {p.name}; found {list(df.columns)}. "
                         "Pass text_col= and cat_col=.")
    out = pd.DataFrame({"text": df[tc].fillna("").astype(str), "category": df[cc].fillna("").astype(str).str.strip()})
    q = {"file": p.name, "rows_raw": int(len(out))}
    bad_cat = out["category"].isin(["", "nan", "None"])
    out["text"] = out["text"].str.replace(r"\s+", " ", regex=True).str.strip()
    short = out["text"].str.len() < min_chars
    q["removed_missing_category"] = int(bad_cat.sum())
    q["removed_empty_or_short_text"] = int((short & ~bad_cat).sum())
    out = out[~bad_cat & ~short]
    dup = out.duplicated(subset=["text"], keep="first")
    q["removed_duplicate_text"] = int(dup.sum())
    out = out[~dup].reset_index(drop=True)
    vc = out["category"].value_counts()
    q.update(rows_final=int(len(out)), n_categories=int(vc.size), smallest_class=f"{vc.index[-1]} ({int(vc.iloc[-1])})",
             largest_class=f"{vc.index[0]} ({int(vc.iloc[0])})", median_text_chars=int(out["text"].str.len().median()))
    out.attrs["quality"] = q
    return out


def load_career_dataset(path: str | Path, role_col: str | None = None, skills_cols: list[str] | None = None,
                        desc_col: str | None = None) -> pd.DataFrame | None:
    """Return a frame with columns role, skills (joined text), description."""
    p = find_csv(path)
    if p is None:
        return None
    df = _read_csv(p)
    n_raw = len(df)
    df = df.drop_duplicates().reset_index(drop=True)        # only rows identical in EVERY column
    n_exact_dups = n_raw - len(df)
    rc = role_col or _pick(df.columns, CAREER_ROLE_COLS)
    if rc is None:
        cands = [c for c in df.columns if any(w in c.lower() for w in ("career", "role", "job", "occupation"))]
        rc = cands[0] if cands else None
    sk = skills_cols or [c for c in df.columns if "skill" in c.lower()]
    if rc is None or not sk:
        raise ValueError(f"Could not detect role/skills columns in {p.name}; found {list(df.columns)}. "
                         "Pass role_col= and skills_cols=.")
    dc = desc_col or _pick(df.columns, CAREER_DESC_COLS)
    skills = df[sk].fillna("").astype(str).agg(", ".join, axis=1)
    out = pd.DataFrame({
        "role": df[rc].fillna("").astype(str).str.strip(),
        "skills": skills,
        "description": df[dc].fillna("").astype(str) if dc else "",
    })
    q = {"file": p.name, "rows_raw": int(n_raw), "removed_duplicate_rows": int(n_exact_dups)}
    n_before = len(out)
    out = out[(out["role"] != "") & (out["role"].str.lower() != "nan")]
    out = out[out["skills"].str.strip() != ""].reset_index(drop=True)
    q["removed_missing_role_or_skills"] = n_before - int(len(out))
    q["rows_final"], q["n_roles"] = int(len(out)), int(out["role"].nunique())
    out.attrs["quality"] = q
    return out


def assess_career_signal(df: pd.DataFrame, min_rows: int = 300, alpha: float = 0.01, min_effect: float = 0.10) -> dict:
    """Do the role labels in the career dataset actually depend on the listed skills?

    For every skill we run a chi-square test of independence between "row lists this skill" and
    "role" (Bonferroni corrected) and report Cramer's V as the effect size. If no skill is both
    statistically significant and has a non-trivial effect, the labels carry no usable signal
    (for example randomly generated data) and merging them would only add noise.

    Returns a dict with ``informative`` = True / False, or None when the test does not apply
    (too few rows, or the file is already one aggregated row per role).
    """
    from scipy.stats import chi2_contingency

    n, roles = len(df), df["role"].nunique()
    if n < min_rows or roles > 0.5 * n:
        return {"informative": None, "reason": "test not applicable (small or already aggregated per role)",
                "rows": int(n), "roles": int(roles)}
    skill_sets = df["skills"].str.replace("\n", ",").str.split(",").apply(lambda xs: {x.strip().lower() for x in xs if x.strip()})
    vocab = sorted({s for xs in skill_sets for s in xs})
    if len(vocab) < 2:
        return {"informative": None, "reason": "fewer than 2 distinct skills", "rows": int(n), "roles": int(roles)}
    results = []
    for sk in vocab:
        has = skill_sets.apply(lambda xs: sk in xs).to_numpy()
        if has.sum() < 5 or (~has).sum() < 5:
            continue
        table = pd.crosstab(df["role"].to_numpy(), has)
        chi2, pval, _, _ = chi2_contingency(table)
        results.append((sk, float(pval), float(np.sqrt(chi2 / n))))
    if not results:
        return {"informative": None, "reason": "no skill frequent enough to test", "rows": int(n), "roles": int(roles)}
    m = len(results)
    best = min(results, key=lambda r: r[1])
    strongest = max(results, key=lambda r: r[2])
    informative = any(p * m < alpha and v >= min_effect for _, p, v in results)
    return {"informative": bool(informative), "rows": int(n), "roles": int(roles), "skills_tested": m,
            "smallest_p_bonferroni": min(1.0, best[1] * m), "max_cramers_v": round(strongest[2], 4),
            "strongest_skill": strongest[0],
            "reason": ("skills are associated with roles" if informative else
                       f"role labels show no practical association with the listed skills (largest effect size Cramer's V = "
                       f"{strongest[2]:.3f}, below the {min_effect} threshold); the labels look random or uninformative")}
