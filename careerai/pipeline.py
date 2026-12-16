"""Build (or load) the career knowledge base and the resume classifier."""
from __future__ import annotations

import json
import os
from pathlib import Path

import joblib

from . import config
from .classifier import ResumeClassifier
from .data_io import assess_career_signal, load_career_dataset, load_resumes
from .onet_loader import load_onet
from .profiles import CareerBuilder, CareerDB, build_vocab


def build_all(data_dir: str | Path | None = None, artifact_dir: str | Path | None = None, log=print):
    data_dir = Path(data_dir) if data_dir else config.DATA_DIR
    artifact_dir = Path(artifact_dir) if artifact_dir else config.ARTIFACT_DIR
    artifact_dir.mkdir(parents=True, exist_ok=True)

    log("[1/5] Loading O*NET ...")
    onet = load_onet(data_dir / "onet")
    vocab, canon = build_vocab(onet)
    log(f"  {len(onet.occupations)} occupations, {len(vocab.phrase_to_key)} skill phrases in vocabulary")
    log("  files used: " + ", ".join(f"{k}={v}" for k, v in onet.files_used.items()))
    for n in onet.notes:
        log("  NOTE: " + n)
    quality: dict = {"onet": {"occupations": int(len(onet.occupations)), "files_used": onet.files_used,
                              "files_missing": onet.files_missing, "notes": onet.notes}}

    builder = CareerBuilder(onet, vocab, canon, log=log)
    builder.add_base()

    log("[2/5] Loading career dataset ...")
    career_df = load_career_dataset(data_dir / "career", role_col=config.CAREER_ROLE_COL,
                                    skills_cols=config.CAREER_SKILL_COLS)
    if career_df is None:
        log("  (no career dataset found - skipping)")
    else:
        cq = dict(career_df.attrs.get("quality", {}))
        log(f"  {cq.get('rows_raw')} rows read, {cq.get('removed_duplicate_rows', 0)} duplicates and "
            f"{cq.get('removed_missing_role_or_skills', 0)} incomplete rows removed -> {len(career_df)} rows, "
            f"{career_df['role'].nunique()} roles")
        signal = assess_career_signal(career_df)
        cq["signal_test"] = signal
        force = os.environ.get("CAREER_AI_FORCE_CAREER_DATASET") == "1"
        if signal["informative"] is False and not force:
            cq["used_in_model"] = False
            log("  WARNING: career dataset NOT merged - " + signal["reason"] + ". "
                "(set CAREER_AI_FORCE_CAREER_DATASET=1 to merge it anyway)")
        else:
            cq["used_in_model"] = True
            builder.add_career_dataset(career_df)
        quality["career_dataset"] = cq

    extra_path = data_dir / "extra" / "extra_roles.csv"
    if extra_path.exists():
        import pandas as pd
        builder.add_extra_roles(pd.read_csv(extra_path).fillna(""))

    log("[3/5] Training resume classifier ...")
    resumes = load_resumes(data_dir / "resume", text_col=config.RESUME_TEXT_COL, cat_col=config.RESUME_CAT_COL)
    clf, metrics = None, {}
    if resumes is None:
        log("  (no resume dataset found - classifier disabled)")
    else:
        rq = dict(resumes.attrs.get("quality", {}))
        log(f"  {rq.get('rows_raw')} resumes read, removed {rq.get('removed_duplicate_text', 0)} duplicates, "
            f"{rq.get('removed_empty_or_short_text', 0)} empty/short, {rq.get('removed_missing_category', 0)} without category "
            f"-> {rq.get('rows_final')} resumes in {rq.get('n_categories')} categories")
        quality["resume_dataset"] = rq
        clf = ResumeClassifier()
        metrics["resume_classifier"] = clf.fit(resumes)
        log(f"  {metrics['resume_classifier']}")
        builder.add_resume_evidence(resumes, clf.classes)

    log("[4/5] Filling gaps and finalising profiles ...")
    builder.fill_gaps()
    db = builder.finalize()

    log("[5/5] Saving artifacts ...")
    joblib.dump(db, artifact_dir / "careerdb.joblib")
    if clf is not None:
        clf.save(artifact_dir / "resume_classifier.joblib")
    metrics["build_stats"] = db.stats
    metrics["data_quality"] = quality
    (artifact_dir / "data_quality.json").write_text(json.dumps(quality, indent=2, default=float))
    (artifact_dir / "build_report.json").write_text(json.dumps(metrics, indent=2, default=float))
    log(f"Done: {db.n} careers.")
    return db, clf, metrics


def load_all(data_dir=None, artifact_dir=None, log=print) -> tuple[CareerDB, ResumeClassifier | None]:
    artifact_dir = Path(artifact_dir) if artifact_dir else config.ARTIFACT_DIR
    p = artifact_dir / "careerdb.joblib"
    if not p.exists():
        db, clf, _ = build_all(data_dir, artifact_dir, log=log)
        return db, clf
    db = joblib.load(p)
    cp = artifact_dir / "resume_classifier.joblib"
    return db, (ResumeClassifier.load(cp) if cp.exists() else None)
