"""End-to-end tests on the synthetic sample data (generated into a temp folder)."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from careerai.evaluation import self_retrieval  # noqa: E402
from careerai.pipeline import build_all  # noqa: E402
from careerai.questionnaire import ITEMS, random_answers, score_questionnaire  # noqa: E402
from careerai.recommender import CareerRecommender  # noqa: E402
from careerai.resume_parser import parse_resume  # noqa: E402
from careerai.roadmap import build_roadmap, report_markdown  # noqa: E402
from careerai.skills import build_curated_vocab  # noqa: E402
from careerai.user import build_user_profile, parse_skill_text  # noqa: E402


@pytest.fixture(scope="session")
def system(tmp_path_factory):
    d = tmp_path_factory.mktemp("sample")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_sample_data.py"), "--out", str(d / "data")], check=True,
                   capture_output=True)
    db, clf, metrics = build_all(d / "data", d / "artifacts", log=lambda *_: None)
    return db, clf, CareerRecommender(db, clf), metrics


def test_skill_extraction():
    v = build_curated_vocab()
    assert set(v.extract("Experienced in Python, SQL and machine learning.")) >= {"python", "sql", "machine learning"}
    assert "r" not in v.extract("Our R&D team was great")            # ambiguous 'R' ignored in prose
    assert "r" in v.extract("python, r, sql", list_mode=True)         # but matched in a skill list
    assert "c++" in v.extract("Skills: C++, Java, Git")
    assert "ci/cd" in v.extract("Built CI/CD pipelines")


def test_skill_levels_and_unknowns():
    v = build_curated_vocab()
    skills, unknown = parse_skill_text(v, "python:advanced, sql (beginner), quantum basket weaving")
    assert skills["python"] == 1.0 and skills["sql"] == 0.5
    assert "quantum basket weaving" in unknown


def test_resume_parser():
    v = build_curated_vocab()
    info = parse_resume("MBA graduate with 6 years of experience. Skills: Excel, Sales, CRM", v)
    assert info["education_zone"] == 5 and info["years_experience"] == 6.0 and "excel" in info["skills"]


def test_questionnaire_scoring():
    s = score_questionnaire(random_answers(1))
    assert s["riasec"].shape == (6,) and s["big5"].shape == (5,)
    assert np.all((0 <= s["riasec"]) & (s["riasec"] <= 1)) and len(s["holland_code"]) == 3
    all_a = score_questionnaire({it.id: 5 for it in ITEMS})
    assert np.allclose(all_a["riasec"], 1.0)
    # reverse-scored items: agreeing with every item cancels out for Big Five
    assert np.allclose(all_a["big5"], 0.5)


def test_build_fills_gaps(system):
    db, clf, rec, metrics = system
    assert db.n > 25                                   # O*NET + roles added from the career dataset
    new = db.careers[db.careers.source == "career_dataset"]
    assert len(new) > 0 and not np.isnan(db.riasec).any() and not np.isnan(db.big5).any()
    assert all("interests" in s for s in new.imputed)  # imputed, not left empty
    assert metrics["resume_classifier"]["accuracy"] > 0.8


def test_recommend_data_profile(system):
    db, clf, rec, _ = system
    user = build_user_profile(db.vocab, "python, sql, statistics, pandas, machine learning, data visualization")
    res = rec.recommend(user, 5)
    titles = " | ".join(r.title for r in res.recs)
    assert len(res.recs) == 5 and ("Data" in titles)
    top = res.recs[0]
    assert top.matched and top.missing and 0 <= top.score <= 100
    assert not set(m["key"] for m in top.missing) & set(m["key"] for m in top.matched)


def test_questionnaire_changes_ranking(system):
    db, clf, rec, _ = system
    base = "communication, excel"
    social = {it.id: (5 if it.dim == "Social" else 1) for it in ITEMS if it.dim in
              ("Realistic", "Investigative", "Artistic", "Social", "Enterprising", "Conventional")}
    invest = {it.id: (5 if it.dim == "Investigative" else 1) for it in ITEMS if it.id in social}
    r1 = rec.recommend(build_user_profile(db.vocab, base, questionnaire=score_questionnaire(social)), 5)
    r2 = rec.recommend(build_user_profile(db.vocab, base, questionnaire=score_questionnaire(invest)), 5)
    assert [r.title for r in r1.recs] != [r.title for r in r2.recs]
    assert "interests" in r1.weights_used


def test_partial_inputs_and_empty_input(system):
    db, clf, rec, _ = system
    only_q = build_user_profile(db.vocab, questionnaire=score_questionnaire(random_answers(3)))
    assert len(rec.recommend(only_q, 5).recs) == 5
    with pytest.raises(ValueError):
        rec.recommend(build_user_profile(db.vocab), 5)


def test_roadmap(system):
    db, clf, rec, _ = system
    user = build_user_profile(db.vocab, "python, excel")
    res = rec.recommend(user, 5)
    r = res.recs[0]
    rm = build_roadmap(r, user, db.vocab, hours_per_week=10)
    assert rm.phases and rm.total_weeks >= 1
    names = [s.key for p in rm.phases for s in p.steps]
    assert len(names) == len(set(names))
    # prerequisites must come before the skills that need them
    pos = {k: i for i, k in enumerate(names)}
    from careerai.roadmap import KB
    for k in names:
        for dep in (KB[k][1]["prereqs"] if k in KB else []):
            dep = dep.lower()
            if dep in pos:
                assert pos[dep] < pos[k]
    assert "Roadmap" in report_markdown(res, user, [build_roadmap(x, user, db.vocab) for x in res.recs])


def test_self_retrieval_is_better_than_chance(system):
    _, _, rec, _ = system
    m = self_retrieval(rec, n=60)
    assert m["hit@5"] > 0.7
