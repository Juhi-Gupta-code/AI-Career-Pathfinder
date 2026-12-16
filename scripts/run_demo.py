"""Run the recommender on a few example personas and print a compact summary.

    python scripts/run_demo.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from careerai.pipeline import load_all  # noqa: E402
from careerai.questionnaire import ITEMS, score_questionnaire  # noqa: E402
from careerai.recommender import CareerRecommender  # noqa: E402
from careerai.user import build_user_profile  # noqa: E402


def answers_for(riasec_high: str, big: dict[str, int]) -> dict:
    """Build a questionnaire answer set: strong interest in the given RIASEC letters."""
    ans = {}
    for it in ITEMS:
        if it.dim in ("Realistic", "Investigative", "Artistic", "Social", "Enterprising", "Conventional"):
            ans[it.id] = 5 if it.dim[0] in riasec_high else 2
        else:
            hi = big.get(it.dim, 3)
            ans[it.id] = (6 - hi) if it.reverse else hi
    return ans


PERSONAS = {
    "Student with data skills": dict(
        skills="python, sql, statistics, pandas, data visualization, excel",
        answers=answers_for("IC", dict(Openness=4, Conscientiousness=4, Extraversion=2, Agreeableness=3, Stability=3)),
        education="bachelor's degree"),
    "Creative who codes a little": dict(
        skills="html, css, figma, photoshop, javascript:beginner",
        answers=answers_for("AE", dict(Openness=5, Conscientiousness=3, Extraversion=4, Agreeableness=4, Stability=3)),
        education="diploma / associate"),
    "Commerce graduate": dict(
        skills="accounting, excel, tally, communication",
        answers=answers_for("CE", dict(Openness=2, Conscientiousness=5, Extraversion=3, Agreeableness=3, Stability=4)),
        education="bachelor's degree"),
    "People-oriented, no technical skills yet": dict(
        skills="communication, teamwork",
        answers=answers_for("SE", dict(Openness=3, Conscientiousness=4, Extraversion=5, Agreeableness=5, Stability=4)),
        education="high school"),
}

if __name__ == "__main__":
    db, clf = load_all()
    rec = CareerRecommender(db, clf)
    for name, p in PERSONAS.items():
        user = build_user_profile(db.vocab, p["skills"], "", score_questionnaire(p["answers"]), p["education"])
        res = rec.recommend(user, 5)
        print(f"\n=== {name}  (Holland {user.holland_code}) ===")
        for r in res.recs:
            miss = ", ".join(m["skill"] for m in r.missing[:3])
            print(f"{r.rank}. {r.title:<45} {r.score:5.1f}%  cov={r.coverage:.0%}  missing: {miss}")
