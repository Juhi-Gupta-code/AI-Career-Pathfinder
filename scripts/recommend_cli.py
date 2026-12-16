"""Command-line interface.

Examples
  python scripts/recommend_cli.py --skills "python, sql, statistics, machine learning:beginner" --education "bachelor's degree"
  python scripts/recommend_cli.py --resume my_resume.pdf --quiz          # answer the questionnaire interactively
  python scripts/recommend_cli.py --skills "figma, html" --answers answers.json --json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from careerai.pipeline import load_all  # noqa: E402
from careerai.questionnaire import ITEMS, SCALE, score_questionnaire  # noqa: E402
from careerai.recommender import COMPONENT_LABELS, CareerRecommender  # noqa: E402
from careerai.resume_parser import read_resume_file  # noqa: E402
from careerai.roadmap import build_roadmap, report_markdown  # noqa: E402
from careerai.user import EDUCATION_ZONES, build_user_profile  # noqa: E402


def ask_quiz() -> dict:
    print("Answer 1-5 (" + ", ".join(f"{k}={v}" for k, v in SCALE.items()) + ")")
    ans = {}
    for it in ITEMS:
        while True:
            v = input(f"{it.text} [1-5]: ").strip()
            if v in {"1", "2", "3", "4", "5"}:
                ans[it.id] = int(v)
                break
    return ans


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skills", default="")
    ap.add_argument("--resume", help="path to .pdf/.docx/.txt resume")
    ap.add_argument("--answers", help="JSON file {item_id: 1..5}")
    ap.add_argument("--quiz", action="store_true", help="answer questionnaire interactively")
    ap.add_argument("--education", choices=list(EDUCATION_ZONES), default=None)
    ap.add_argument("--experience", type=float, default=None, help="years of experience")
    ap.add_argument("--hours-per-week", type=float, default=8.0)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--json", action="store_true", help="print JSON instead of markdown")
    ap.add_argument("--out", help="write report to this file")
    a = ap.parse_args()

    db, clf = load_all()
    vocab = db.vocab
    answers = json.loads(Path(a.answers).read_text()) if a.answers else (ask_quiz() if a.quiz else None)
    q = score_questionnaire(answers) if answers else None
    resume_text = read_resume_file(a.resume) if a.resume else ""
    user = build_user_profile(vocab, a.skills, resume_text, q, a.education, a.experience)
    res = CareerRecommender(db, clf).recommend(user, a.top)
    roadmaps = [build_roadmap(r, user, vocab, a.hours_per_week) for r in res.recs]
    if a.json:
        text = json.dumps({"weights_used": res.weights_used, "notes": res.notes,
                           "recommendations": [{**r.to_dict(), "roadmap": rm.to_dict()} for r, rm in zip(res.recs, roadmaps)]},
                          indent=2, default=float)
    else:
        text = report_markdown(res, user, roadmaps)
        if res.notes:
            text += "\n\nNotes: " + " ".join(res.notes)
    if a.out:
        Path(a.out).write_text(text)
        print(f"Report written to {a.out}")
    else:
        print(text)


if __name__ == "__main__":
    main()
