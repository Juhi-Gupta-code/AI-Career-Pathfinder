"""Offline sanity evaluation (self-retrieval + component ablation). See careerai/evaluation.py.

    python scripts/evaluate.py [--n 200]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from careerai import config  # noqa: E402
from careerai.evaluation import ablation  # noqa: E402
from careerai.pipeline import load_all  # noqa: E402
from careerai.recommender import CareerRecommender  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    db, clf = load_all()
    res = ablation(CareerRecommender(db, clf), n=a.n)
    rep = config.ARTIFACT_DIR / "build_report.json"
    if rep.exists():
        print("Resume classifier (held-out split):", json.dumps(json.loads(rep.read_text()).get("resume_classifier")))
    print(f"\nSelf-retrieval (simulated user knows 60% of a career's core skills + 3 random skills), n={res['full']['n']}")
    print(f"{'setting':<22}{'hit@1':>8}{'hit@3':>8}{'hit@5':>8}{'MRR':>8}")
    for k, v in res.items():
        print(f"{k:<22}{v['hit@1']:>8.2f}{v['hit@3']:>8.2f}{v['hit@5']:>8.2f}{v['mrr']:>8.2f}")
    print("\nNote: proxy metrics only; validate with real users (see README).")
