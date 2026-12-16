"""Data-handling tests: resume cleaning, career-label validity check, O*NET CSV file-name aliases."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from careerai import onet_loader as ol  # noqa: E402
from careerai.classifier import ResumeClassifier  # noqa: E402
from careerai.data_io import assess_career_signal, load_career_dataset, load_resumes  # noqa: E402

LONG = " experienced professional with several years of relevant work history, skills, projects and education listed here."


def test_resume_cleaning_removes_duplicates_empty_and_missing_category(tmp_path):
    df = pd.DataFrame({
        "Resume_str": ["HR manager recruitment payroll" + LONG, "HR manager recruitment payroll" + LONG,   # duplicate
                       "hi", "Chef kitchen menu catering" + LONG, "Chef  kitchen   menu catering " + LONG + " extra", None],
        "Category": ["HR", "HR", "HR", "CHEF", "CHEF", "CHEF"]})
    df.to_csv(tmp_path / "r.csv", index=False)
    out = load_resumes(tmp_path / "r.csv")
    q = out.attrs["quality"]
    assert q["removed_duplicate_text"] == 1 and q["removed_empty_or_short_text"] >= 2
    assert len(out) == 3 and set(out["category"]) == {"HR", "CHEF"}
    assert "  " not in out["text"].iloc[0]                                   # whitespace collapsed


def test_career_signal_flags_random_labels_but_accepts_real_ones():
    rng = np.random.default_rng(0)
    skills = ["python", "sql", "excel", "writing", "sales", "design"]
    rows = [{"role": rng.choice(["A", "B", "C", "D"]), "skills": ", ".join(rng.choice(skills, 3, replace=False))} for _ in range(1500)]
    random_df = pd.DataFrame(rows)
    assert assess_career_signal(random_df)["informative"] is False
    real = []
    for _ in range(1500):
        r = rng.choice(["A", "B", "C", "D"])
        pool = {"A": ["python", "sql"], "B": ["writing", "design"], "C": ["sales", "excel"], "D": ["python", "writing"]}[r]
        real.append({"role": r, "skills": ", ".join(list(pool) + [rng.choice(skills)])})
    assert assess_career_signal(pd.DataFrame(real))["informative"] is True
    assert assess_career_signal(random_df.head(40))["informative"] is None   # too small to test


def test_career_loader_reads_xlsx_and_removes_only_exact_duplicates(tmp_path):
    df = pd.DataFrame({"Education Level": ["BSc", "BSc", "MSc"], "Skills": ["Python, SQL", "Python, SQL", "Python, SQL"],
                       "Certifications": [None, None, "AWS"], "Recommended Career": ["Analyst", "Analyst", "Analyst"]})
    df.to_excel(tmp_path / "c.xlsx", index=False)
    out = load_career_dataset(tmp_path / "c.xlsx")
    assert out.attrs["quality"]["removed_duplicate_rows"] == 1 and len(out) == 2   # same role+skills but different columns are kept


def test_onet_csv_exports_with_alternative_file_names(tmp_path):
    d = tmp_path / "onet"; d.mkdir()
    pd.DataFrame({"O*NET-SOC Code": ["11-1011.00", "15-1252.00"], "Title": ["Chief Executives", "Software Developers"],
                  "Description": ["Lead.", "Build, software."]}).to_csv(d / "occupation_data.csv", index=False)
    rows = [(c, n, s, v) for c in ("11-1011.00", "15-1252.00") for n in ("Critical Thinking", "Programming")
            for s, v in (("IM", 4.0), ("LV", 5.0))]
    pd.DataFrame(rows, columns=["O*NET-SOC Code", "Element Name", "Scale ID", "Data Value"]).assign(
        **{"Recommend Suppress": "N", "Not Relevant": "N"}).to_csv(d / "essential_skills.csv", index=False)
    pd.DataFrame({"O*NET-SOC Code": ["15-1252.00"], "Element Name": ["Development environment software"],
                  "Workplace Example": ["Python"], "Hot Technology": ["Y"], "In Demand": ["N"]}).to_csv(d / "software_skills.csv", index=False)
    edu = pd.DataFrame({"O*NET-SOC Code": ["15-1252.00"] * 3, "Element Name": ["Required Level of Education"] * 3, "Scale ID": ["RL"] * 3,
                        "Category": ["5", "6", "8"], "Data Value": [10.0, 70.0, 20.0]}).assign(**{"Recommend Suppress": "N"})
    edu.to_csv(d / "education.csv", index=False)
    data = ol.load_onet(d)
    assert len(data.occupations) == 2
    assert data.files_used["Skills"] == "essential_skills.csv" and data.files_used["Technology Skills"] == "software_skills.csv"
    assert "Work Styles" in data.files_missing and data.workstyle is None
    assert data.job_zone["15-1252.00"] == 4.0                                    # median respondent = bachelor's -> zone 4


def test_resume_classifier_default_is_random_forest_and_round_trips(tmp_path):
    res = pd.DataFrame({"text": [f"recruitment payroll onboarding hr {i}" + LONG for i in range(12)] +
                                [f"kitchen menu catering chef {i}" + LONG for i in range(12)],
                        "category": ["HR"] * 12 + ["CHEF"] * 12})
    clf = ResumeClassifier()
    m = clf.fit(res)
    assert m["algorithm"] == "random_forest" and clf.classes == ["CHEF", "HR"]
    clf.save(tmp_path / "m.joblib")
    back = ResumeClassifier.load(tmp_path / "m.joblib")
    p = back.predict_proba("chef kitchen menu")
    assert back.classes[int(np.argmax(p))] == "CHEF" and back.algorithm == "random_forest"
