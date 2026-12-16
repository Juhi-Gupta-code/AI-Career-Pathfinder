# Career Pathfinder: career recommendation system

Takes **skills**, a **résumé** (PDF / DOCX / TXT) and/or an **interest questionnaire** and returns the **five closest
occupations**, each with **skills you have, skills to strengthen, skills still missing** and a **phased study plan**.

It combines three datasets: the **O\*NET** occupational database, the **Kaggle résumé dataset** and the **Kaggle career
dataset**. The career dataset is tested for usefulness first (see *Data*), and the website explains how every score is built.

---

## 1. Run it

Windows PowerShell (use `py` instead of `python` if `python` is not recognised):

```powershell
cd career_ai
python -m pip install -r requirements.txt
python scripts/build_artifacts.py      # builds the knowledge base + trains the résumé model (about a minute)
python server.py                       # then open http://127.0.0.1:8000
```

Next time you only need `cd career_ai` and `python server.py`. Run `build_artifacts.py` again only if you change the data.

Other commands

```powershell
python scripts/evaluate.py                                   # résumé model + self-retrieval + ablation
python scripts/run_demo.py                                   # five example profiles in the terminal
python scripts/recommend_cli.py --skills "python, sql, statistics" --hours-per-week 10
python -m pytest -q tests                                    # 21 tests
python -m pip install notebook                               # only needed to open the notebooks
jupyter notebook notebooks
```

**Site title, team and college** are set in `web/config.json` (leave `team` / `college` empty to hide them).

---

## 2. Data (`data/`)

| Folder | Files used | Notes |
|---|---|---|
| `data/onet/` | `occupation_data`, `essential_skills`, `knowledge`, `software_skills`, `career_interest_types`, `education` (CSV) | 1,016 occupations. File names of the official O\*NET text release also work (`Occupation Data.txt`, `Skills.txt`, `Technology Skills.txt`, `Interests.txt`, `Work Styles.txt`, `Job Zones.txt`, ...). |
| `data/resume/` | `resume_small.csv` (`Resume_str`, `Category`) | 2,484 résumés in 24 categories. **Text was cut to the first 4,000 characters** to keep the file small. The full Kaggle `Resume.csv` works as well. |
| `data/career/` | `career_dataset_large.xlsx` | 5,000 rows, 12 roles. See below. |
| `data/extra/` | `extra_roles.csv` | 15 modern roles that O\*NET has no title for (Software Engineer, Full Stack, Backend, Frontend, ML Engineer, AI Engineer, Data Analyst, Data Engineer, DevOps, Cloud, SRE, Android, iOS, Game Developer, QA Automation). Each lists skills most important first. They are added as extra careers; the O\*NET occupations are not edited. Edit this file to add more roles, then re-run `python scripts/build_artifacts.py`. |
| `data/clean/` | written by notebook 01 | cleaned copies of the résumé and career files |

If the loader does not detect your columns, set them with environment variables:
`CAREER_AI_RESUME_TEXT_COL`, `CAREER_AI_RESUME_CAT_COL`, `CAREER_AI_CAREER_ROLE_COL`, `CAREER_AI_CAREER_SKILL_COLS` (several columns separated by `|`).

### What cleaning is done (details and numbers: `notebooks/01_data_cleaning.ipynb`)
* **Résumés:** missing categories and texts under 80 characters removed, whitespace collapsed, **exact duplicate résumés removed**
  (they would otherwise appear in both train and test), URLs / e-mails / special characters stripped before vectorising (`C++`, `C#`, `.NET` are kept).
* **O\*NET:** unreliable estimates (`Recommend Suppress = Y`) and not-relevant elements removed; importance and level normalised to 0–1;
  preparation level (Job Zone) derived from the education survey; occupations without skills, interests or education data are
  **estimated from the most similar occupations** and marked as estimated.
* **Career file:** exact duplicate rows removed, blank `Certifications` filled with `None`, then a **label validity check**.

### Two things you need to know about the supplied data
1. **The career spreadsheet is not used by the recommender.** Its `Recommended Career` labels are statistically unrelated to its
   skills, education, specialization, certifications and CGPA: every role lists each skill in roughly 15 to 28% of rows, and Logistic
   Regression and Random Forest score at chance (about 8 to 9% accuracy for 12 roles, the same as always guessing the most common role).
   Merging it would give every role the same ten skills. The build prints a warning and skips it. If you obtain a different career
   file, the same test runs automatically; `CAREER_AI_FORCE_CAREER_DATASET=1` merges a file anyway.
2. **No Work Styles file was supplied, so personality (Big Five) matching is switched off.** The website then asks only the 18
   interest questions. Add O\*NET `Work Styles` (CSV or `Work Styles.txt`) to `data/onet/`, rebuild, and the 10 personality questions
   and the personality score switch on automatically.

---

## 3. How it works

```
O*NET ──────────┐
Kaggle résumés ─┼─► build_artifacts.py ─► knowledge base (per occupation: weighted skills & tools, interests,
Kaggle career ──┘   (clean, merge, fill gaps)   education level, résumé-category affinity)
                                                    │
 typed skills ─┐                                    ▼
 résumé file ──┼─► user profile ─► weighted score from each source you supplied ─► diversity re-rank ─► top 5
 questionnaire ┘                                    │
                                                    ▼
                          matched / to-strengthen / missing skills ─► ordered study plan
```

| Source | Weight | What is compared |
|---|---|---|
| Skill match | 35 % | share of the occupation's 15 core skills and tools you have (O\*NET importance and level, rarer skills count more; skill levels give partial credit) |
| Interests | 20 % | your Holland (RIASEC) profile against the occupation's |
| Résumé / profile similarity | 15 % | TF-IDF cosine between your text and the occupation description (plurals normalised) |
| Résumé-category model | 15 % | which résumé category your text resembles, mapped to occupations |
| Personality | 10 % | **off until Work Styles data is added** |
| Education readiness | 5 % | your education against the occupation's typical preparation |

Sources you do not supply are dropped and the remaining weights rescaled. The résumé-category model is a **Random Forest** on TF-IDF
features; the ranking itself is this weighted score, not a trained classifier. Weights are in `careerai/config.py` and adjustable on the website.

**Techniques:** rule and dictionary skill extraction, TF-IDF, cosine similarity, Random Forest classification, weighted multi-criteria
scoring, nearest-neighbour imputation, MMR-style diversity re-ranking, topological sorting of prerequisites for the study plan.

---

## 4. Notebooks (`notebooks/`, already executed, outputs included)
* **`01_data_cleaning.ipynb`:** profiling of all three datasets (nulls, duplicates, class balance, length), every cleaning step with
  before / after counts, the career-label validity test, O\*NET normalisation, and a summary table of all cleaning actions.
* **`02_model_comparison.ipynb`:** Logistic Regression, Linear SVM, Naive Bayes, k-NN, Decision Tree, Random Forest and Extra Trees on
  résumé-category prediction: 5-fold cross-validation, a small grid search per model, selection **by cross-validation only**, one test
  evaluation with bootstrap intervals, a paired significance test, per-category F1 and a confusion matrix. (XGBoost is included automatically if installed.)

### Results (held-out test set of 497 résumés, 24 categories)
| Model | Accuracy | Macro-F1 | Top-3 |
|---|---|---|---|
| **Random Forest (150 trees, tuned)** | **81.1 %** | **0.752** | **93.6 %** |
| Linear SVM (balanced) | 74.6 % | 0.701 | 92.6 % |
| Logistic Regression (previously used) | 71.0 % | 0.666 | 87.9 % |
| Decision Tree | 68.4 % | 0.645 | 70.8 % |
| Always predict the biggest category | 4.8 % | 0.004 | 12.3 % |

Random Forest beats Logistic Regression by 10.1 points (paired-bootstrap 95 % CI +6.2 to +13.7) and the best linear model by 6.4 points
(CI +3.0 to +9.9), so it is the model the project uses. Caveats: résumés were truncated to 4,000 characters; many Kaggle résumés start
with a job title, which makes the category easier to guess; the smallest categories (for example `BPO`) have only a handful of test
résumés; on short inputs of 150 to 1,200 characters Random Forest and Logistic Regression perform about the same (about 70 %); the
grid searches were deliberately small.

### Recommender evaluation (`scripts/evaluate.py`)
The datasets have no "correct career" labels, so recommendation quality can only be approximated. In the self-retrieval proxy
(a simulated candidate knowing 60 % of an occupation's core skills plus 3 random skills, n = 197) the correct occupation is first in 75 %
of cases and in the top 5 in 87 %. Switching off the skill component drops hit@5 to 69 % and the text component to 74 %. Switching off the
résumé-category model does **not** lower the score (88 %), because the simulated candidates have no résumé text; this test therefore does
not show the classifier's value. **For the final report, run a small user study** (20 to 30 students rate each of their five results from 1 to 5;
compare skills-only with the full model).

---

## 5. Project layout
```
careerai/        engine: onet_loader, data_io, skills, profiles, classifier, recommender, roadmap, questionnaire, resume_parser, pipeline
scripts/         build_artifacts, evaluate, run_demo, recommend_cli, make_sample_data (writes to data_sample/, never to data/)
notebooks/       01_data_cleaning, 02_model_comparison
server.py        website server (Python standard library only) and JSON API
web/             index.html, style.css, app.js, config.json
tests/           pytest suite (builds its own synthetic data, never touches data/)
data/            the datasets
```

API: `GET /api/meta`, `POST /api/extract?filename=cv.pdf` (raw file bytes), `POST /api/recommend`
`{"skills": "python, sql:advanced", "resume_text": "...", "answers": {"R1": 4}, "education": "bachelor's degree", "years": 2, "hours_per_week": 8}`.

To put it online, run `python server.py --host 0.0.0.0 --port 8080` behind HTTPS (nginx, Caddy or a hosting service). Résumés are processed in memory and not stored.

---

## 6. Known limitations
* The résumé classifier reaches about 81% accuracy because several Kaggle categories overlap (Arts, Designer, Digital Media). On résumés it has never seen, a sensible role appears in the top 5 about 89% of the time and as the first result about 75% of the time; Agriculture, Arts, Aviation and Chef résumés are the weakest. Skill-only searches over 32 test professions all had a sensible role in the top 5.
* The extra roles in `data/extra/extra_roles.csv` are written by hand from common industry skill lists, not measured from data. Review them for your own market.
* Results depend on what you enter. With very little input the ranking is noisy.
* Many O\*NET technology entries are generic tools (Microsoft Office, for instance), so "missing skills" can include common basics.
* About 70 skills have curated hours, prerequisites and course links; other skills get a generic study step. Check that listed courses still exist.
* The interest questionnaire is a short screening tool, not a validated test. The recommender is a career-exploration aid and must not be used to screen candidates.
* Occupations are U.S. O\*NET occupations; titles and tools may not match every country's job market.

## 7. Credits and licences
Occupation data: O\*NET® Database, U.S. Department of Labor, Employment and Training Administration (USDOL/ETA), used under the
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license. O\*NET® is a trademark of USDOL/ETA. The data was modified
(normalised, merged, extended) for this project and USDOL/ETA has not endorsed it. The résumé and career datasets come from Kaggle; check their
individual licences before publishing.
