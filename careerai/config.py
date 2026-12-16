"""Central configuration: data locations and model hyper-parameters."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("CAREER_AI_DATA_DIR", ROOT / "data"))
ONET_DIR = DATA_DIR / "onet"
RESUME_DIR = DATA_DIR / "resume"
CAREER_DIR = DATA_DIR / "career"
ARTIFACT_DIR = Path(os.environ.get("CAREER_AI_ARTIFACTS", ROOT / "artifacts"))

# Optional overrides when auto-detection of Kaggle column names fails, e.g.
#   CAREER_AI_CAREER_ROLE_COL="Career"  CAREER_AI_CAREER_SKILL_COLS="Skills|Interests"
#   CAREER_AI_RESUME_TEXT_COL="Resume"  CAREER_AI_RESUME_CAT_COL="Category"
CAREER_ROLE_COL = os.environ.get("CAREER_AI_CAREER_ROLE_COL") or None
CAREER_SKILL_COLS = [c for c in os.environ.get("CAREER_AI_CAREER_SKILL_COLS", "").split("|") if c] or None
RESUME_TEXT_COL = os.environ.get("CAREER_AI_RESUME_TEXT_COL") or None
RESUME_CAT_COL = os.environ.get("CAREER_AI_RESUME_CAT_COL") or None

# Weight of each evidence source in the final score. Components that cannot be
# computed for a given user (e.g. no questionnaire taken) are dropped and the
# remaining weights are re-normalised, so partial inputs still work.
DEFAULT_WEIGHTS = {
    "skills": 0.35,       # weighted coverage of the career's core skills
    "text": 0.15,         # TF-IDF similarity: resume / profile text vs career document
    "classifier": 0.15,   # resume-category classifier (Kaggle resume dataset) -> careers
    "interests": 0.20,    # Holland RIASEC fit (questionnaire vs O*NET Interests)
    "bigfive": 0.10,      # personality / work-style fit (questionnaire vs O*NET Work Styles)
    "readiness": 0.05,    # education level vs O*NET Job Zone
}

CORE_SKILLS_PER_CAREER = 15      # skills that define "coverage"
MAX_HARD_SKILLS_PER_CAREER = 40  # profile size cap
MAX_SOFT_SKILLS_PER_CAREER = 8
MMR_CANDIDATES = 30              # candidate pool for diversity re-ranking
MMR_SIM_THRESHOLD = 0.65         # careers more similar than this get penalised
MMR_PENALTY = 0.6
