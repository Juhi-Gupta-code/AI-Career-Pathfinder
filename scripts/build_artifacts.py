"""Build the career knowledge base and train the resume classifier.

    python scripts/build_artifacts.py [--data-dir data] [--artifact-dir artifacts]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from careerai.pipeline import build_all  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--artifact-dir", default=None)
    a = ap.parse_args()
    build_all(a.data_dir, a.artifact_dir)
