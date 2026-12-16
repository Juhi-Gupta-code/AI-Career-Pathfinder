"""Career Pathfinder website server (standard library only, no extra dependencies).

    python server.py                 # http://127.0.0.1:8000
    python server.py --host 0.0.0.0 --port 8080

Endpoints
    GET  /                    the website (web/index.html)
    GET  /api/health          liveness + knowledge-base size
    GET  /api/meta            questionnaire items, education options, defaults, skill suggestions
    POST /api/extract?filename=cv.pdf   raw file bytes -> {"text": "..."}   (PDF / DOCX / TXT)
    POST /api/recommend       JSON -> top-5 careers, gaps, roadmaps, markdown report
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import threading
from collections import Counter
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from careerai import config
from careerai.pipeline import load_all
from careerai.questionnaire import ITEMS, SCALE, score_questionnaire
from careerai.recommender import COMPONENT_LABELS, CareerRecommender
from careerai.resume_parser import extract_text
from careerai.roadmap import build_roadmap, report_markdown
from careerai.user import EDUCATION_ZONES, build_user_profile

WEB_DIR = Path(__file__).resolve().parent / "web"
MAX_BODY = 6 * 1024 * 1024          # 6 MB upload / JSON limit
N_INTEREST_ITEMS = 18               # first 18 items are RIASEC, the rest are work-style items


class Engine:
    """Loads the knowledge base once and serves requests (guarded by a lock)."""

    def __init__(self) -> None:
        self.db, self.clf = load_all(log=lambda *_: None)
        self.rec = CareerRecommender(self.db, self.clf)
        self.lock = threading.Lock()
        counts = Counter(k for d in self.db.hard for k in d)
        self.suggestions = [self.db.vocab.display.get(k, k) for k, _ in counts.most_common(1500)]

    def meta(self) -> dict:
        return {
            "questionnaire": [{"id": it.id, "text": it.text,
                               "group": "interests" if i < N_INTEREST_ITEMS else "workstyle"}
                              for i, it in enumerate(ITEMS)],
            "scale": {str(k): v for k, v in SCALE.items()},
            "education": list(EDUCATION_ZONES),
            "components": COMPONENT_LABELS,
            "weights": config.DEFAULT_WEIGHTS,
            "skills": self.suggestions,
            "stats": {"careers": self.db.n, "skill_phrases": len(self.db.vocab.phrase_to_key),
                      "resume_model": bool(self.rec.classifier_ok),
                      "personality": bool(self.rec.personality_ok)},
        }

    def recommend(self, body: dict) -> dict:
        skills_text = str(body.get("skills") or "")[:5000]
        resume_text = str(body.get("resume_text") or "")[:60000]
        answers = {k: int(v) for k, v in (body.get("answers") or {}).items()
                   if k in {i.id for i in ITEMS} and str(v).isdigit()}
        education = body.get("education")
        education = education if education in EDUCATION_ZONES else None
        years = body.get("years")
        years = float(years) if years not in (None, "") else None
        hours = min(60.0, max(1.0, float(body.get("hours_per_week") or 8)))
        weights = {k: float(v) for k, v in (body.get("weights") or {}).items() if k in config.DEFAULT_WEIGHTS}

        q = score_questionnaire(answers) if answers else None
        with self.lock:
            user = build_user_profile(self.db.vocab, skills_text, resume_text, q, education, years)
            res = self.rec.recommend(user, 5, {**config.DEFAULT_WEIGHTS, **weights})
            roadmaps = [build_roadmap(r, user, self.db.vocab, hours) for r in res.recs]
            md = report_markdown(res, user, roadmaps)
        return {
            "careers": [{**r.to_dict(), "roadmap": m.to_dict()} for r, m in zip(res.recs, roadmaps)],
            "evidence_used": {COMPONENT_LABELS[k]: round(v, 3) for k, v in res.weights_used.items()},
            "notes": res.notes,
            "unknown_skills": user.unknown_skills,
            "holland_code": user.holland_code,
            "resume_skills_found": user.resume_skill_count,
            "report_markdown": md,
        }


ENGINE: Engine | None = None


class Handler(BaseHTTPRequestHandler):
    server_version = "CareerPathfinder/1.0"

    # ---- helpers
    def _send(self, status: int, payload: bytes, ctype: str, extra: dict | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(payload)

    def _json(self, obj, status: int = 200) -> None:
        self._send(status, json.dumps(obj, default=float).encode("utf-8"), "application/json; charset=utf-8")

    def _error(self, status: int, msg: str) -> None:
        self._json({"error": msg}, status)

    def _body(self) -> bytes | None:
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = -1
        if n < 0 or n > MAX_BODY:
            self._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "Request too large (max 6 MB).")
            return None
        return self.rfile.read(n)

    # ---- routes
    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path == "/api/health":
            return self._json({"status": "ok", "careers": ENGINE.db.n})
        if path == "/api/meta":
            return self._json(ENGINE.meta())
        if path == "/":
            path = "/index.html"
        target = (WEB_DIR / path.lstrip("/")).resolve()
        if WEB_DIR.resolve() not in target.parents or not target.is_file():
            return self._error(HTTPStatus.NOT_FOUND, "Not found")
        ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
            ctype += "; charset=utf-8"
        self._send(200, target.read_bytes(), ctype)

    def do_POST(self) -> None:  # noqa: N802
        url = urlparse(self.path)
        raw = self._body()
        if raw is None:
            return
        try:
            if url.path == "/api/extract":
                name = (parse_qs(url.query).get("filename") or ["resume.txt"])[0]
                if Path(name).suffix.lower() not in (".pdf", ".docx", ".txt"):
                    return self._error(400, "Please upload a PDF, DOCX or TXT file.")
                text = extract_text(raw, name)
                if not text.strip():
                    return self._error(422, "No text found in the file (scanned image PDFs are not supported).")
                return self._json({"text": text[:60000], "chars": len(text)})
            if url.path == "/api/recommend":
                body = json.loads(raw.decode("utf-8") or "{}")
                return self._json(ENGINE.recommend(body))
            return self._error(HTTPStatus.NOT_FOUND, "Not found")
        except json.JSONDecodeError:
            return self._error(400, "Invalid JSON in request body.")
        except ValueError as e:                       # e.g. "no usable input"
            return self._error(400, str(e))
        except Exception as e:                        # noqa: BLE001
            self.log_error("unhandled: %r", e)
            return self._error(500, "Something went wrong while processing your request.")

    def log_message(self, fmt, *args) -> None:        # quieter logs, no request bodies
        print(f"[{self.log_date_time_string()}] {self.address_string()} {fmt % args}")


def main() -> None:
    global ENGINE
    ap = argparse.ArgumentParser(description="Career Pathfinder website")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    print("Loading career knowledge base ...")
    try:
        ENGINE = Engine()
    except FileNotFoundError as e:
        raise SystemExit(f"{e}\nRun `python scripts/build_artifacts.py` first.")
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f"Career Pathfinder is running at http://{a.host}:{a.port}  ({ENGINE.db.n} careers)  - Ctrl+C to stop")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
