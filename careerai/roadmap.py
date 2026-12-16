"""Learning roadmap generator: turns a career's missing skills into a phased, time-boxed plan."""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass, field

from .recommender import Recommendation, Result
from .skill_ontology import ONTOLOGY, PROJECT_IDEAS
from .skills import normalize_phrase
from .user import UserProfile

KB = {normalize_phrase(n): (n, m) for n, m in ONTOLOGY.items()}
PHASE_NAMES = {1: "Foundations", 2: "Core skills", 3: "Advanced & specialisation"}
PHASE_GOALS = {
    1: "Build the base that every later skill depends on.",
    2: "Gain the job-relevant skills this career asks for most.",
    3: "Specialise and reach hiring-level depth.",
}


@dataclass
class SkillStep:
    skill: str
    key: str
    level: int
    hours: int
    resources: list
    kind: str             # "missing" | "prerequisite" | "strengthen"
    priority: str = ""
    reason: str = ""


@dataclass
class Phase:
    name: str
    goal: str
    steps: list
    hours: int
    weeks: int
    start_week: int
    end_week: int
    milestone: str


@dataclass
class Roadmap:
    career: str
    hours_per_week: float
    total_hours: int
    total_weeks: int
    phases: list = field(default_factory=list)
    project: str = ""
    notes: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _meta(key: str, display: str) -> dict:
    if key in KB:
        return KB[key][1]
    return dict(category="tools", level=2, hours=25, prereqs=[], aliases=[],
                resources=[f"Official documentation and getting-started tutorial for {display}",
                           f"Search: '{display} tutorial for beginners', then build one small project with it"])


def build_roadmap(rec: Recommendation, user: UserProfile, vocab, hours_per_week: float = 8.0,
                  max_skills: int = 6, max_strengthen: int = 2) -> Roadmap:
    hours_per_week = max(1.0, float(hours_per_week))
    nodes: dict[str, dict] = {}

    def add(key, display, kind, priority="", weight=0.0, reason=""):
        if key in nodes:
            return
        m = _meta(key, display)
        nodes[key] = dict(step=SkillStep(skill=display, key=key, level=m["level"],
                                         hours=int(m["hours"] * (0.4 if kind == "strengthen" else 1.0)),
                                         resources=list(m["resources"]), kind=kind, priority=priority, reason=reason),
                          weight=weight, deps=[normalize_phrase(p) for p in m["prereqs"]])

    chosen = rec.missing[:max_skills]
    for m in chosen:
        add(m["key"], m["skill"], "missing", m["priority"], m["weight"])
    for p in rec.partial[:max_strengthen]:
        if p["type"] == "skill":
            add(p["key"], p["skill"], "strengthen", "Medium", p["weight"], "You know the basics; deepen it.")
    # pull in prerequisites the user does not have
    frontier = list(nodes)
    while frontier:
        k = frontier.pop()
        for dep in nodes[k]["deps"]:
            if user.skills.get(dep, 0.0) >= 0.6 or dep in nodes:
                continue
            disp = KB[dep][0] if dep in KB else vocab.name(dep)
            add(dep, disp, "prerequisite", "Required first", 1.0, f"Prerequisite for {nodes[k]['step'].skill}.")
            frontier.append(dep)

    # topological order, ties broken by level then importance
    placed: list[str] = []
    todo = set(nodes)
    while todo:
        ready = [k for k in todo if all(d in placed or d not in nodes for d in nodes[k]["deps"])] or list(todo)
        k = min(ready, key=lambda x: (nodes[x]["step"].level, -nodes[x]["weight"], x))
        placed.append(k)
        todo.discard(k)
    phase_of: dict[str, int] = {}
    for k in placed:
        lvl = nodes[k]["step"].level
        phase_of[k] = max([lvl] + [phase_of.get(d, 1) for d in nodes[k]["deps"] if d in nodes])

    phases: list[Phase] = []
    week = 0
    for ph in (1, 2, 3):
        steps = [nodes[k]["step"] for k in placed if phase_of[k] == ph]
        if not steps:
            continue
        hours = sum(s.hours for s in steps)
        weeks = max(1, math.ceil(hours / hours_per_week))
        top = [s.skill for s in steps[:2]]
        phases.append(Phase(name=f"Phase {len(phases) + 1}: {PHASE_NAMES[ph]}", goal=PHASE_GOALS[ph], steps=steps,
                            hours=hours, weeks=weeks, start_week=week + 1, end_week=week + weeks,
                            milestone=f"Finish a small hands-on exercise using {' and '.join(top)} and keep it in your portfolio."))
        week += weeks

    cats = Counter(_meta(k, nodes[k]["step"].skill)["category"] for k in placed)
    cat = next((c for c, _ in cats.most_common() if c in PROJECT_IDEAS), None)
    project = PROJECT_IDEAS.get(cat, "Build one portfolio project that combines the skills above and explain your decisions in a short write-up.")
    skills_txt = ", ".join(nodes[k]["step"].skill for k in placed[:4])
    if placed:
        cap_hours = 40
        cap_weeks = max(1, math.ceil(cap_hours / hours_per_week))
        phases.append(Phase(name=f"Phase {len(phases) + 1}: Capstone project", goal="Prove the skills with public work.",
                            steps=[], hours=cap_hours, weeks=cap_weeks, start_week=week + 1, end_week=week + cap_weeks,
                            milestone=f"{project} (combine: {skills_txt})"))
        week += cap_weeks
    notes = []
    if not placed:
        notes.append("You already match this career's top skills. Focus on projects, experience and interview preparation.")
    notes.append("Hour estimates assume a motivated beginner in each skill; they are planning guides, not guarantees. "
                 "Check that listed courses are still available.")
    return Roadmap(career=rec.title, hours_per_week=hours_per_week, total_hours=sum(p.hours for p in phases),
                   total_weeks=week, phases=phases, project=project, notes=notes)


def report_markdown(result: Result, user: UserProfile, roadmaps: list[Roadmap]) -> str:
    lines = ["# Your career recommendations", ""]
    if user.holland_code:
        lines.append(f"Holland interest code from the questionnaire: **{user.holland_code}**\n")
    lines.append("Inputs used: " + ", ".join(f"{k} ({v:.0%})" for k, v in result.weights_used.items()) + "\n")
    for rec, rm in zip(result.recs, roadmaps):
        lines += [f"## {rec.rank}. {rec.title} — {rec.score:.0f}% match", ""]
        lines += [f"- {w}" for w in rec.why] + [""]
        skills = [m["skill"] for m in rec.matched if m["type"] == "skill"]
        lines.append("**Skills you have:** " + (", ".join(skills) if skills else "none detected yet"))
        if rec.partial:
            lines.append("**To strengthen:** " + ", ".join(p["skill"] for p in rec.partial if p["type"] == "skill"))
        lines.append("**Missing skills:** " + (", ".join(f"{m['skill']} ({m['priority']})" for m in rec.missing[:10]) or "none"))
        if rec.soft_focus:
            lines.append("**Soft skills valued:** " + ", ".join(s["skill"] for s in rec.soft_focus))
        lines += ["", f"### Roadmap ({rm.total_weeks} weeks at {rm.hours_per_week:g} h/week, ~{rm.total_hours} h)", ""]
        for ph in rm.phases:
            lines.append(f"**{ph.name}** — weeks {ph.start_week}-{ph.end_week} ({ph.hours} h)")
            for s in ph.steps:
                tag = "" if s.kind == "missing" else f" _[{s.kind}]_"
                lines.append(f"- {s.skill}{tag} (~{s.hours} h): " + "; ".join(s.resources[:2]))
            lines.append(f"- Milestone: {ph.milestone}\n")
        lines += [""]
    lines.append("_Scores are blended match indicators, not predictions of success. Use them to explore, then validate with "
                 "people working in these roles._")
    return "\n".join(lines)
