"use strict";
/* Front-end for the career recommender. Plain JavaScript, no dependencies. User text is only ever inserted with textContent. */
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
function h(tag, attrs, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k === "class") e.className = v;
    else if (k.startsWith("on") && typeof v === "function") e.addEventListener(k.slice(2), v);
    else if (v !== false && v != null) e.setAttribute(k, v === true ? "" : v);
  }
  for (const k of kids.flat()) if (k != null && k !== false) e.append(k.nodeType ? k : document.createTextNode(String(k)));
  return e;
}
const state = { meta: null, cfg: {}, skills: [], resumeText: "", answers: {}, step: 1, last: null, questions: [] };
const SLOT = { skills: "--c1", text: "--c2", classifier: "--c3", interests: "--c4", bigfive: "--c5", readiness: "--c6" };
const WHAT = {
  skills: "How many of the occupation's core skills and tools you already have",
  text: "How closely your resume and skills text resembles the occupation's description",
  classifier: "Which resume category your text resembles, linked to related occupations",
  interests: "Your interest profile (Holland codes) against the occupation's",
  bigfive: "Your work-style traits against the occupation's typical traits",
  readiness: "Your education level against the occupation's typical preparation",
};

async function boot() {
  try { state.cfg = await (await fetch("/config.json")).json(); } catch (e) { state.cfg = {}; }
  try { state.meta = await (await fetch("/api/meta")).json(); }
  catch (e) { return fail("Cannot reach the server. Is it running?"); }
  const m = state.meta, c = state.cfg;
  if (c.title) { document.title = c.title; $("#site-title").textContent = c.title; }
  if (c.tagline) $("#tagline").textContent = c.tagline;
  const parts = [`${m.stats.careers.toLocaleString()} occupations`, `${m.stats.skill_phrases.toLocaleString()} skill terms`];
  $("#facts").textContent = parts.join("  ·  ");
  const who = [c.team, c.college].filter(Boolean).join(" · ");
  $("#credit").textContent = who || "";
  $("#credit").hidden = !who;
  $("#skill-list").append(...m.skills.map(s => h("option", { value: s })));
  $("#education").append(...m.education.map(e => h("option", { value: e }, e)));
  state.questions = m.questionnaire.filter(q => m.stats.personality || q.group === "interests");
  if (!m.stats.personality) $("#q-title").textContent = "Interests";
  renderQuestions(); renderWeights(); renderMethod(); showStep(1);
}
function fail(msg) { const e = $("#facts"); e.textContent = msg; }

/* ---- steps ---- */
function showStep(n) {
  state.step = n;
  $$(".sheet").forEach(p => p.hidden = Number(p.dataset.panel) !== n);
  $("#step-label").textContent = `Step ${n} of 3`; $("#step-bar").style.width = `${(n / 3) * 100}%`;
  if (n === 3) renderSummary();
  if (n > 1) $("#start").scrollIntoView({ block: "start" });
}
$$("[data-next]").forEach(b => b.addEventListener("click", () => showStep(Math.min(3, state.step + 1))));
$$("[data-prev]").forEach(b => b.addEventListener("click", () => showStep(Math.max(1, state.step - 1))));
$("#skip-q").addEventListener("click", () => { state.answers = {}; $$("#questions input").forEach(i => i.checked = false); updateProgress(); showStep(3); });

/* ---- skills ---- */
function addSkill() {
  const inp = $("#skill-input"), lvl = $("#skill-level").value;
  inp.value.split(/[,;\n]+/).map(s => s.trim()).filter(Boolean).forEach(name => {
    const v = lvl && !/[:(]/.test(name) ? `${name}:${lvl}` : name;
    if (!state.skills.some(s => s.toLowerCase() === v.toLowerCase())) state.skills.push(v);
  });
  inp.value = ""; renderTags();
}
function renderTags() {
  $("#tags").replaceChildren(...state.skills.map((s, i) => h("li", {}, s.replace(":", " · "),
    h("button", { type: "button", "aria-label": `Remove ${s}`, onclick: () => { state.skills.splice(i, 1); renderTags(); } }, "×"))));
}
$("#skill-add").addEventListener("click", addSkill);
$("#skill-input").addEventListener("keydown", e => { if (e.key === "Enter" || e.key === ",") { e.preventDefault(); addSkill(); } });
$("#skill-input").addEventListener("change", e => { if (state.meta?.skills.includes(e.target.value)) addSkill(); });

/* ---- résumé upload ---- */
const drop = $("#drop"), file = $("#file");
["dragenter", "dragover"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", e => { if (e.dataTransfer.files[0]) uploadResume(e.dataTransfer.files[0]); });
file.addEventListener("change", () => file.files[0] && uploadResume(file.files[0]));
async function uploadResume(f) {
  const st = $("#file-status");
  if (f.size > 5 * 1024 * 1024) { st.textContent = "That file is larger than 5 MB."; return; }
  st.textContent = `Reading ${f.name} …`;
  try {
    const r = await fetch(`/api/extract?filename=${encodeURIComponent(f.name)}`, { method: "POST", body: await f.arrayBuffer() });
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || "Could not read the file");
    state.resumeText = j.text; $("#drop-text").textContent = f.name;
    st.textContent = `Read ${j.chars.toLocaleString()} characters. The text is sent to the server only when you ask for your matches.`;
  } catch (e) { state.resumeText = ""; st.textContent = e.message; }
}

/* ---- questionnaire ---- */
function renderQuestions() {
  const box = $("#questions"), scale = state.meta.scale;
  const heads = { interests: "How much would you enjoy…", workstyle: "How well does this describe you?" };
  let last = "";
  state.questions.forEach((q, i) => {
    if (q.group !== last) { box.append(h("div", { class: "qgroup" }, heads[q.group])); last = q.group; }
    box.append(h("div", { class: "q" }, h("p", {}, `${i + 1}. ${q.text}`),
      h("div", { class: "likert", role: "radiogroup", "aria-label": q.text },
        [1, 2, 3, 4, 5].map(v => h("label", {}, h("input", { type: "radio", name: q.id, value: v, onchange: () => { state.answers[q.id] = v; updateProgress(); } }), scale[v])))));
  });
  updateProgress();
}
function updateProgress() {
  const n = Object.keys(state.answers).length, t = state.questions.length;
  $("#q-progress").style.width = `${(n / t) * 100}%`; $("#q-count").textContent = `${n} of ${t} answered`;
}

/* ---- weights, method ---- */
function activeWeights() {
  const w = { ...state.meta.weights }; if (!state.meta.stats.personality) delete w.bigfive; return w;
}
function renderWeights() {
  const box = $("#weights");
  Object.entries(activeWeights()).forEach(([k, v]) => {
    const out = h("output", {}, v.toFixed(2));
    const inp = h("input", { type: "range", min: 0, max: 1, step: 0.05, value: v, "data-w": k, oninput: () => out.textContent = (+inp.value).toFixed(2) });
    box.append(h("label", {}, state.meta.components[k], out, inp));
  });
}
function renderMethod() {
  const w = activeWeights(), tot = Object.values(w).reduce((a, b) => a + b, 0);
  $("#mtable tbody").replaceChildren(...Object.entries(w).map(([k, v]) =>
    h("tr", {}, h("td", {}, state.meta.components[k]), h("td", {}, WHAT[k]), h("td", { class: "r" }, `${Math.round((v / tot) * 100)}%`))));
}
$("#hours").addEventListener("input", e => $("#hours-val").textContent = e.target.value);
function renderSummary() {
  const nA = Object.keys(state.answers).length, t = state.questions.length, items = [];
  if (state.skills.length) items.push(`${state.skills.length} skill${state.skills.length > 1 ? "s" : ""} entered`);
  if (state.resumeText || $("#resume-text").value.trim()) items.push("Résumé provided");
  if (nA) items.push(`Interest questions: ${nA} of ${t} answered`);
  $("#summary").replaceChildren(h("b", {}, items.length ? "Your matches will use:" : "Nothing entered yet."),
    items.length ? h("ul", {}, items.map(x => h("li", {}, x))) : h("p", { class: "hint" }, "Go back and add skills, a résumé or interest answers."));
}

/* ---- submit ---- */
function showError(m) { const e = $("#error"); e.textContent = m; e.hidden = !m; }
$("#form").addEventListener("submit", async ev => {
  ev.preventDefault(); showError("");
  const btn = $("#go"); btn.disabled = true; btn.textContent = "Working …";
  const weights = {}; $$("#weights input").forEach(i => weights[i.dataset.w] = +i.value);
  const body = {
    skills: state.skills.join(", "), resume_text: [state.resumeText, $("#resume-text").value].filter(Boolean).join("\n"),
    answers: state.answers, education: $("#education").value || null, years: $("#years").value || null,
    hours_per_week: +$("#hours").value, weights,
  };
  try {
    const r = await fetch("/api/recommend", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || "Request failed");
    state.last = j; renderResults(j);
  } catch (e) { showError(e.message); }
  finally { btn.disabled = false; btn.textContent = "Show my matches"; }
});

/* ---- results ---- */
const chips = (arr, cls, fmt) => arr.length ? h("div", { class: "chips" }, arr.map(x => h("span", { class: `chip ${cls}` }, fmt(x)))) : h("p", { class: "none" }, "None");

function composition(c, evidence) {
  const comp = state.meta.components;
  const parts = Object.entries(c.components).map(([k, v]) => ({ k, pts: 100 * v * (evidence[comp[k]] || 0) })).filter(p => p.pts > 0.05);
  const total = parts.reduce((a, b) => a + b.pts, 0) || 1;
  return h("div", { class: "block" }, h("h4", {}, "How this score was built"),
    h("div", { class: "stack", role: "img", "aria-label": "Score composition" }, parts.map(p => h("i", { style: `width:${(p.pts / total) * 100}%;background:var(${SLOT[p.k]})`, title: `${comp[p.k]}: ${p.pts.toFixed(1)} points` }))),
    h("ul", { class: "legend" }, parts.map(p => h("li", {}, h("span", { class: "sw", style: `background:var(${SLOT[p.k]})` }), comp[p.k], h("span", { class: "v" }, `${p.pts.toFixed(1)} pts`)))));
}

function plan(rm) {
  return h("details", { class: "plan" }, h("summary", {}, `Study plan: about ${rm.total_weeks} weeks at ${rm.hours_per_week} hours a week (${rm.total_hours} hours)`),
    rm.phases.map(p => h("div", { class: "phase" }, h("h5", {}, `${p.name} · weeks ${p.start_week}–${p.end_week}`), h("p", { class: "goal" }, `${p.goal} (${p.hours} hours)`),
      p.steps.map(s => h("div", { class: "step" }, h("div", { class: "t" }, h("div", {}, s.skill, s.kind !== "missing" ? ` (${s.kind})` : ""), h("span", {}, `${s.hours} h`)),
        s.reason ? h("div", { class: "hint" }, s.reason) : null, s.resources?.length ? h("ul", {}, s.resources.slice(0, 3).map(r => h("li", {}, r))) : null)),
      h("p", { class: "mile" }, h("b", {}, "Checkpoint: "), p.milestone))),
    rm.project ? h("div", { class: "project" }, h("b", {}, "Capstone project: "), rm.project) : null,
    rm.notes.map(n => h("p", { class: "hint" }, n)));
}

function renderResults(d) {
  $("#results").hidden = false; $("#nav-results").hidden = false;
  $("#evidence").textContent = "Evidence used: " + Object.entries(d.evidence_used).map(([k, v]) => `${k} ${Math.round(v * 100)}%`).join(", ") +
    (d.holland_code ? `. Your interest code: ${d.holland_code}.` : ".");
  $("#notes").replaceChildren(...d.notes.map(n => h("p", { class: "notice" }, n)),
    ...(d.unknown_skills.length ? [h("p", { class: "notice" }, "Not found in the skill vocabulary (matched by exact wording only): " + d.unknown_skills.join(", "))] : []));
  $("#cards").replaceChildren(...d.careers.map(c => h("li", { class: "card" },
    h("div", { class: "top" }, h("div", { class: "rank", "aria-hidden": "true" }, c.rank),
      h("div", {}, h("h3", {}, c.title), c.description ? h("p", {}, c.description) : null),
      h("div", { class: "score" }, h("b", {}, Math.round(c.score)), h("span", {}, `of 100 · ${c.confidence.toLowerCase()} confidence`))),
    composition(c, d.evidence_used),
    h("div", { class: "block" }, h("h4", {}, "Why this occupation"), h("ul", { class: "why" }, c.why.map(w => h("li", {}, w)))),
    h("div", { class: "block skills" },
      h("div", {}, h("h4", {}, "You have"), chips(c.matched.filter(m => m.type === "skill"), "have", m => m.skill)),
      h("div", {}, h("h4", {}, "To strengthen"), chips(c.partial.filter(m => m.type === "skill"), "part", m => m.skill)),
      h("div", {}, h("h4", {}, "Still missing"), chips(c.missing.slice(0, 12), "miss", m => [m.skill, h("small", {}, m.priority.toLowerCase())]))),
    c.soft_focus?.length ? h("p", { class: "hint" }, "Also valued in this occupation: " + c.soft_focus.map(s => s.skill).join(", ")) : null,
    plan(c.roadmap))));
  $("#results").scrollIntoView({ behavior: "smooth" });
}

/* ---- downloads ---- */
function save(name, text, type) {
  const a = h("a", { href: URL.createObjectURL(new Blob([text], { type })), download: name }); document.body.append(a); a.click(); a.remove();
}
$("#dl-md").addEventListener("click", () => state.last && save("career_report.md", state.last.report_markdown, "text/markdown"));
$("#dl-json").addEventListener("click", () => state.last && save("career_report.json", JSON.stringify(state.last.careers, null, 2), "application/json"));
$("#print").addEventListener("click", () => { $$("details.plan").forEach(d => d.open = true); window.print(); });

boot();
