"use strict";
// Static knowledge-graph explorer. Data: data/*.json (built by build_site.py). No server, no external libraries.
const TYPE_HE = {Organization: "ארגון", Place: "מקום", LegalNorm: "חקיקה ונהלים", PopulationGroup: "קבוצת אוכלוסייה",
  Role: "תפקיד", GovernmentDecision: "החלטת ממשלה", Person: "אדם", Plan: "תוכנית", System: "מערכת", Event: "אירוע"};
const REL_HE = {PART_OF: ["חלק מ־", "כולל את"], APPLIES_TO: ["חל על", "חל עליו"], RESPONSIBLE_FOR: ["אחראי על", "באחריות"],
  COORDINATES_WITH: ["מתאם עם", "מתאם עם"], ISSUED: ["הוציא", "הוצא על ידי"], DISPUTE_WITH: ["במחלוקת עם", "במחלוקת עם"],
  EVACUATED_FROM: ["פונו מ־", "פונו ממנו"], EVACUATED_TO: ["פונו אל", "קלט מפונים"], DURING: ["במהלך", "התרחש במהלכו"],
  ESTABLISHES: ["מקים / קובע", "הוקם על ידי"], AMENDS: ["מתקן את", "תוקן על ידי"], OCCURRED_IN: ["התרחש ב־", "מקום התרחשות של"]};
const D = {};               // data
let chunksPromise = null;   // lazy source passages
const $ = s => document.querySelector(s);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));

// ---------------------------------------------------------------- Hebrew search
const FINAL = {"ך": "כ", "ם": "מ", "ן": "נ", "ף": "פ", "ץ": "צ"};
const norm = s => String(s || "").toLowerCase().replace(/[ךםןףץ]/g, c => FINAL[c]).replace(/["'״׳`]/g, "").replace(/[֑-ׇ]/g, "");
function terms(s) {
  const out = new Set();
  for (let w of norm(s).match(/[א-ת]+|[a-z]+|\d+/g) || []) {
    if (w.length < 2) continue;
    out.add(w);
    if (/^[א-ת]/.test(w)) {
      if (w.length >= 4 && "והבלמשכ".includes(w[0])) out.add(w.slice(1));
      if (w.length >= 5 && /^(וה|שה|מה|וב|ול|ומ|וש|כש|לה|בה|שב|של|מש)/.test(w)) out.add(w.slice(2));
    }
  }
  return out;
}
class Index {
  constructor() { this.map = new Map(); this.docs = []; }
  add(ref, text, boost = 1) {
    const id = this.docs.length; this.docs.push(ref);
    for (const t of terms(text)) { if (!this.map.has(t)) this.map.set(t, []); this.map.get(t).push([id, boost]); }
  }
  search(q, limit = 60) {
    const qt = [...terms(q)].filter(t => t.length >= 2);
    if (!qt.length) return [];
    const score = new Map(), hits = new Map();
    const words = norm(q).match(/[א-ת]+|[a-z]+|\d+/g) || [];
    for (const w of words) {
      const variants = [...terms(w)];
      const seen = new Set();
      for (const v of variants) for (const [id, b] of this.map.get(v) || []) {
        if (seen.has(id)) continue; seen.add(id);
        score.set(id, (score.get(id) || 0) + b * (v.length >= 3 ? 1 : 0.5)); hits.set(id, (hits.get(id) || 0) + 1);
      }
    }
    const need = words.length;
    return [...score.entries()].map(([id, s]) => [id, s + (hits.get(id) === need ? 5 : 0)])
      .sort((a, b) => b[1] - a[1]).slice(0, limit).map(([id]) => this.docs[id]);
  }
}
let IDX;

// ---------------------------------------------------------------- formatting helpers
const docName = d => D.docs[d] ? `${D.docs[d].ti} (${D.docs[d].pu}${D.docs[d].y ? ", " + D.docs[d].y : ""})` : d;
const entLink = id => D.entities[id] ? `<a class="lnk" href="#e=${id}">${esc(D.entities[id].n)}</a>` : esc(id);
const topicTag = t => `<span class="tag">${esc(t)}</span>`;
const claimText = (k, id) => { const c = D.claims[k][id]; return k === "Q" ? `${c.v} ${c.u} – ${c.w}${c.dt ? " (" + c.dt + ")" : ""}` : c.s; };
function sources(chunkIds, docIds) {
  const cs = (chunkIds || []).slice(0, 4);
  if (!cs.length) return `<div class="src">${(docIds || []).map(d => esc(docName(d))).join(" · ")}</div>`;
  return `<div class="src">מקור: ${cs.map(c => `<span class="lnk" data-src="${esc(c)}">${esc(docName(c.split("#")[0]))}${pageOf(c)}</span>`).join(" · ")}</div>`;
}
const pageOf = c => { const p = D.pages && D.pages[c]; return p ? `, עמ' ${p}` : ""; };
function claimItem(k, id, opts = {}) {
  const c = D.claims[k][id]; if (!c) return "";
  const kind = k === "F" ? `<span class="tag k">${esc(c.k || "ממצא")}</span>` : k === "R" ? `<span class="tag k">המלצה</span>` : `<span class="tag k">נתון</span>`;
  const about = [...(c.to || []).map(e => "אל: " + entLink(e)), ...c.a.slice(0, 5).map(entLink), ...c.t.map(topicTag)];
  return `<div class="item">${kind}${c.p ? `<span class="tag">${esc(c.p)}</span>` : ""} <a class="lnk muted" href="#${k.toLowerCase()}=${id}">${id}</a>
    <div>${esc(claimText(k, id))}</div>${opts.noAbout || !about.length ? "" : `<div class="src">${about.join(" · ")}</div>`}${sources(c.c, c.d)}</div>`;
}

// ---------------------------------------------------------------- panel views
function showPanel(html) { $("#p-body").innerHTML = html; $("#panel").scrollTop = 0; $("#panel").style.display = ""; }
function entityPanel(id) {
  const e = D.entities[id]; if (!e) return;
  const groups = {};
  for (const r of e.r) { const key = r.t + "|" + r.dir; (groups[key] = groups[key] || []).push(r); }
  let rel = "";
  for (const [key, rs] of Object.entries(groups)) {
    const [t, dir] = key.split("|");
    rel += `<div class="grp"><b>${esc(REL_HE[t] ? REL_HE[t][dir === "out" ? 0 : 1] : t)}</b>` +
      rs.slice(0, 12).map(r => `<div class="item">${r.o ? entLink(r.o) : topicTag(r.topic)}${(r.q || []).slice(0, 1).map(q => `<div class="q">"${esc(q)}"</div>`).join("")}${sources(r.c, r.d)}</div>`).join("") + "</div>";
  }
  const comm = [e.c1, e.c0].filter(Boolean).map(c => `<a class="lnk" href="#c=${c}">${esc(D.comms[c].ti)}</a>`).join(" ← ");
  showPanel(`<h2>${esc(e.n)}</h2><div><span class="tag">${esc(TYPE_HE[e.ty] || e.ty)}</span> <span class="muted">${e.m} אזכורים ב־${e.d.length} מסמכים</span></div>
    ${e.al.length ? `<div class="src">שמות נוספים: ${esc(e.al.slice(0, 8).join(" · "))}</div>` : ""}
    ${e.de ? `<p>${esc(e.de.split(" | ").slice(0, 3).join(" · "))}</p>` : ""}
    ${comm ? `<div class="src">נושא: ${comm}</div>` : ""}
    <p><span class="lnk" data-focus="${id}">הצג בגרף</span></p>
    ${rel ? `<h3>קשרים</h3>${rel}` : ""}
    ${e.F.length ? `<h3>ממצאים (${e.F.length})</h3>${e.F.slice(0, 25).map(i => claimItem("F", i)).join("")}` : ""}
    ${e.R.length ? `<h3>המלצות (${e.R.length})</h3>${e.R.slice(0, 20).map(i => claimItem("R", i)).join("")}` : ""}
    ${e.Q.length ? `<h3>נתונים (${e.Q.length})</h3>${e.Q.slice(0, 15).map(i => claimItem("Q", i)).join("")}` : ""}
    <h3>מסמכים</h3>${e.d.map(d => `<div><a class="lnk" href="#d=${d}">${esc(docName(d))}</a></div>`).join("")}`);
}
function refLinks(refs) {
  return refs.map(r => /^[FRQ]\d+$/.test(r) && D.claims[r[0]][r] ? `<a class="lnk" href="#${r[0].toLowerCase()}=${r}">${r}</a>`
    : /^C[01]-/.test(r) && D.comms[r] ? `<a class="lnk" href="#c=${r}">${r}</a>` : "").filter(Boolean).join(" ");
}
function communityPanel(id) {
  const c = D.comms[id]; if (!c) return;
  showPanel(`<h2><span class="dot" style="background:${c.col}"></span>${esc(c.ti)}</h2>
    <div class="muted">${c.lv ? "נושא רחב" : "תת־נושא"} · ${c.n} ישויות${c.pa ? ` · חלק מ־<a class="lnk" href="#c=${c.pa}">${esc(D.comms[c.pa].ti)}</a>` : ""}</div>
    <p>${esc(c.su)}</p><h3>נקודות מפתח</h3>
    ${c.kp.map(k => `<div class="item">${esc(k.x)}<div class="src">${refLinks(k.r)}</div></div>`).join("")}
    ${c.ch.length ? `<h3>תת־נושאים</h3>${c.ch.map(x => `<div><a class="lnk" href="#c=${x}">${esc(D.comms[x].ti)}</a></div>`).join("")}` : ""}
    <h3>ישויות מרכזיות</h3><div>${c.mem.map(entLink).join(" · ")}</div>
    <p><span class="lnk" data-hl="${id}">הדגש בגרף</span></p>`);
}
function claimPanel(k, id) {
  const c = D.claims[k][id]; if (!c) return;
  showPanel(`<h2>${k === "F" ? "ממצא" : k === "R" ? "המלצה" : "נתון כמותי"} ${id}</h2>${claimItem(k, id)}
    ${c.ev && c.ev.length ? `<div class="src">במהלך: ${c.ev.map(entLink).join(" · ")}</div>` : ""}
    <h3>קטעי מקור</h3><div id="p-src" class="muted">טוען…</div>`);
  loadChunks().then(ch => { $("#p-src").innerHTML = c.c.map(x => passage(ch, x)).join("") || "אין קטע מקור"; });
}
function docPanel(d) {
  const x = D.docs[d]; if (!x) return;
  const ents = Object.entries(D.entities).filter(([, e]) => e.d.includes(d)).sort((a, b) => b[1].m - a[1].m).slice(0, 30);
  const fs = Object.keys(D.claims.F).filter(i => D.claims.F[i].d.includes(d));
  const rs = Object.keys(D.claims.R).filter(i => D.claims.R[i].d.includes(d));
  showPanel(`<h2>${esc(x.ti)}</h2><div class="muted">${esc(x.pu)}${x.y ? " · " + x.y : ""} · ${x.n} קטעים · ${fs.length} ממצאים · ${rs.length} המלצות</div>
    <h3>ישויות מרכזיות</h3><div>${ents.map(([i]) => entLink(i)).join(" · ")}</div>
    <h3>ממצאים</h3>${fs.slice(0, 30).map(i => claimItem("F", i)).join("")}${fs.length > 30 ? `<p class="muted">ועוד ${fs.length - 30}…</p>` : ""}
    <h3>המלצות</h3>${rs.slice(0, 20).map(i => claimItem("R", i)).join("")}`);
}
function passage(ch, cid) {
  const p = ch[cid]; if (!p) return "";
  return `<div class="item"><div class="src">${esc(docName(p[0]))}${p[1] ? `, עמ' ${p[1]}` : ""}</div><div class="src">${esc(p[2])}</div><div class="passage">${esc(p[3])}</div></div>`;
}
// data files live in data/, or next to index.html if they were uploaded flat
let DATA_DIR = "data/";
function getJSON(n, dir = DATA_DIR) {
  return fetch(dir + n + ".json").then(r => {
    if (r.ok) return r.json();
    if (dir) { DATA_DIR = ""; return getJSON(n, ""); }
    throw new Error(n);
  });
}
function loadChunks() {
  if (!chunksPromise) chunksPromise = getJSON("chunks");
  return chunksPromise;
}
function showSource(cid) {
  $("#m-body").innerHTML = "טוען…"; $("#modal").classList.add("on");
  loadChunks().then(ch => { $("#m-body").innerHTML = passage(ch, cid) || "הקטע לא נמצא"; });
}

// ---------------------------------------------------------------- graph canvas
const G = {nodes: [], byId: new Map(), edges: [], adj: new Map(), scale: 1, ox: 0, oy: 0, sel: null, hl: null, hover: null,
  minW: 3, type: "", labels: true, dpr: 1, base: 1};
function initGraph() {
  const gd = D.graph;
  G.nodes = gd.nodes.map(([id, x, y, r, col]) => ({id, x, y, r, col, e: D.entities[id]}));
  G.nodes.forEach(n => G.byId.set(n.id, n));
  G.edges = gd.edges.map(([a, b, w, rel]) => ({a: G.byId.get(a), b: G.byId.get(b), w, rel})).filter(e => e.a && e.b);
  for (const e of G.edges) {
    if (!G.adj.has(e.a.id)) G.adj.set(e.a.id, new Set()); if (!G.adj.has(e.b.id)) G.adj.set(e.b.id, new Set());
    G.adj.get(e.a.id).add(e.b.id); G.adj.get(e.b.id).add(e.a.id);
  }
  $("#legend").innerHTML = "<b class=\"lg-h\">נושאים רחבים ▾</b>" + gd.legend.map(([c, t, col, n]) =>
    `<div data-hl="${c}"><i style="background:${col}"></i><span>${esc(t)} <span class="muted">(${n})</span></span></div>`).join("") +
    `<div data-hl=""><i style="background:#9aa3ad"></i><span class="muted">ללא נושא רחב · לחץ שוב לביטול הדגשה</span></div>`;
  const lg = $("#legend"); if (($(".graph-wrap").clientWidth || window.innerWidth) < 700) lg.classList.add("closed");
  lg.querySelector(".lg-h").addEventListener("click", ev => { ev.stopPropagation(); lg.classList.toggle("closed"); });
  const cv = $("#canvas"), ctx = cv.getContext("2d");
  const fit = () => {
    const r = cv.getBoundingClientRect(); G.dpr = window.devicePixelRatio || 1;
    cv.width = r.width * G.dpr; cv.height = r.height * G.dpr; G.w = r.width; G.h = r.height; draw();
  };
  G.reset = () => {
    const xs = G.nodes.map(n => n.x), ys = G.nodes.map(n => n.y);
    const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
    G.scale = G.base = 0.92 * Math.min(G.w / (x1 - x0), G.h / (y1 - y0)); G.ox = G.w / 2 - G.scale * (x0 + x1) / 2; G.oy = G.h / 2 - G.scale * (y0 + y1) / 2;
    draw();
  };
  const sx = n => n.x * G.scale + G.ox, sy = n => n.y * G.scale + G.oy;
  const rad = n => Math.max(2, n.r * Math.min(1.1, Math.max(0.55, 0.8 * G.scale / G.base)));
  const visible = n => !G.type || n.e.ty === G.type;
  const focusSet = () => {
    if (G.sel) return new Set([G.sel, ...(G.adj.get(G.sel) || [])]);
    if (G.hl !== null) return new Set(G.nodes.filter(n => n.e.c1 === G.hl || n.e.c0 === G.hl || (G.hl === "" && !n.e.c1)).map(n => n.id));
    return null;
  };
  function draw() {
    if (!G.w) return;
    ctx.setTransform(G.dpr, 0, 0, G.dpr, 0, 0); ctx.clearRect(0, 0, G.w, G.h);
    const fs = focusSet();
    ctx.lineWidth = 1;
    for (const e of G.edges) {
      if (e.w < G.minW || !visible(e.a) || !visible(e.b)) continue;
      const on = fs && fs.has(e.a.id) && fs.has(e.b.id) && (!G.sel || e.a.id === G.sel || e.b.id === G.sel);
      if (fs && !on) continue;
      ctx.strokeStyle = on ? (e.rel ? "rgba(47,111,178,.75)" : "rgba(80,90,105,.45)") : (e.rel ? "rgba(47,111,178,.22)" : "rgba(120,130,145,.10)");
      ctx.beginPath(); ctx.moveTo(sx(e.a), sy(e.a)); ctx.lineTo(sx(e.b), sy(e.b)); ctx.stroke();
    }
    for (const n of G.nodes) {
      if (!visible(n)) continue;
      const dim = fs && !fs.has(n.id);
      ctx.globalAlpha = dim ? 0.12 : 1; ctx.fillStyle = n.col;
      ctx.beginPath(); ctx.arc(sx(n), sy(n), rad(n), 0, 7); ctx.fill();
      if (n.id === G.sel || n.id === G.hover) { ctx.strokeStyle = "#1d2530"; ctx.lineWidth = 2; ctx.stroke(); ctx.lineWidth = 1; }
    }
    ctx.globalAlpha = 1;
    if (G.labels) {
      ctx.font = "12px Segoe UI, Arial"; ctx.textAlign = "center"; ctx.fillStyle = "#1d2530";
      const z = G.scale / G.base, minR = fs ? 0 : z > 5 ? 4 : z > 2.5 ? 8 : z > 1.5 ? 12 : 15;
      let only = null;  // with a selection, label the node and its 30 biggest neighbours only
      if (fs) only = new Set([...fs].map(id => G.byId.get(id)).filter(visible).sort((a, b) => (b.id === G.sel) - (a.id === G.sel) || b.r - a.r).slice(0, 31).map(n => n.id));
      for (const n of G.nodes) {
        if (!visible(n) || (only && !only.has(n.id)) || n.r < minR) continue;
        const x = sx(n), y = sy(n); if (x < -50 || x > G.w + 50 || y < -20 || y > G.h + 20) continue;
        ctx.lineWidth = 3; ctx.strokeStyle = "rgba(255,255,255,.85)"; ctx.strokeText(n.e.n, x, y - rad(n) - 3); ctx.fillText(n.e.n, x, y - rad(n) - 3);
      }
      ctx.lineWidth = 1;
    }
  }
  G.draw = draw;
  const hit = (mx, my) => {
    let best = null, bd = 1e9;
    for (const n of G.nodes) { if (!visible(n)) continue; const d = Math.hypot(sx(n) - mx, sy(n) - my); if (d < rad(n) + 4 && d < bd) { bd = d; best = n; } }
    return best;
  };
  let drag = null, moved = false;
  cv.addEventListener("mousedown", ev => { drag = [ev.offsetX, ev.offsetY, G.ox, G.oy]; moved = false; cv.style.cursor = "grabbing"; });
  window.addEventListener("mouseup", () => { drag = null; cv.style.cursor = "grab"; });
  cv.addEventListener("mousemove", ev => {
    if (drag) { const dx = ev.offsetX - drag[0], dy = ev.offsetY - drag[1]; if (Math.abs(dx) + Math.abs(dy) > 3) moved = true; G.ox = drag[2] + dx; G.oy = drag[3] + dy; draw(); return; }
    const n = hit(ev.offsetX, ev.offsetY); const tip = $("#tip");
    if (n !== (G.hover && G.byId.get(G.hover))) { G.hover = n ? n.id : null; draw(); }
    if (n) { tip.style.display = "block"; tip.style.left = (ev.offsetX + 14) + "px"; tip.style.top = (ev.offsetY + 10) + "px";
      tip.innerHTML = `<b>${esc(n.e.n)}</b><br>${esc(TYPE_HE[n.e.ty] || n.e.ty)} · ${n.e.m} אזכורים · ${(G.adj.get(n.id) || new Set()).size} שכנים`; }
    else tip.style.display = "none";
  });
  cv.addEventListener("click", ev => {
    if (moved) return;
    const n = hit(ev.offsetX, ev.offsetY);
    if (n) location.hash = "e=" + n.id; else { G.sel = null; G.hl = null; markLegend(); draw(); }
  });
  cv.addEventListener("wheel", ev => {
    ev.preventDefault(); const f = Math.exp(-ev.deltaY * 0.0015);
    G.ox = ev.offsetX - (ev.offsetX - G.ox) * f; G.oy = ev.offsetY - (ev.offsetY - G.oy) * f; G.scale *= f; draw();
  }, {passive: false});
  window.addEventListener("resize", fit);
  G.focus = id => {
    const n = G.byId.get(id); if (!n) return;
    G.sel = id; G.hl = null; markLegend(); G.scale = Math.max(G.scale, 3 * G.base);
    G.ox = G.w / 2 - n.x * G.scale; G.oy = G.h / 2 - n.y * G.scale; draw();
  };
  fit(); G.reset();
}
function markLegend() { document.querySelectorAll("#legend div[data-hl]").forEach(d => d.classList.toggle("dim", G.hl !== null && d.dataset.hl !== G.hl)); }

// ---------------------------------------------------------------- search tab
function runSearch() {
  const q = $("#s-q").value.trim(), kind = $("#s-kind").value;
  if (!q) { $("#s-res").innerHTML = `<p class="muted">הקלד מילות חיפוש.</p>`; return; }
  const hits = IDX.search(q, 400);
  const g = {E: [], C: [], F: [], R: [], Q: []};
  for (const [k, id] of hits) { if (k === "F" && kind && D.claims.F[id].k !== kind) continue; if (g[k].length < (k === "E" ? 15 : k === "C" ? 6 : 25)) g[k].push(id); }
  const sec = (title, arr, fn) => arr.length ? `<h3>${title} (${arr.length})</h3>${arr.map(fn).join("")}` : "";
  $("#s-res").innerHTML = (sec("ישויות", g.E, id => `<div class="item">${entLink(id)} <span class="tag">${esc(TYPE_HE[D.entities[id].ty])}</span> <span class="muted">${D.entities[id].m} אזכורים</span></div>`) +
    sec("נושאים", g.C, id => `<div class="item"><a class="lnk" href="#c=${id}">${esc(D.comms[id].ti)}</a><div class="src">${esc(D.comms[id].su.slice(0, 220))}…</div></div>`) +
    sec("ממצאים", g.F, id => claimItem("F", id)) + sec("המלצות", g.R, id => claimItem("R", id)) + sec("נתונים כמותיים", g.Q, id => claimItem("Q", id)))
    || `<p class="muted">לא נמצאו תוצאות. נסה מילה אחרת או צורה קצרה יותר (למשל "מפונ" במקום "המפונים").</p>`;
}

// ---------------------------------------------------------------- topics, docs
function renderTopics() {
  const broad = Object.entries(D.comms).filter(([, c]) => c.lv === 1).sort((a, b) => b[1].n - a[1].n);
  const lone = Object.entries(D.comms).filter(([, c]) => c.lv === 0 && !c.pa);
  $("#t-list").innerHTML = broad.map(([id, c]) => `<div class="item"><h2><span class="dot" style="background:${c.col}"></span><a class="lnk" href="#c=${id}">${esc(c.ti)}</a></h2>
    <div>${esc(c.su)}</div><div class="src">תת־נושאים: ${c.ch.map(x => `<a class="lnk" href="#c=${x}">${esc(D.comms[x].ti)}</a>`).join(" · ")}</div></div>`).join("") +
    (lone.length ? `<h3>נושאים נוספים</h3>` + lone.map(([id, c]) => `<div class="item"><a class="lnk" href="#c=${id}">${esc(c.ti)}</a><div class="src">${esc(c.su.slice(0, 260))}…</div></div>`).join("") : "");
}
function renderDocs() {
  const cnt = d => ({f: Object.values(D.claims.F).filter(c => c.d.includes(d)).length, r: Object.values(D.claims.R).filter(c => c.d.includes(d)).length});
  const rows = Object.entries(D.docs).sort((a, b) => (b[1].y || 0) - (a[1].y || 0)).map(([d, x]) => { const c = cnt(d);
    return `<tr><td><a class="lnk" href="#d=${d}">${esc(x.ti)}</a></td><td>${esc(x.pu)}</td><td>${x.y || ""}</td><td>${x.n}</td><td>${c.f}</td><td>${c.r}</td></tr>`; });
  $("#d-list").innerHTML = `<table><tr><th>מסמך</th><th>מפרסם</th><th>שנה</th><th>קטעים</th><th>ממצאים</th><th>המלצות</th></tr>${rows.join("")}</table>`;
}

// ---------------------------------------------------------------- prepared queries
const QUERIES = [
  ["מי אחראי על מה", () => relTable("RESPONSIBLE_FOR", "גוף", "אחראי על")],
  ["מחלוקות בין גופים", () => relTable("DISPUTE_WITH", "צד א'", "צד ב'")],
  ["מי מתאם עם מי", () => relTable("COORDINATES_WITH", "גוף", "מתאם עם")],
  ["החלטות, תוכניות ומה הן קובעות", () => relTable(["ESTABLISHES", "APPLIES_TO", "AMENDS", "ISSUED"], "מקור", "יעד", true)],
  ["מאיפה פונו ולאן", () => relTable(["EVACUATED_FROM", "EVACUATED_TO"], "מי", "מקום", true)],
  ["המלצות לפי הגוף שאליו הן מופנות", recsByTarget],
  ["ליקויים לפי אירוע / תקופה", () => findingsBy("ליקוי")],
  ["הישגים שתועדו", () => findingsBy("הישג")],
  ["עמדות הגופים (טענות ותגובות)", () => findingsBy("עמדה")],
  ["הישויות המרכזיות לפי סוג", topEntities],
  ["נתונים כמותיים מרכזיים", topQuantities],
];
function relTable(types, h1, h2, showType) {
  types = [].concat(types); const rows = [];
  for (const [id, e] of Object.entries(D.entities)) for (const r of e.r) if (r.dir === "out" && types.includes(r.t))
    rows.push([e.d.length + (r.d || []).length, `<tr><td>${entLink(id)}</td>${showType ? `<td>${esc(REL_HE[r.t][0])}</td>` : ""}<td>${r.o ? entLink(r.o) : topicTag(r.topic)}</td>
      <td>${(r.q || []).slice(0, 1).map(q => `<div class="q">"${esc(q)}"</div>`).join("")}${sources(r.c, r.d)}</td></tr>`]);
  rows.sort((a, b) => b[0] - a[0]);
  return `<p class="muted">${rows.length} קשרים, ממוינים לפי כמות הראיות.</p><table><tr><th>${h1}</th>${showType ? "<th>קשר</th>" : ""}<th>${h2}</th><th>ציטוט ומקור</th></tr>${rows.map(r => r[1]).join("")}</table>`;
}
function recsByTarget() {
  const by = {};
  for (const [id, c] of Object.entries(D.claims.R)) for (const t of c.to) (by[t] = by[t] || []).push(id);
  return Object.entries(by).sort((a, b) => b[1].length - a[1].length).slice(0, 25).map(([t, ids]) =>
    `<div class="grp"><h3>${entLink(t)} (${ids.length})</h3>${ids.slice(0, 10).map(i => claimItem("R", i, {noAbout: true})).join("")}${ids.length > 10 ? `<p><a class="lnk" href="#e=${t}">כל ההמלצות ←</a></p>` : ""}</div>`).join("");
}
function findingsBy(kind) {
  const by = {};
  for (const [id, c] of Object.entries(D.claims.F)) if (c.k === kind) (by[c.p || "ללא תקופה"] = by[c.p || "ללא תקופה"] || []).push(id);
  return Object.entries(by).sort((a, b) => b[1].length - a[1].length).map(([p, ids]) =>
    `<div class="grp"><h3>${esc(p)} (${ids.length})</h3>${ids.slice(0, 15).map(i => claimItem("F", i)).join("")}${ids.length > 15 ? `<p class="muted">ועוד ${ids.length - 15} – אפשר לצמצם בלשונית החיפוש.</p>` : ""}</div>`).join("");
}
function topEntities() {
  const by = {};
  for (const [id, e] of Object.entries(D.entities)) (by[e.ty] = by[e.ty] || []).push(id);
  return Object.entries(by).map(([t, ids]) => `<div class="grp"><h3>${esc(TYPE_HE[t] || t)} (${ids.length})</h3><div>${ids.sort((a, b) => D.entities[b].m - D.entities[a].m).slice(0, 25).map(i => `${entLink(i)} <span class="muted">(${D.entities[i].m})</span>`).join(" · ")}</div></div>`).join("");
}
function topQuantities() {
  const ids = Object.keys(D.claims.Q).filter(i => D.claims.Q[i].a.some(e => D.entities[e] && D.entities[e].m >= 40)).slice(0, 120);
  return `<p class="muted">נתונים הקשורים לישויות המרכזיות (חיפוש מלא בלשונית החיפוש).</p>` + ids.map(i => claimItem("Q", i)).join("");
}

// ---------------------------------------------------------------- routing and wiring
function setTab(t) {
  document.querySelectorAll("#tabs button").forEach(b => b.classList.toggle("on", b.dataset.tab === t));
  document.querySelectorAll(".view").forEach(v => v.classList.toggle("on", v.id === "view-" + t));
  if (t === "graph" && G.draw) requestAnimationFrame(() => window.dispatchEvent(new Event("resize")));
}
function route() {
  const h = decodeURIComponent(location.hash.slice(1)); const [k, v] = h.split("=");
  if (k === "e") { entityPanel(v); if (G.byId.has(v)) { G.sel = v; G.hl = null; markLegend(); G.draw(); } }
  else if (k === "c") communityPanel(v);
  else if (k === "f" || k === "r" || k === "q") claimPanel(k.toUpperCase(), v);
  else if (k === "d") docPanel(v);
  else if (k === "tab") setTab(v);
}
document.addEventListener("click", ev => {
  const t = ev.target.closest("[data-src],[data-focus],[data-hl],#tabs button");
  if (!t) return;
  if (t.dataset.src) showSource(t.dataset.src);
  else if (t.dataset.focus) { setTab("graph"); setTimeout(() => G.focus(t.dataset.focus), 50); }
  else if (t.dataset.hl !== undefined && t.closest("#legend, #panel")) {
    const c = t.dataset.hl; G.sel = null; G.hl = G.hl === c ? null : c; markLegend(); if (t.closest("#panel")) setTab("graph"); G.draw();
  } else if (t.dataset.tab) setTab(t.dataset.tab);
});
$("#m-close").onclick = () => $("#modal").classList.remove("on");
$("#modal").onclick = ev => { if (ev.target.id === "modal") $("#modal").classList.remove("on"); };
$("#p-close").onclick = () => { $("#p-body").innerHTML = ""; G.sel = null; G.draw && G.draw(); };
window.addEventListener("hashchange", route);

Promise.all(["graph", "entities", "claims", "communities", "docs"].map(n => getJSON(n)))
  .then(([graph, entities, claims, comms, docs]) => {
    Object.assign(D, {graph, entities, claims, comms, docs, pages: null});
    $("#stats").textContent = `${Object.keys(docs).length} מסמכים · ${Object.keys(entities).length} ישויות · ${Object.keys(claims.F).length} ממצאים · ${Object.keys(claims.R).length} המלצות · ${Object.keys(claims.Q).length} נתונים · ${Object.keys(comms).length} נושאים`;
    IDX = new Index();
    for (const [id, e] of Object.entries(entities)) IDX.add(["E", id], e.n + " " + e.al.join(" "), 4);
    for (const [id, c] of Object.entries(comms)) IDX.add(["C", id], c.ti + " " + c.ti + " " + c.su, 1.5);
    for (const k of ["F", "R"]) for (const [id, c] of Object.entries(claims[k])) IDX.add([k, id], c.s, 1);
    for (const [id, c] of Object.entries(claims.Q)) IDX.add(["Q", id], `${c.v} ${c.u} ${c.w}`, 1);
    $("#g-names").innerHTML = graph.nodes.map(n => `<option value="${esc(entities[n[0]].n)}">`).join("");
    const types = [...new Set(Object.values(entities).map(e => e.ty))];
    $("#g-type").innerHTML += types.map(t => `<option value="${t}">${esc(TYPE_HE[t] || t)}</option>`).join("");
    $("#s-kind").innerHTML += [...new Set(Object.values(claims.F).map(c => c.k).filter(Boolean))].map(k => `<option>${esc(k)}</option>`).join("");
    $("#q-pick").innerHTML = QUERIES.map((q, i) => `<option value="${i}">${esc(q[0])}</option>`).join("");
    const runQ = () => { $("#q-res").innerHTML = QUERIES[+$("#q-pick").value][1](); };
    $("#q-pick").onchange = runQ; runQ();
    renderTopics(); renderDocs(); initGraph();
    let t; $("#s-q").addEventListener("input", () => { clearTimeout(t); t = setTimeout(runSearch, 200); }); $("#s-kind").onchange = runSearch;
    $("#g-weight").oninput = ev => { G.minW = +ev.target.value; $("#g-weight-v").textContent = ev.target.value; G.draw(); };
    $("#g-type").onchange = ev => { G.type = ev.target.value; G.draw(); };
    $("#g-labels").onchange = ev => { G.labels = ev.target.checked; G.draw(); };
    $("#g-reset").onclick = () => { G.sel = null; G.hl = null; markLegend(); G.reset(); };
    $("#g-find").addEventListener("change", ev => {
      const v = norm(ev.target.value); const n = graph.nodes.find(x => norm(entities[x[0]].n) === v) || graph.nodes.find(x => norm(entities[x[0]].n).includes(v));
      if (n) { location.hash = "e=" + n[0]; G.focus(n[0]); }
    });
    // page numbers for citations come with the source passages; fetch them in the background
    loadChunks().then(ch => { D.pages = Object.fromEntries(Object.entries(ch).filter(([, p]) => p[1]).map(([c, p]) => [c, p[1]])); });
    if (location.hash) route();
  })
  .catch(err => { $("#stats").textContent = "שגיאה בטעינת הנתונים (" + err.message + "). יש לפתוח את הדף דרך שרת אינטרנט ולא כקובץ מקומי."; });
