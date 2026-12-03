// Semantic + hybrid (GraphRAG) retrieval in the browser. A port of step5 index.search and step10 retrieve_v3:
// same Hebrew tokenizer, BM25 + dense RRF, entity matching, routing, graph votes, community selection.
// Dense vectors: multilingual-e5-small (int8, data/vec.bin); the query is embedded in the browser with transformers.js.
const TF_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";
const $ = s => document.querySelector(s);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const FINAL = {"ך": "כ", "ם": "מ", "ן": "נ", "ף": "פ", "ץ": "צ"};
const fin = s => s.replace(/[ךםןףץ]/g, c => FINAL[c]);
const TYPE_HE = {Organization: "ארגון", Place: "מקום", LegalNorm: "חקיקה ונהלים", PopulationGroup: "קבוצת אוכלוסייה",
  Role: "תפקיד", GovernmentDecision: "החלטת ממשלה", Person: "אדם", Plan: "תוכנית", System: "מערכת", Event: "אירוע"};
const REL_HE = {RESPONSIBLE_FOR: "אחראי על", PART_OF: "חלק מ/כפוף ל", ISSUED: "קבע/פרסם", ESTABLISHES: "מקים/מסדיר",
  AMENDS: "מתקן/מחליף", APPLIES_TO: "חל על", EVACUATED_FROM: "פונו מ", EVACUATED_TO: "פונו אל",
  OCCURRED_IN: "התרחש ב", DURING: "בזמן", COORDINATES_WITH: "מתאם עם", DISPUTE_WITH: "במחלוקת עם"};
const ROUTE_HE = {local: "מקומי (שאלה ממוקדת)", global: "רחב (תמונה כוללת)", hybrid: "היברידי (השוואה / ישות בשאלה רחבה)"};

// ---------------------------------------------------------------- rules ported from step10/retrieve.py
const GENERIC = new Set(["המשרד", "הממשלה", "יחד", 'המשל"ט', "הרשות", "הוועדה", "המערך", "המטה", "התוכנית", "ההחלטה", "המדינה",
  "הצבא", "המשטרה", "הקבינט", "הפורום", "המינהלת", "הנציבות", "האגף"]);
const GLOBAL_RX = new RegExp("(מה(ם|ן)?\\s+(היו|הם|הן|היה|היתה)\\s+ה(כשלים|ליקויים|לקחים|בעיות|מגמות|נושאים|פערים|קשיים|סוגיות|גורמים)" +
  "|באופן כללי|סכ(ם|מו)|סיכום|תמונה (כוללת|רחבה)|עיקרי|מרכזי(ים|ות)?|לאורך השנים|בכלל המסמכים" +
  "|מגמ(ה|ות)|דפוס(ים)? חוזר|חוזר(ים|ות) על עצמ|השווה|השוואה|לעומת|בין המלחמות|מה למדנו|לקחי)");
const COMPARE_RX = /(ההבדל|הבדל בין|ההבדלים|בהשוואה|השוו(ה|אה)|לעומת|בין .{2,40} לבין)/;
const QWORDS = new Set("איזו איזה אילו אלו מהו מהי מהם מהן מדוע למה כיצד איך האם מתי היכן כמה סכם סכמו תאר תארו הסבר הסבירו פרט פרטו השווה השוו ציין ציינו מנה מנו".split(" "));
const STOP = new Set(fin("של את על עם או גם כי אם לא זה זו הוא היא הם הן כל אשר בין לפי כך אך עד יותר רק מן אל כן").split(" "));
const PREF2 = ["וה", "שה", "מה", "וב", "ול", "ומ", "וש", "כש", "לה", "בה", "שב", "של", "מש"];
const PREFIX_RX = /^(?:ו?(?:[בלמשכ]|כש)?ה|ו)(?=[א-ת]{3,})/;
const ANSWER_RULES = `אתה עונה על שאלות על פינוי וקליטת אוכלוסייה בחירום בישראל, אך ורק על סמך ההקשר שלהלן.
כללים:
1. כל טענה עובדתית נושאת ציון מקור בסוגריים מרובעים כפי שמופיע בהקשר: [c:...], [F...], [R...], [Q...], [C0-...]/[C1-...].
2. אם ההקשר אינו מספיק לתשובה מלאה - אמור זאת במפורש ופרט מה חסר. אל תשלים מידע ידע כללי.
3. מספרים - בדיוק כפי שהם מופיעים בהקשר.
4. כאשר מקורות חלוקים (למשל מחלוקת בין גופים, או נתונים שונים במסמכים שונים) - הצג את שני הצדדים ומי טוען מה.
5. ציין תקופה/אירוע (למשל מלחמת לבנון השנייה / חרבות ברזל) כשהדבר רלוונטי.
6. תשובה בעברית, תמציתית ומאורגנת; לשאלה רחבה - כותרות קצרות לפי נושא.`;
const EXAMPLES = ["מי היה אחראי על קליטת המפונים בבתי המלון?",
  'מה ההבדל בין אחריות רח"ל לאחריות משרד הפנים בקליטת המפונים?',
  "מה היו הכשלים המרכזיים בפינוי האוכלוסייה במלחמת חרבות ברזל?",
  "כמה מפונים שהו בבתי מלון?",
  "אילו המלצות ניתנו לרשויות המקומיות הקולטות?",
  "מה קרה עם תלמידים מפונים ומערכת החינוך?"];

const pyNorm = s => s.replace(/[״”“]/g, '"').replace(/׳/g, "'").replace(/־/g, "-").replace(/\s+/g, " ").trim();
const canon = s => pyNorm(s).split(" ").map(w => fin(/^[א-ת]/.test(w) && !w.slice(0, 3).includes('"') ? w.replace(PREFIX_RX, "") : w)).join(" ");
function tokens(text) {   // step5 index.tokens
  const out = [];
  for (const m of text.matchAll(/[א-ת]+(?:"[א-ת]+)?|[A-Za-z]+|\d+(?:[.,]\d+)*/g)) {
    const w = fin(m[0].toLowerCase()).replace(/"/g, "");
    if (STOP.has(w) || w.length < 2) continue;
    out.push(w);
    if (/^[א-ת]/.test(w)) {
      if (w.length >= 5 && PREF2.includes(w.slice(0, 2))) out.push(w.slice(2));
      if (w.length >= 4 && "והבלמשכ".includes(w[0])) out.push(w.slice(1));
    }
  }
  return out;
}
const reEsc = s => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

// ---------------------------------------------------------------- state
const D = {};             // entities, claims, comms, docs, chunks
const X = {};             // derived indexes
let embedder = null, modelState = "idle", lastCtx = null;

const status = (t, pct) => {
  $("#status").innerHTML = t;
  const bar = $("#bar");
  if (pct == null) { bar.style.display = "none"; return; }
  bar.style.display = "block"; bar.firstElementChild.style.width = Math.max(2, Math.min(100, pct)) + "%";
};

function getJSON(n, dir = X.dir ?? "data/") {
  return fetch(dir + n).then(r => {
    if (r.ok) return n.endsWith(".bin") ? r.arrayBuffer() : r.json();
    if (dir) { X.dir = ""; return getJSON(n, ""); }
    throw new Error(n);
  });
}

async function loadData() {
  const names = ["entities.json", "claims.json", "communities.json", "docs.json", "chunks.json", "vec_index.json", "vec.bin"];
  const [ents, claims, comms, docs, chunks, vidx, vbin] = await Promise.all(names.map(n => getJSON(n)));
  Object.assign(D, {entities: ents, claims, comms, docs, chunks});
  // vectors
  X.dim = vidx.dim; X.vec = new Int8Array(vbin); X.row = new Map(vidx.ids.map((id, i) => [id, i]));
  X.cids = vidx.ids.filter(i => i.startsWith("c:")).map(i => i.slice(2));
  // BM25 over every chunk (k1=1.5, b=0.75), as in step 5
  const docsTok = X.cids.map(cid => { const c = chunks[cid]; const m = new Map(); for (const t of tokens((c[2] || "") + "\n" + c[3])) m.set(t, (m.get(t) || 0) + 1); return m; });
  const N = docsTok.length, dl = docsTok.map(m => [...m.values()].reduce((a, b) => a + b, 0)), avg = dl.reduce((a, b) => a + b, 0) / N;
  const df = new Map(); for (const m of docsTok) for (const t of m.keys()) df.set(t, (df.get(t) || 0) + 1);
  X.post = new Map();
  docsTok.forEach((m, i) => { for (const [t, tf] of m) {
    const idf = Math.log(1 + (N - df.get(t) + 0.5) / (df.get(t) + 0.5));
    if (!X.post.has(t)) X.post.set(t, []);
    X.post.get(t).push([i, idf * tf * 2.5 / (tf + 1.5 * (1 - 0.75 + 0.75 * dl[i] / avg))]);
  }});
  // corpus surface words, for the coverage warning
  X.surface = new Set(); for (const cid of X.cids) for (const w of chunks[cid][3].match(/[א-ת]+|[A-Za-z]+|\d+/g) || []) X.surface.add(fin(w));
  // aliases -> entity (ambiguous aliases go to the most-mentioned entity only if it dominates 3x)
  const amap = new Map();
  for (const [id, e] of Object.entries(ents)) for (const a of [e.n, ...(e.al || [])]) {
    if (GENERIC.has(pyNorm(a))) continue;
    const c = canon(a);
    if (c.replace(/["\s]/g, "").length >= 3 || c.includes('"')) { if (!amap.has(c)) amap.set(c, new Set()); amap.get(c).add(id); }
  }
  X.alias = new Map();
  for (const [a, set] of amap) {
    const ids = [...set].sort((x, y) => ents[y].m - ents[x].m);
    if (ids.length === 1 || ents[ids[0]].m >= 3 * ents[ids[1]].m) X.alias.set(a, ids[0]);
  }
  const alts = [...X.alias.keys()].sort((a, b) => b.length - a.length).map(reEsc);
  X.aliasRx = new RegExp(`(?<![א-ת\\w"])(?:[ובלמשכ]{1,2}(?=[א-ת]))?(${alts.join("|")})(?![א-ת\\w])`, "g");
  // claim -> entities, quantities by chunk, community family
  X.qByChunk = new Map(); for (const [id, q] of Object.entries(claims.Q)) for (const c of q.c) { if (!X.qByChunk.has(c)) X.qByChunk.set(c, []); X.qByChunk.get(c).push(id); }
  X.family = id => comms[id].pa || id;
  X.rowOfChunk = new Map(X.cids.map((c, i) => [c, i]));
}

async function loadModel() {
  if (embedder || modelState === "loading") return;
  if (/[?&]nomodel/.test(location.search)) { modelState = "failed"; status("מצב בדיקה: חיפוש לפי מילים וגרף בלבד."); return; }
  modelState = "loading";
  const files = {};
  try {
    const {pipeline, env} = await import(TF_URL);
    env.allowLocalModels = false;
    embedder = await pipeline("feature-extraction", "Xenova/multilingual-e5-small", {dtype: "q8", progress_callback: p => {
      if (p.status === "progress" && p.total) {
        files[p.file] = [p.loaded, p.total];
        const [l, t] = Object.values(files).reduce((a, [x, y]) => [a[0] + x, a[1] + y], [0, 0]);
        status(`טוען מודל שפה לחיפוש סמנטי (פעם ראשונה בלבד): ${(l / 1e6).toFixed(0)} מתוך ${(t / 1e6).toFixed(0)}MB`, 100 * l / t);
      }
    }});
    modelState = "ready";
    status("מוכן. כתוב שאלה או בחר דוגמה.");
  } catch (e) {
    console.error(e); modelState = "failed";
    status("לא ניתן לטעון את מודל השפה; החיפוש יעבוד לפי מילים וגרף בלבד.");
  }
}

async function embedQuery(q) {
  if (modelState !== "ready") return null;
  const t = await embedder("query: " + q, {pooling: "mean", normalize: true});
  return Float32Array.from(t.data);
}
function cos(qv, id) {
  const r = X.row.get(id); if (r == null || !qv) return 0;
  let s = 0; const o = r * X.dim;
  for (let i = 0; i < X.dim; i++) s += qv[i] * X.vec[o + i];
  return s / 127;
}
// lexical stand-in when the model is unavailable: share of question terms found in the text
function lex(qt, text) { if (!qt.size) return 0; const tt = new Set(tokens(text)); let h = 0; for (const t of qt) if (tt.has(t)) h++; return 0.5 + 0.4 * h / qt.size; }

// ---------------------------------------------------------------- retrieval (step 5 + step 10 v3)
function searchChunks(q, qv, k = 40, pool = 80) {
  const n = X.cids.length;
  const bm = new Float32Array(n);
  for (const t of tokens(q)) for (const [i, w] of X.post.get(t) || []) bm[i] += w;
  const dense = new Float32Array(n);
  if (qv) for (let i = 0; i < n; i++) dense[i] = cos(qv, "c:" + X.cids[i]);
  const score = new Map();
  if (qv) [...dense.keys()].sort((a, b) => dense[b] - dense[a]).slice(0, pool).forEach((i, r) => score.set(i, (score.get(i) || 0) + 1 / (60 + r)));
  [...bm.keys()].sort((a, b) => bm[b] - bm[a]).slice(0, pool).forEach((i, r) => { if (bm[i] > 0) score.set(i, (score.get(i) || 0) + 1 / (60 + r)); });
  const out = [], seen = new Set();
  for (const [i, s] of [...score.entries()].sort((a, b) => b[1] - a[1])) {
    const cid = X.cids[i], key = D.chunks[cid][5] || cid;
    if (seen.has(key)) continue;
    seen.add(key); seen.add(cid);
    out.push({id: cid, score: s, dense: dense[i], bm25: bm[i]});
    if (out.length === k) break;
  }
  return out;
}
function seedEntities(q) {
  const found = new Map();
  for (const m of canon(q).matchAll(X.aliasRx)) { const id = X.alias.get(m[1]); if (id && !found.has(id)) found.set(id, m[1]); }
  return [...found.keys()].map(id => { const e = D.entities[id];
    return {id, name: e.n, type: e.ty, generic: e.ty === "Event" || (e.ty === "PopulationGroup" && e.d.length >= 12)}; });
}
function route(q, seeds) {
  if (COMPARE_RX.test(q)) return "hybrid";
  const g = GLOBAL_RX.test(q), specific = seeds.filter(s => s.type !== "Event");
  if (g && specific.length) return "hybrid";
  return g ? "global" : "local";
}
function missingTerms(q) {
  const covered = w => { w = fin(w); const forms = [w]; for (const i of [1, 2, 3]) if (w.length - i >= 3 && /^[ובלמשכה]+$/.test(w.slice(0, i))) forms.push(w.slice(i)); return forms.some(f => X.surface.has(f)); };
  return [...new Set(q.match(/[א-ת]{3,}|[A-Za-z]{3,}|\d{4}/g) || [])].filter(w => !STOP.has(w) && !QWORDS.has(w) && !covered(w)).sort();
}
function claims(kind, qv, qt, seedIds, k) {
  const C = D.claims[kind], sc = new Map();
  const base = id => qv ? cos(qv, id) : lex(qt, C[id].s);
  // nearest 40 by vector
  Object.keys(C).map(id => [id, base(id)]).sort((a, b) => b[1] - a[1]).slice(0, 40).forEach(([id, s]) => sc.set(id, s));
  // claims attached to the question's entities
  if (seedIds.size) {
    Object.entries(C).map(([id, c]) => [id, [...new Set([...(c.a || []), ...(c.to || [])])].filter(e => seedIds.has(e)).length])
      .filter(([, h]) => h).map(([id, h]) => [id, base(id), h]).sort((a, b) => b[1] - a[1]).slice(0, 60)
      .forEach(([id, s, h]) => sc.set(id, Math.max(sc.get(id) || 0, s) + 0.01 * Math.min(h, 2)));
  }
  return [...sc.entries()].sort((a, b) => b[1] - a[1]).slice(0, k).map(([id, s]) => ({id, score: s}));
}
function relations(seedIds, k) {
  if (!seedIds.size) return [];
  const out = [], seen = new Set();
  for (const s of seedIds) for (const r of D.entities[s].r) {
    if (!r.o) continue;
    const [a, b] = r.dir === "out" ? [s, r.o] : [r.o, s];
    const key = a + r.t + b; if (seen.has(key)) continue; seen.add(key);
    out.push({a, b, t: r.t, q: (r.q || [])[0] || "", c: r.c || [], n: (r.d || []).length, both: seedIds.has(a) && seedIds.has(b) ? 1 : 0});
  }
  return out.sort((x, y) => y.both - x.both || y.n - x.n).slice(0, k);
}
function quantities(qv, qt, seedIds, chunkIds, k) {
  const cand = new Set();
  for (const c of chunkIds) for (const id of X.qByChunk.get(c) || []) cand.add(id);
  for (const [id, q] of Object.entries(D.claims.Q)) if (q.a.some(e => seedIds.has(e))) cand.add(id);
  return [...cand].slice(0, 400).map(id => { const q = D.claims.Q[id];
    return {id, score: (qv ? cos(qv, id) : lex(qt, q.w)) + (q.c.some(c => chunkIds.has(c)) ? 0.02 : 0)}; })
    .sort((a, b) => b.score - a.score).slice(0, k);
}
function communities(qv, qt, seedIds, k, globalMode) {
  const base = id => qv ? cos(qv, id) : lex(qt, D.comms[id].ti + " " + D.comms[id].su);
  if (globalMode) {
    const rows = Object.keys(D.comms).map(id => ({id, s: base(id)})).sort((a, b) => b.s - a.s).slice(0, 20)
      .map(r => ({...r, rank: r.s + 0.004 * (D.comms[r.id].im || 0)})).sort((a, b) => b.rank - a.rank);
    const out = [], per = new Map();
    for (const r of rows) { const f = X.family(r.id); if ((per.get(f) || 0) >= 2) continue; per.set(f, (per.get(f) || 0) + 1); out.push(r.id); if (out.length === k) break; }
    return out;
  }
  const hits = new Map();
  for (const s of seedIds) for (const c of [D.entities[s].c0, D.entities[s].c1]) if (c) hits.set(c, (hits.get(c) || 0) + 1);
  const rows = [...hits.entries()].map(([id, h]) => ({id, r: base(id) + 0.01 * Math.min(h, 3)})).sort((a, b) => b.r - a.r).map(r => r.id);
  if (rows.length < k) for (const id of Object.keys(D.comms).filter(id => !D.comms[id].lv).sort((a, b) => base(b) - base(a)).slice(0, 5)) if (!rows.includes(id)) rows.push(id);
  return rows.slice(0, k);
}

async function retrieve(q, mode) {
  const qv = await embedQuery(q), qt = new Set(tokens(q));
  const seeds = seedEntities(q), rt = route(q, seeds);
  const boost = new Set(seeds.filter(s => !s.generic).map(s => s.id));
  const graph = mode === "graph" || (mode === "auto" && rt !== "local");
  const broad = rt === "global" || (GLOBAL_RX.test(q) && !COMPARE_RX.test(q));
  const text = searchChunks(q, qv);
  // seed-entity boost (step 10 chunks())
  for (const c of text) { c.hits = D.chunks[c.id][4].filter(e => boost.has(e)).length; c.rank = c.score + 0.004 * Math.min(c.hits, 3); }
  text.sort((a, b) => b.rank - a.rank);
  const res = {question: q, route: rt, graph, broad, seeds, missing: missingTerms(q), semantic: !!qv,
    findings: [], recs: [], rels: [], quants: [], comms: [], chunks: []};
  if (!graph) {
    res.chunks = text.slice(0, 12);
    res.quants = quantities(qv, qt, boost, new Set(res.chunks.slice(0, 8).map(c => c.id)), 4);
    return res;
  }
  res.findings = claims("F", qv, qt, boost, broad ? 12 : 8);
  res.recs = claims("R", qv, qt, boost, 4);
  res.rels = rt !== "global" ? relations(boost, 6) : [];
  // graph votes for source chunks
  const votes = new Map(), vote = (c, w) => votes.set(c, (votes.get(c) || 0) + w);
  res.findings.forEach((f, r) => D.claims.F[f.id].c.slice(0, 2).forEach(c => vote(c, 1 / (1 + r * 0.3))));
  res.recs.forEach((x, r) => D.claims.R[x.id].c.slice(0, 2).forEach(c => vote(c, 0.6 / (1 + r * 0.3))));
  res.rels.forEach(x => x.c.slice(0, 2).forEach(c => vote(c, 0.3)));
  const order = text.slice(0, 6), docs = new Set(order.map(c => D.chunks[c.id][0]));
  let added = 0;
  for (const [cid] of [...votes.entries()].sort((a, b) => b[1] - a[1])) {
    if (added >= 4) break;
    const ch = D.chunks[cid]; if (!ch || docs.has(ch[0])) continue;
    order.push({...(text.find(t => t.id === cid) || {id: cid, score: 0, dense: cos(qv, "c:" + cid), bm25: 0}), graphAdded: true});
    docs.add(ch[0]); added++;
  }
  const ids = new Set(order.map(c => c.id));
  res.chunks = [...order, ...text.slice(6).filter(c => !ids.has(c.id))].slice(0, 14);
  const nComm = broad ? 6 : (rt === "hybrid" ? 2 : 0);
  res.comms = nComm ? communities(qv, qt, boost, nComm, broad || rt !== "local") : [];
  res.quants = quantities(qv, qt, boost, new Set(res.chunks.slice(0, 12).map(c => c.id)), 4);
  return res;
}

// ---------------------------------------------------------------- context for an answering model (render_v2)
const docName = d => D.docs[d] ? `${D.docs[d].ti} (${D.docs[d].pu}${D.docs[d].y ? ", " + D.docs[d].y : ""})` : d;
function renderContext(r, budget = 20000) {
  const L = [`# הקשר לשאלה: ${r.question}`, `(מסלול: ${r.route})`];
  if (r.missing.length) L.push(`אזהרת כיסוי: המונחים הבאים מהשאלה אינם מופיעים כלל במאגר המסמכים: ${r.missing.join(", ")}. ייתכן שהמאגר אינו עוסק בהם - אל תניח שההקשר עונה עליהם.`);
  if (r.seeds.length) L.push("ישויות שזוהו בשאלה: " + r.seeds.map(e => `${e.name} (${e.type})`).join(", "));
  const chunks = []; let size = 0;
  for (const c of r.chunks) { const ch = D.chunks[c.id]; const t = `\n[c:${c.id}] ${docName(ch[0])}${ch[1] ? `, עמ' ${ch[1]}` : ""}\n${ch[3]}`; if (size + t.length > budget * 0.75 && chunks.length) break; chunks.push([c.id, t]); size += t.length; }
  const shown = new Set(chunks.map(c => c[0]));
  const shownIds = new Set([...r.findings, ...r.recs, ...r.quants].map(x => x.id));
  const src = cs => { const tags = cs.filter(c => shown.has(c)).map(c => `[c:${c}]`); const ds = [...new Set(cs.filter(c => !shown.has(c)).map(c => c.split("#")[0]))];
    return [...tags, ...(ds.length ? [`(מסמך: ${ds.join(", ")})`] : [])].join(" "); };
  if (r.comms.length) {
    L.push("\n## סיכומי נושא (קהילות בגרף) - תמונה רחבה; לפרטים ולמספרים העדף את קטעי המקור");
    for (const id of r.comms) { const c = D.comms[id]; L.push(`\n[${id}] ${c.ti}\n${c.su}`); for (const k of c.kp) L.push(`  - ${k.x} ` + k.r.filter(x => shownIds.has(x)).map(x => `[${x}]`).join(" ")); }
  }
  if (r.findings.length) { L.push("\n## אינדקס ממצאים (תמצית; הנוסח המלא בקטעי המקור)");
    for (const f of r.findings) { const c = D.claims.F[f.id]; L.push(`[${f.id}] (${c.k}) ${c.s}${c.p ? " | " + c.p : ""} ${src(c.c.slice(0, 3))}`); } }
  if (r.recs.length) { L.push("\n## אינדקס המלצות");
    for (const x of r.recs) { const c = D.claims.R[x.id]; const to = c.to.map(e => D.entities[e]?.n).filter(Boolean); L.push(`[${x.id}] ${c.s}${to.length ? " | אל: " + to.join(", ") : ""} ${src(c.c.slice(0, 3))}`); } }
  if (r.rels.length) { L.push("\n## קשרים בגרף");
    for (const x of r.rels) L.push(`- ${D.entities[x.a].n} —${REL_HE[x.t] || x.t}→ ${D.entities[x.b].n} (${x.n} מסמכים): "${x.q}" ${src(x.c)}`); }
  if (r.quants.length) { L.push("\n## נתונים כמותיים");
    for (const x of r.quants) { const q = D.claims.Q[x.id]; L.push(`[${x.id}] ${q.v} ${q.u} — ${q.w}${q.dt ? ` (${q.dt})` : ""} ${src(q.c)}`); } }
  if (chunks.length) { L.push("\n## קטעי מקור"); for (const [, t] of chunks) L.push(t); }
  return L.join("\n");
}

// ---------------------------------------------------------------- display
const EXPLORER = "index.html";
const ent = id => D.entities[id] ? `<a class="lnk" href="${EXPLORER}#e=${id}" target="_blank" rel="noopener">${esc(D.entities[id].n)}</a>` : "";
const srcLinks = cs => (cs || []).slice(0, 3).map(c => `<span class="lnk" data-src="${esc(c)}">${esc(docName(c.split("#")[0]))}${D.chunks[c] && D.chunks[c][1] ? `, עמ' ${D.chunks[c][1]}` : ""}</span>`).join(" · ");
function highlight(text, q) {
  const words = [...new Set(tokens(q))].filter(w => w.length >= 3).sort((a, b) => b.length - a.length);
  let h = esc(text);
  if (!words.length) return h;
  // match on the raw text (finals and quote marks vary), so build a loose pattern per word
  const loose = w => [...w].map(ch => ({"כ": "[כך]", "מ": "[מם]", "נ": "[נן]", "פ": "[פף]", "צ": "[צץ]"}[ch] || reEsc(ch))).join("[\"״']?");
  return h.replace(new RegExp(`(${words.map(loose).join("|")})`, "g"), "<mark>$1</mark>");
}
function section(title, n, body, open = true) { return n ? `<details class="sec"${open ? " open" : ""}><summary>${title} (${n})</summary>${body}</details>` : ""; }

function show(r) {
  const maxS = Math.max(...r.chunks.map(c => c.score), 1e-9);
  const ents = r.seeds.map(s => ent(s.id) + ` <span class="muted">(${esc(TYPE_HE[s.type] || s.type)})</span>`).join(" · ");
  let html = `<div class="summary"><b>מסלול:</b> ${ROUTE_HE[r.route]} · <b>הצגה:</b> ${r.graph ? "GraphRAG מלא (קטעים + גרף)" : "סמנטי (קטעי מקור)"}
    ${r.semantic ? "" : " · <b>חיפוש מילים בלבד</b> (מודל השפה לא נטען)"}
    ${ents ? `<br><b>ישויות שזוהו בשאלה:</b> ${ents}` : ""}</div>`;
  if (r.missing.length) html += `<div class="warn">${r.missing.length === 1 ? "המונח" : "המונחים"} ${r.missing.map(w => `"${esc(w)}"`).join(", ")} ${r.missing.length === 1 ? "אינו מופיע" : "אינם מופיעים"} באף אחד מהמסמכים. ייתכן שהמאגר אינו עוסק בכך.</div>`;
  html += section("סיכומי נושא מהגרף", r.comms.length, r.comms.map(id => { const c = D.comms[id];
    return `<div class="item"><b><a class="lnk" href="${EXPLORER}#c=${id}" target="_blank" rel="noopener">${esc(c.ti)}</a></b> <span class="muted">${c.lv ? "נושא רחב" : "תת־נושא"}</span><div>${esc(c.su)}</div></div>`; }).join(""), r.route === "global");
  html += section("קטעי מקור", r.chunks.length, r.chunks.map((c, i) => { const ch = D.chunks[c.id];
    return `<div class="item"><span class="score" title="ציון התאמה"><i style="width:${Math.round(100 * c.score / maxS)}%"></i></span>
      <b>${i + 1}.</b> ${esc(docName(ch[0]))}${ch[1] ? `, עמ' ${ch[1]}` : ""}
      ${c.graphAdded ? `<span class="tag">נוסף בזכות הגרף</span>` : ""}${c.hits ? `<span class="tag">מזכיר ישות מהשאלה</span>` : ""}
      <div class="src">${esc((ch[2] || "").split(" › ").slice(-2).join(" › "))}</div>
      <div class="ptext clip">${highlight(ch[3], r.question)}</div><span class="lnk more">הצג הכול</span></div>`; }).join(""));
  html += section("ממצאים", r.findings.length, r.findings.map(f => { const c = D.claims.F[f.id];
    return `<div class="item"><span class="tag k">${esc(c.k || "ממצא")}</span>${c.p ? `<span class="tag">${esc(c.p)}</span>` : ""} <a class="lnk muted" href="${EXPLORER}#f=${f.id}" target="_blank" rel="noopener">${f.id}</a>
      <div>${esc(c.s)}</div><div class="src">${c.a.slice(0, 5).map(ent).join(" · ")}</div><div class="src">מקור: ${srcLinks(c.c)}</div></div>`; }).join(""));
  html += section("המלצות", r.recs.length, r.recs.map(x => { const c = D.claims.R[x.id];
    return `<div class="item"><span class="tag k">המלצה</span> <a class="lnk muted" href="${EXPLORER}#r=${x.id}" target="_blank" rel="noopener">${x.id}</a>
      <div>${esc(c.s)}</div>${c.to.length ? `<div class="src">אל: ${c.to.map(ent).join(" · ")}</div>` : ""}<div class="src">מקור: ${srcLinks(c.c)}</div></div>`; }).join(""));
  html += section("קשרים בגרף בין ישויות", r.rels.length, r.rels.map(x =>
    `<div class="item">${ent(x.a)} <b>${esc(REL_HE[x.t] || x.t)}</b> ${ent(x.b)}${x.q ? `<div class="q">"${esc(x.q)}"</div>` : ""}<div class="src">מקור: ${srcLinks(x.c)}</div></div>`).join(""));
  html += section("נתונים כמותיים", r.quants.length, r.quants.map(x => { const q = D.claims.Q[x.id];
    return `<div class="item"><b>${esc(q.v)} ${esc(q.u)}</b> – ${esc(q.w)}${q.dt ? ` (${esc(q.dt)})` : ""}<div class="src">מקור: ${srcLinks(q.c)}</div></div>`; }).join(""));
  $("#out").innerHTML = html;
}

// ---------------------------------------------------------------- events
async function run() {
  const q = $("#q").value.trim(); if (!q || !D.chunks) return;
  if (modelState === "loading") { status("ממתין לסיום טעינת מודל השפה…"); while (modelState === "loading") await new Promise(r => setTimeout(r, 200)); }
  $("#go").disabled = true; status("מחפש…");
  const t0 = performance.now();
  try {
    lastCtx = await retrieve(q, $("#mode").value);
    show(lastCtx); $("#copy").disabled = false;
    status(`נמצאו ${lastCtx.chunks.length} קטעי מקור${lastCtx.graph ? `, ${lastCtx.findings.length} ממצאים, ${lastCtx.recs.length} המלצות` : ""} · ${Math.round(performance.now() - t0)} מילישניות`);
    history.replaceState(null, "", "#q=" + encodeURIComponent(q));
  } catch (e) { console.error(e); status("שגיאה בחיפוש: " + esc(e.message)); }
  $("#go").disabled = false;
}
$("#go").addEventListener("click", run);
$("#q").addEventListener("keydown", e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); run(); } });
$("#copy").addEventListener("click", async () => {
  if (!lastCtx) return;
  const text = `${ANSWER_RULES}\n\n${renderContext(lastCtx)}\n\n# השאלה\n${lastCtx.question}\n\n# תשובה (עם ציוני מקור)`;
  try { await navigator.clipboard.writeText(text); status(`ההנחיה הועתקה (${text.length.toLocaleString()} תווים). הדבק אותה ב־Claude או במודל שפה אחר.`); }
  catch { $("#m-body").innerHTML = `<p>העתק את הטקסט (Ctrl+A, Ctrl+C):</p><textarea style="width:100%;height:60vh">${esc(text)}</textarea>`; $("#modal").classList.add("on"); $("#m-body textarea").select(); }
});
$("#examples").innerHTML = EXAMPLES.map(e => `<span class="chip">${esc(e)}</span>`).join("");
document.addEventListener("click", e => {
  const t = e.target;
  if (t.classList.contains("chip")) { $("#q").value = t.textContent; run(); }
  else if (t.classList.contains("more")) { const p = t.previousElementSibling; p.classList.toggle("clip"); t.textContent = p.classList.contains("clip") ? "הצג הכול" : "צמצם"; }
  else if (t.dataset && t.dataset.src) { const ch = D.chunks[t.dataset.src];
    $("#m-body").innerHTML = ch ? `<div class="src">${esc(docName(ch[0]))}${ch[1] ? `, עמ' ${ch[1]}` : ""}</div><div class="src">${esc(ch[2])}</div><div class="passage">${esc(ch[3])}</div>` : "הקטע לא נמצא";
    $("#modal").classList.add("on"); }
  else if (t.id === "m-close" || t.id === "modal") $("#modal").classList.remove("on");
});

(async () => {
  try { await loadData(); }
  catch (e) { console.error(e); status("שגיאה בטעינת הנתונים. יש לפתוח את הדף דרך שרת אינטרנט ולא כקובץ מקומי."); return; }
  status("הנתונים נטענו. טוען מודל שפה…");
  const m = location.hash.match(/^#q=(.+)/);
  if (m) $("#q").value = decodeURIComponent(m[1]);
  await loadModel();
  if (m) run();
})();
// debugging hook (console): __ask.retrieve("שאלה", "auto")
window.__ask = {D, X, cos, retrieve, renderContext, get embedder() { return embedder; }};
