"use strict";
// Voice Studio front end. Every call goes to window.pywebview.api (studio/api.py); text comes from i18n.js.

const $ = (id) => document.getElementById(id);
let api = null;
window.addEventListener("error", (e) => api && api.log_client(`${e.message} @ ${e.filename}:${e.lineno}`));
window.addEventListener("unhandledrejection", (e) => api && api.log_client(`unhandled: ${(e.reason && (e.reason.stack || e.reason.message)) || e.reason}`));
const S = { voices: [], state: null, watched: new Set(), tab: "speak" };
const PARAMS = [
  ["temperature", "Temperature", 0.8, 0.05],
  ["top_p", "Top-p", 0.98, 0.01],
  ["top_k", "Top-k", 50, 1],
  ["max_new_tokens", "Max tokens", 400, 10],
];

// ---------------------------------------------------------------- helpers
function esc(s) { return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])); }
function toast(text, isError = false) {
  const n = $("toast"); n.textContent = text; n.className = isError ? "error" : ""; n.hidden = false;
  clearTimeout(toast.timer); toast.timer = setTimeout(() => (n.hidden = true), isError ? 9000 : 3500);
}
async function call(name, ...args) {
  try { return await api[name](...args); }
  catch (e) { toast((e && e.message) || String(e), true); throw e; }
}
function el(html) { const d = document.createElement("div"); d.innerHTML = html.trim(); return d.firstElementChild; }
function tags(text) { return text.split(",").map((s) => s.trim()).filter(Boolean); }
function scoreBadge(asr) {
  if (!asr || asr.score === undefined) return "";
  const cls = asr.score >= 0.9 ? "good" : asr.score >= 0.75 ? "mid" : "bad";
  return `<span class="score ${cls}" title="${esc(t("take.heard", { text: asr.heard }))}">${esc(t("take.score", { n: Math.round(asr.score * 100) }))}</span>`;
}
async function play(path) {
  const p = $("player");
  p.src = await call("audio", path);
  p.play();
}
function confirmBox(text) {
  return new Promise((resolve) => {
    $("modalBox").innerHTML = `<div>${esc(text)}</div><div class="row end"><button id="mNo">${t("no")}</button><button class="primary" id="mYes">${t("yes")}</button></div>`;
    $("modal").hidden = false;
    $("mNo").onclick = () => { $("modal").hidden = true; resolve(false); };
    $("mYes").onclick = () => { $("modal").hidden = true; resolve(true); };
  });
}
function fillSelect(sel, items, value) {
  sel.innerHTML = items.map(([v, label]) => `<option value="${esc(v)}">${esc(label)}</option>`).join("");
  if (value !== undefined && items.some(([v]) => v === value)) sel.value = value;
}
function readParams() {
  const out = {};
  for (const [key] of PARAMS) { const v = parseFloat($("p_" + key).value); if (!isNaN(v)) out[key] = v; }
  return out;
}
function renderPresets(prefix) {
  const box = $(prefix + "Presets");
  const was = new Set([...box.querySelectorAll("input:checked")].map((i) => i.id));
  const first = !box.children.length;
  box.innerHTML = Object.entries(S.state.presets).filter(([k]) => k !== "clean")
    .map(([k, label]) => `<label><input type="checkbox" data-preset="${k}" id="${prefix}_${k}"> ${esc(label)}</label>`).join("")
    + `<label><input type="checkbox" id="${prefix}_asr"> ${esc(t("take.check"))}</label>`;
  box.querySelectorAll("input").forEach((i) => (i.checked = first ? i.id === prefix + "_asr" : was.has(i.id)));
}
function readPresets(prefix) {
  return [...document.querySelectorAll(`#${prefix}Presets input[data-preset]`)].filter((i) => i.checked).map((i) => i.dataset.preset);
}
function seedValue(id) { const v = $(id).value.trim(); return v === "" ? null : v; }

// ---------------------------------------------------------------- tabs
const TAB_REFRESH = { speak: () => refreshTakes(), voices: () => renderVoices(), create: () => refreshDrafts(),
  batch: () => refreshBatches(), models: () => { renderModels(); loadStore(); } };
document.querySelectorAll(".nav").forEach((b) => b.addEventListener("click", () => {
  S.tab = b.dataset.tab;
  document.querySelectorAll(".nav").forEach((x) => x.classList.toggle("active", x === b));
  document.querySelectorAll(".tab").forEach((n) => n.classList.toggle("hidden", n.id !== "tab-" + S.tab));
  TAB_REFRESH[S.tab]();
}));
function showTab(name) { document.querySelector(`.nav[data-tab="${name}"]`).click(); }

// ---------------------------------------------------------------- voices
async function loadVoices() {
  S.voices = await call("voices");
  const items = S.voices.map((v) => [v.id, (v.favorite ? "★ " : "") + v.name]);
  for (const id of ["speakVoice", "batchVoice"]) fillSelect($(id), items, $(id).value || undefined);
  showVoiceMeta();
}
function currentVoice() { return S.voices.find((v) => v.id === $("speakVoice").value); }
function showVoiceMeta(setLanguage = true) {
  const v = currentVoice();
  $("speakVoiceMeta").innerHTML = v ? `${(v.tags || []).map((x) => `<span class="tag">${esc(x)}</span>`).join("")} ${esc(v.description || v.notes || "")}` : esc(t("speak.emptyLibrary"));
  if (v && v.language && setLanguage) $("speakLang").value = v.language;
}
function renderVoices() {
  const q = $("voiceFilter").value.trim().toLowerCase();
  const list = S.voices.filter((v) => !q || [v.name, v.description, v.notes, ...(v.tags || [])].join(" ").toLowerCase().includes(q));
  $("voiceCount").textContent = t("voices.of", { a: list.length, b: S.voices.length });
  const grid = $("voiceGrid"); grid.innerHTML = "";
  for (const v of list) {
    const card = el(`<div class="card ${v.favorite ? "fav" : ""}">
      <div class="row"><div class="name grow">${esc(v.name)}</div><button class="star ${v.favorite ? "on" : ""}" title="${esc(t("voices.favorite"))}">★</button></div>
      <div>${(v.tags || []).map((x) => `<span class="tag">${esc(x)}</span>`).join("")}</div>
      <div class="desc">${esc(v.description || v.notes || v.reference_text || "")}</div>
      <div class="meta muted" style="font-size:11px">${esc(v.origin || "")} · ${esc(v.language || "")} · ${v.duration ?? "?"} ${t("voices.sec")}</div>
      <div class="actions">
        <button class="small" data-a="play">${t("voices.play")}</button>
        <button class="small" data-a="use">${t("voices.use")}</button>
        <button class="small" data-a="edit">${t("voices.edit")}</button>
        <button class="small ghost" data-a="folder">${t("voices.folder")}</button>
        <button class="small ghost danger" data-a="delete">${t("voices.delete")}</button>
      </div></div>`);
    card.querySelector(".star").onclick = async () => { await call("voice_update", v.id, { favorite: !v.favorite }); await loadVoices(); renderVoices(); };
    card.querySelector('[data-a="play"]').onclick = () => play(v.reference_path);
    card.querySelector('[data-a="use"]').onclick = () => { $("speakVoice").value = v.id; showVoiceMeta(); showTab("speak"); };
    card.querySelector('[data-a="edit"]').onclick = () => editVoice(v);
    card.querySelector('[data-a="folder"]').onclick = () => call("open_folder", v.reference_path);
    card.querySelector('[data-a="delete"]').onclick = async () => {
      if (await confirmBox(t("voices.confirmDelete", { name: v.name }))) { await call("voice_delete", v.id); await loadVoices(); renderVoices(); }
    };
    grid.appendChild(card);
  }
}
function editVoice(v) {
  $("modalBox").innerHTML = `<h3>${t("voices.editTitle")}</h3>
    <label>${t("f.name")} <input id="eName" value="${esc(v.name)}"></label>
    <label>${t("voices.tagsComma")} <input id="eTags" value="${esc((v.tags || []).join(", "))}"></label>
    <label>${t("f.language")} <select id="eLang"></select></label>
    <label>${t("voices.refText")} <textarea id="eRef" rows="3">${esc(v.reference_text || "")}</textarea></label>
    <label>${t("voices.description")} <textarea id="eDesc" rows="3">${esc(v.description || "")}</textarea></label>
    <label>${t("voices.notes")} <textarea id="eNotes" rows="2">${esc(v.notes || "")}</textarea></label>
    <div class="row end"><button id="eCancel">${t("cancel")}</button><button class="primary" id="eSave">${t("save")}</button></div>`;
  fillSelect($("eLang"), S.state.languages.map((l) => [l, l]), v.language || "English");
  $("modal").hidden = false;
  $("eCancel").onclick = () => ($("modal").hidden = true);
  $("eSave").onclick = async () => {
    await call("voice_update", v.id, { name: $("eName").value.trim() || v.name, tags: tags($("eTags").value), language: $("eLang").value,
      reference_text: $("eRef").value.trim(), description: $("eDesc").value.trim(), notes: $("eNotes").value.trim() });
    $("modal").hidden = true; await loadVoices(); renderVoices();
  };
}
$("voiceFilter").addEventListener("input", renderVoices);
$("speakVoice").addEventListener("change", () => { showVoiceMeta(); refreshTakes(); });
$("speakPlayRef").onclick = () => { const v = currentVoice(); if (v) play(v.reference_path); };

// ---------------------------------------------------------------- takes
function takeHtml(x, withVoice) {
  const fx = Object.keys(x.fx_paths || {}).map((k) => `<button class="small" data-play="${esc(x.fx_paths[k])}">▶ ${esc(S.state.presets[k] || k)}</button>`).join("");
  const addFx = Object.entries(S.state.presets).filter(([k]) => k !== "clean" && !(x.fx_paths || {})[k])
    .map(([k, label]) => `<option value="${k}">+ ${esc(label)}</option>`).join("");
  const meta = t("take.meta", { seed: x.seed, pos: x.batch_size > 1 ? ` #${x.batch_position + 1}` : "", dur: x.duration ?? "?",
    gen: x.gen_seconds ?? "?", batch: x.batch_size > 1 ? t("take.batchOf", { n: x.batch_size }) : "", lang: x.language, created: x.created });
  return `<div class="take ${x.starred ? "starred" : ""}" data-id="${esc(x.id)}">
    <div class="top">
      <button class="star ${x.starred ? "on" : ""}" data-star title="${esc(t("take.star"))}">★</button>
      <button class="small primary" data-play="${esc(x.path)}">▶</button>${fx}
      ${scoreBadge(x.asr)}
      <span class="grow"></span>
      ${addFx ? `<select class="small" data-fx><option value="">${esc(t("take.fx"))}</option>${addFx}</select>` : ""}
      <button class="small ghost" data-check title="${esc(t("take.check"))}">ABC</button>
      <button class="small ghost" data-folder title="${esc(t("take.folder"))}">📁</button>
      <button class="small ghost danger" data-del title="${esc(t("take.delete"))}">✕</button>
    </div>
    <div class="text">${withVoice ? `<b>${esc(x.voice_name || x.voice_id)}:</b> ` : ""}${esc(x.text)}</div>
    <div class="meta">${esc(meta)}${x.line_id ? " · " + esc(x.line_id) : ""}</div>
  </div>`;
}
function wireTakes(container, refresh) {
  container.querySelectorAll(".take").forEach((node) => {
    const id = node.dataset.id;
    node.querySelectorAll("[data-play]").forEach((b) => (b.onclick = () => play(b.dataset.play)));
    node.querySelector("[data-star]").onclick = async (e) => { await call("take_update", id, { starred: !e.target.classList.contains("on") }); refresh(); };
    node.querySelector("[data-folder]").onclick = () => call("open_folder", node.querySelector("[data-play]").dataset.play);
    node.querySelector("[data-del]").onclick = async () => { await call("take_delete", id); refresh(); };
    node.querySelector("[data-check]").onclick = async () => watch(await call("take_check", id), refresh);
    const fx = node.querySelector("[data-fx]");
    if (fx) fx.onchange = async () => { if (fx.value) { toast(t("take.processing")); await call("take_fx", id, fx.value); refresh(); } };
  });
}
async function refreshTakes() {
  const all = $("takesAll").checked;
  const list = await call("takes", all ? null : $("speakVoice").value || null, null, 120);
  const box = $("speakTakesList");
  box.innerHTML = list.length ? list.map((x) => takeHtml(x, all)).join("") : `<div class="muted">${esc(t("speak.noTakes"))}</div>`;
  wireTakes(box, refreshTakes);
}
$("takesAll").onchange = refreshTakes;
$("speakGo").onclick = async () => {
  const v = $("speakVoice").value;
  if (!S.state.engines.length) { showTab("models"); return; }
  if (!v) return toast(t("speak.needVoice"), true);
  const job = await call("generate", v, $("speakText").value, $("speakLang").value, parseInt($("speakTakes").value) || 1,
    seedValue("speakSeed"), $("speakRuntime").value, readParams(), readPresets("speak"), $("speak_asr").checked);
  watch(job, refreshTakes);
};
$("speakText").addEventListener("keydown", (e) => { if (e.key === "Enter" && e.ctrlKey) $("speakGo").click(); });

// ---------------------------------------------------------------- create: design
async function refreshDrafts() {
  const list = await call("drafts");
  const box = $("draftList");
  box.innerHTML = list.length ? "" : `<div class="muted">${esc(t("design.none"))}</div>`;
  for (const d of list) {
    const node = el(`<div class="take">
      <div class="top"><button class="small primary" data-play>▶</button>
        <span class="meta grow">seed ${d.seed}${d.batch_size > 1 ? " #" + (d.batch_position + 1) : ""} · ${d.duration} ${t("voices.sec")} · ${esc(d.language)}</span>
        <button class="small ghost danger" data-drop>✕</button></div>
      <div class="meta">${esc(d.instruct)}</div>
      <div class="row"><input class="grow" placeholder="${esc(t("design.voiceName"))}" data-name><input placeholder="${esc(t("design.tags"))}" data-tags><button class="small" data-save>${t("design.save")}</button></div>
    </div>`);
    node.querySelector("[data-play]").onclick = () => play(d.path);
    node.querySelector("[data-drop]").onclick = async () => { await call("draft_drop", d.id); refreshDrafts(); };
    node.querySelector("[data-save]").onclick = async () => {
      const name = node.querySelector("[data-name]").value.trim();
      if (!name) return toast(t("design.needName"), true);
      const v = await call("draft_save", d.id, name, tags(node.querySelector("[data-tags]").value));
      toast(t("saved.voice", { name: v.name })); await loadVoices(); refreshDrafts();
    };
    box.appendChild(node);
  }
}
$("designGo").onclick = async () => {
  const job = await call("design", $("designInstruct").value, $("designText").value, $("designLang").value,
    parseInt($("designCount").value) || 1, seedValue("designSeed"), $("designRuntime").value, readParams());
  watch(job, refreshDrafts);
};

// ---------------------------------------------------------------- create: clone
let clonePath = null;
$("cloneFile").onclick = async () => {
  const p = await call("pick_audio");
  if (!p) return;
  clonePath = p; $("clonePath").textContent = p; $("clonePath").removeAttribute("data-i18n");
  $("clonePlay").disabled = false; $("cloneTranscribe").disabled = false;
  if (!$("cloneName").value) $("cloneName").value = p.split(/[\\/]/).pop().replace(/\.[^.]+$/, "");
};
$("clonePlay").onclick = () => clonePath && play(clonePath);
$("cloneTranscribe").onclick = async () => {
  const job = await call("transcribe", clonePath, $("cloneLang").value);
  watch(job, null, (j) => { if (j.result) $("cloneText").value = j.result.heard; });
};
$("cloneGo").onclick = async () => {
  if (!clonePath) return toast(t("clone.needFile"), true);
  const v = await call("voice_from_file", $("cloneName").value, clonePath, $("cloneText").value, $("cloneLang").value,
    tags($("cloneTags").value), $("cloneConsent").checked);
  toast(t("saved.voice", { name: v.name })); await loadVoices();
};

// ---------------------------------------------------------------- batch
$("batchLoad").onclick = async () => {
  const p = await call("pick_text_file"); if (!p) return;
  $("batchText").value = await call("read_text_file", p);
  if (!$("batchName").value) $("batchName").value = p.split(/[\\/]/).pop().replace(/\.[^.]+$/, "");
};
async function previewBatch() {
  const rows = await call("batch_parse", $("batchText").value);
  const known = new Set(S.voices.flatMap((v) => [v.id.toLowerCase(), (v.name || "").toLowerCase()]));
  $("batchPreviewTable").innerHTML = `<div class="muted">${esc(t("batch.rows", { n: rows.length }))}</div><table><tr><th>${t("col.id")}</th><th>${t("col.voice")}</th><th>${t("col.text")}</th></tr>${rows.slice(0, 200).map((r) =>
    `<tr><td>${esc(r.id)}</td><td>${r.voice ? (known.has(r.voice.toLowerCase()) ? esc(r.voice) : `<span style="color:var(--bad)">${esc(r.voice)}?</span>`) : `<span class="muted">${esc(t("batch.default"))}</span>`}</td><td>${esc(r.text)}</td></tr>`).join("")}</table>`;
  return rows;
}
$("batchPreview").onclick = previewBatch;
$("batchGo").onclick = async () => {
  const rows = await previewBatch();
  if (!rows.length) return toast(t("batch.noRows"), true);
  const job = await call("batch_run", $("batchName").value.trim(), rows, $("batchVoice").value, $("batchLang").value,
    parseInt($("batchTakes").value) || 1, seedValue("batchSeed"), $("batchRuntime").value, readParams(), readPresets("batch"), $("batch_asr").checked);
  watch(job, refreshBatches);
};
async function refreshBatches() {
  const list = await call("batches");
  const keep = $("batchPick").value;
  fillSelect($("batchPick"), list.map((b) => [b.name, `${b.name} (${b.takes})`]), keep || (list[0] && list[0].name));
  await renderBatchLines();
}
async function renderBatchLines() {
  const name = $("batchPick").value; const box = $("batchLines");
  if (!name) { box.innerHTML = `<div class="muted">${esc(t("batch.none"))}</div>`; return; }
  const takes = await call("takes", null, name, 100000);
  const groups = {};
  for (const x of takes) (groups[x.line_id || x.id] ||= []).push(x);
  box.innerHTML = Object.keys(groups).sort().map((id) => `<div class="line-group"><div class="head">${esc(id)} — ${esc(t("batch.takesCount", { n: groups[id].length }))}</div>${groups[id].map((x) => takeHtml(x, true)).join("")}</div>`).join("");
  wireTakes(box, renderBatchLines);
}
$("batchPick").onchange = renderBatchLines;
$("batchExport").onclick = async () => {
  const name = $("batchPick").value; if (!name) return;
  const folder = await call("pick_folder"); if (!folder) return;
  const r = await call("batch_export", name, folder, $("batchVariant").value);
  toast(t("batch.exported", { n: r.exported, folder: r.folder }) + (r.missing.length ? "\n" + t("batch.missing", { list: r.missing.join(", ") }) : ""));
};
function fillVariants() {
  fillSelect($("batchVariant"), [["dry", t("batch.dry")], ...Object.entries(S.state.presets)], $("batchVariant").value || "dry");
}

// ---------------------------------------------------------------- models (packs + engines)
const gb = (bytes) => (bytes ? (bytes / 1e9).toFixed(1) : "?");
function renderModels() {
  $("modelHints").innerHTML = (S.state.missing || []).map((h) => `<div class="hintline">${esc(t("hint." + h))}</div>`).join("");
  const list = $("packList");
  list.innerHTML = S.state.packs.length ? "" : `<div class="muted">${esc(S.state.packs_dir)}</div>`;
  for (const p of S.state.packs) {
    const extra = p.kind === "runtime" ? `${esc(p.device || "")} · ${esc(p.requires || "")}`
      : `${esc(p.license || "")} · ${esc((p.runtimes || []).join(", "))}`;
    const node = el(`<div class="take pack"><div class="top">
        <span class="kind">${esc(t(p.kind === "runtime" ? "models.runtime" : "models.model"))}</span>
        <b class="grow">${esc(p.name || p.id)}</b>
        <span class="${p.ok ? "muted" : "bad"}">${p.ok ? esc(t("models.ok")) : esc(p.problem || "")}</span>
        <span class="muted">${esc(t("models.size", { n: gb(p.size_bytes) }))}</span>
        <button class="small ghost" data-folder>📁</button>
        <button class="small ghost danger" data-remove>${esc(t("models.remove"))}</button></div>
      <div class="meta">${esc(p.id)} · ${esc(p.version || "")} · ${extra}</div></div>`);
    node.querySelector("[data-folder]").onclick = () => call("open_folder", p.path + "/pack.json");
    node.querySelector("[data-remove]").onclick = async () => {
      if (await confirmBox(t("models.confirmRemove", { name: p.name || p.id }))) { S.state = await call("packs_remove", p.id); applyState(); }
    };
    list.appendChild(node);
  }
  const box = $("engineList");
  box.innerHTML = S.state.engines.length ? "" : `<div class="muted">${esc(t("models.noEngines"))}</div>`;
  for (const r of S.state.engines) {
    const caps = [r.can_clone && t("models.canClone"), r.can_design && t("models.canDesign"), t("models.batch", { n: r.batch_size })].filter(Boolean).join(" · ");
    const node = el(`<div class="engine"><div class="row"><b class="grow">${esc(r.label)}</b>
      <span class="muted">${esc(caps)}</span>
      <button class="small" data-check>${t("models.check")}</button>
      <button class="small" data-default>${S.state.default_engine === r.id ? t("models.isDefault") : t("models.makeDefault")}</button></div><pre data-out></pre></div>`);
    node.querySelector("[data-check]").onclick = async () => {
      watch(await call("engine_info", r.id), null, (j) => { node.querySelector("[data-out]").textContent = j.error || JSON.stringify(j.result, null, 2); });
    };
    node.querySelector("[data-default]").onclick = async () => { await call("set_default_engine", r.id); S.state.default_engine = r.id; fillRuntimes(); renderModels(); };
    box.appendChild(node);
  }
  $("dataRoot").textContent = S.state.data_root;
  $("appVersion").textContent = S.state.version;
}
function fillRuntimes() {
  document.querySelectorAll(".runtimeSelect").forEach((s) => fillSelect(s, S.state.engines.map((r) => [r.id, r.label]), s.value || S.state.default_engine));
  $("noEngine").hidden = S.state.engines.length > 0;
  for (const p of ["speak", "batch"]) { const c = $(p + "_asr"); if (c) { c.disabled = !S.state.asr; if (!S.state.asr) c.checked = false; } }
}
function applyState() {
  $("libraryPath").textContent = S.state.data_root;
  fillRuntimes();
  if (S.tab === "models") renderModels();
}
// ---------------------------------------------------------------- self-update
function renderUpdate(u) {
  S.update = u;
  const v = (u.info && u.info.latest) || "";
  const text = {
    ready: t("update.ready", { v }), downloading: t("update.downloading", { v, p: u.progress || "" }),
    available: u.self_update ? t("update.available", { v }) : t("update.available", { v }) + " " + t("update.portable"),
  }[u.state];
  $("updateBar").hidden = !text;
  if (text) {
    $("updateText").textContent = text;
    $("updateNow").hidden = u.state !== "ready" && u.self_update;
    $("updateNow").textContent = u.state === "ready" ? t("update.now") : t("update.page");
  }
  $("autoUpdate").checked = !!u.auto;
  // the bar above says what is available; here only the state of the check itself
  $("updateState").textContent = {
    checking: t("update.checking"), none: t("update.none", { v: u.version }), error: t("update.error", { e: u.error || "" }),
    ready: t("update.readyShort", { v }), downloading: t("update.downloading", { v, p: u.progress || "" }),
    available: t("update.available", { v }),
  }[u.state] || "";
}
async function pollUpdate() {
  try { renderUpdate(await api.update_status()); } catch (e) { return; }
  if (["checking", "downloading"].includes(S.update.state)) setTimeout(pollUpdate, 1000);
}
$("updateNow").onclick = () => (S.update && S.update.state === "ready" ? call("update_install") : call("update_open_page"));
$("updateNotes").onclick = () => call("update_open_page");
$("updateCheck").onclick = async () => { renderUpdate(await call("update_check", true)); pollUpdate(); };
$("autoUpdate").onchange = async () => renderUpdate(await call("set_auto_update", $("autoUpdate").checked));

// ---------------------------------------------------------------- download store
async function loadStore() {
  $("storeInfo").textContent = "…";
  try { S.store = await call("catalog"); } catch (e) { return; }
  renderStore();
}
function renderStore() {
  const st = S.store; if (!st) return;
  const gpu = (st.gpus || []).filter((n) => !/Microsoft Basic/i.test(n)).join(", ") || "—";
  $("storeInfo").textContent = t("store.info", { gpu, free: gb(st.free_bytes), dir: st.packs_dir })
    + (st.source === "bundled" ? "\n" + t("store.offline", { reason: st.offline_reason || "" }) : "");
  const list = $("storeList"); list.innerHTML = "";
  for (const x of st.items) {
    const desc = (x.description || {})[LANG] || (x.description || {}).en || "";
    const badge = x.state === "installed" ? `<span class="muted">✓ ${esc(t("store.installed"))}</span>`
      : `<button class="small ${x.recommended ? "primary" : ""}" data-get>${esc(t(x.state === "update" ? "store.update" : "store.download"))}</button>`;
    const node = el(`<div class="take pack"><div class="top">
        <span class="kind">${esc(t(x.kind === "runtime" ? "models.runtime" : "models.model"))}</span>
        <b class="grow">${esc(x.name)}</b>
        ${x.recommended ? `<span class="score good">${esc(t("store.recommended"))}</span>` : x.optional ? `<span class="muted">${esc(t("store.optional"))}</span>` : ""}
        ${badge}</div>
      <div class="meta">${esc(desc)}</div>
      <div class="meta">${esc(t("store.unpacked", { size: gb(x.size_bytes), unpacked: gb(x.unpacked_bytes) }))} · ${esc(x.license || "")} · ${esc(x.version)}</div></div>`);
    const get = node.querySelector("[data-get]");
    if (get) get.onclick = () => startDownload([x.id]);
    list.appendChild(node);
  }
  const wanted = st.items.filter((x) => x.recommended && x.state !== "installed");
  $("storeRecommended").hidden = !wanted.length;  // nothing to get: say so instead of a dead button
  $("storeRecommended").title = wanted.map((x) => x.name).join(", ");
  $("storeAllDone").hidden = !!wanted.length;
  $("storeAllDone").textContent = "✓ " + t("store.none");
}
async function startDownload(ids) {
  const job = await call("packs_download", ids);
  watch(job, null, async () => { S.state = await call("state"); applyState(); renderModels(); loadStore(); });
}
$("storeRecommended").onclick = () => { if (S.store) startDownload(S.store.items.filter((x) => x.recommended && x.state !== "installed").map((x) => x.id)); };
$("storeRefresh").onclick = async () => { S.state = await call("packs_rescan"); applyState(); renderModels(); loadStore(); };
$("packsDownload").onclick = () => call("packs_download_page");
$("packsFolder").onclick = () => call("packs_open_folder");

$("packsInstall").onclick = async () => {
  const job = await call("packs_install_zip");
  watch(job, null, async (j) => {
    S.state = await call("state"); applyState(); renderModels();
    if (j.result) toast(t("models.installed", { list: j.result.installed.map((x) => x.name || x.id).join(", ") }));
  });
};
$("dataRootChange").onclick = async () => { const s = await call("set_data_root"); if (s) { S.state = s; applyState(); await loadVoices(); renderModels(); } };
$("openLogs").onclick = () => call("open_folder", S.state.logs + "/app.log");
$("aboutGithub").onclick = () => call("open_link", "github");
$("aboutDiscord").onclick = () => call("open_link", "discord");
$("makerLink").onclick = () => call("open_link", "discord");
$("noEngineGo").onclick = () => showTab("models");

// ---------------------------------------------------------------- jobs
const handlers = {};
function watch(job, refresh, onDone) {
  if (!job) return;
  S.watched.add(job.id);
  handlers[job.id] = { refresh, onDone };
  toast(t("jobs.added", { title: job.title }));
}
async function pollJobs() {
  try {
    const jobs = await api.jobs();
    const running = jobs.find((j) => j.state === "running");
    const queued = jobs.filter((j) => j.state === "queued").length;
    $("jobNow").innerHTML = running ? `<span class="running">● ${esc(running.title)}</span> <span class="muted">${esc(running.progress)}</span>` : esc(t("jobs.idle"));
    $("jobQueue").textContent = queued ? t("jobs.queued", { n: queued }) : "";
    $("jobCancel").hidden = !running;
    $("jobCancel").onclick = () => running && api.cancel(running.id);
    for (const j of jobs) {
      if (!S.watched.has(j.id)) continue;
      const h = handlers[j.id] || {};
      if (j.state === "running" && h.refresh && j.progress !== h.last) { h.last = j.progress; h.refresh(); }
      if (["done", "error", "cancelled"].includes(j.state)) {
        S.watched.delete(j.id);
        if (j.state === "error") toast(`${j.title}\n${j.error}`, true);
        else if (j.state === "done") toast(t("jobs.done", { title: j.title }));
        if (h.onDone) h.onDone(j);
        if (h.refresh) h.refresh();
        delete handlers[j.id];
      }
    }
  } catch (e) { /* window closing */ }
  setTimeout(pollJobs, 800);
}

// ---------------------------------------------------------------- language
function renderLanguage() {
  LANG = S.state.ui_language || "en";
  applyI18n();
  fillSelect($("uiLang"), Object.entries(S.state.ui_languages), LANG);
  renderPresets("speak"); renderPresets("batch"); fillVariants(); fillRuntimes();
  showVoiceMeta(false);
  TAB_REFRESH[S.tab]();
}
$("uiLang").onchange = async () => { S.state = await call("set_ui_language", $("uiLang").value); renderLanguage(); };

// ---------------------------------------------------------------- start
window.addEventListener("pywebviewready", async () => {
  api = window.pywebview.api;
  S.state = await call("state");
  $("libraryPath").onclick = () => call("open_folder", S.state.data_root + "/library");
  const langs = S.state.languages.map((l) => [l, l]);
  for (const id of ["speakLang", "designLang", "cloneLang", "batchLang"]) fillSelect($(id), langs, "English");
  $("speakParams").innerHTML = PARAMS.map(([k, label, v, step]) => `<label>${label}<input type="number" id="p_${k}" value="${v}" step="${step}"></label>`).join("");
  await loadVoices();
  renderLanguage();
  applyState();
  if (!S.state.engines.length) showTab("models");
  renderUpdate(await call("update_check", false));  // in the background; the bar appears if there is news
  pollUpdate();
  pollJobs();
});
