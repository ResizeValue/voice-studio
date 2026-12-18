"use strict";
// Voice Studio front end. Every call goes to window.pywebview.api (studio/api.py); text comes from i18n.js.

const $ = (id) => document.getElementById(id);
let api = null;
window.addEventListener("error", (e) => api && api.log_client(`${e.message} @ ${e.filename}:${e.lineno}`));
window.addEventListener("unhandledrejection", (e) => api && api.log_client(`unhandled: ${(e.reason && (e.reason.stack || e.reason.message)) || e.reason}`));
const S = { voices: [], state: null, watched: new Set(), tab: "speak" };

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
// ---- engines describe themselves (studio/packs.py): languages, params, built-in voices
function engineOf(id) { return (S.state.engines || []).find((e) => e.id === id); }
function builtinOnly(e) { return !!(e && e.can_speak && !e.can_clone); }
function paramLabel(p) { return (p.label && (p.label[LANG] || p.label.en)) || p.key; }
function voiceItemsFor(e) {
  if (builtinOnly(e)) {
    return (e.voices || []).map((v) => ["builtin:" + v.id, [v.name || v.id, v.language, v.gender].filter(Boolean).join(" · ")]);
  }
  return S.voices.map((v) => [v.id, (v.favorite ? "★ " : "") + v.name]);
}
const GRADE = (g) => (g ? "ABCDF".indexOf(g[0]) * 3 + (g.includes("+") ? 0 : g.includes("-") ? 2 : 1) : 99);
function fillBuiltinVoices(sel, e) {  // grouped by language, best graded first; keeps the choice if it still exists
  const keep = sel.value;
  const names = Object.fromEntries((e.languages || []).map((l) => [l.code, l.name]));
  const groups = {};
  for (const v of e.voices || []) (groups[v.language] ||= []).push(v);
  sel.innerHTML = Object.keys(groups).map((lang) => `<optgroup label="${esc(names[lang] || lang)}">${groups[lang]
    .sort((a, b) => GRADE(a.grade) - GRADE(b.grade) || a.name.localeCompare(b.name))
    .map((v) => `<option value="builtin:${esc(v.id)}">${esc(v.name)} · ${esc(v.gender || "")}${v.grade ? " · " + esc(v.grade) : ""}</option>`).join("")}</optgroup>`).join("");
  if ([...sel.options].some((o) => o.value === keep)) sel.value = keep;
}
function langItemsFor(e) {
  return e && e.languages && e.languages.length ? e.languages.map((l) => [l.code, l.name]) : S.state.languages.map((l) => [l, l]);
}
function renderParams(e) {
  $("speakParams").innerHTML = ((e && e.params) || []).map((p) => p.type === "bool"
    ? `<label class="inline"><input type="checkbox" data-key="${esc(p.key)}" ${p.default ? "checked" : ""}> ${esc(paramLabel(p))}</label>`
    : `<label>${esc(paramLabel(p))}<input type="number" data-key="${esc(p.key)}" value="${p.default}" step="${p.step || 0.01}"${p.min !== undefined ? ` min="${p.min}"` : ""}${p.max !== undefined ? ` max="${p.max}"` : ""}></label>`).join("");
}
function syncEngine(prefix) {  // the engine picker of a tab drives its voices, languages and (Speak) knobs
  const e = engineOf($(prefix + "Runtime").value);
  const voice = $(prefix + "Voice");
  if (voice && builtinOnly(e)) fillBuiltinVoices(voice, e);
  else if (voice) fillSelect(voice, voiceItemsFor(e), voice.value || undefined);
  fillSelect($(prefix + "Lang"), langItemsFor(e), $(prefix + "Lang").value || undefined);
  if (prefix === "speak") {
    renderParams(e);
    // Qwen's sampling knobs are for experts; Kokoro's speed and Chatterbox's emotion are the point
    $("speakParams").closest("details").open = !!e && e.engine !== "qwen";
    $("speakPlayRef").hidden = builtinOnly(e);
    $("speakAccentWrap").hidden = !(e && e.accent_free && !builtinOnly(e));
    showVoiceMeta();
  }
}
function readParams(engineId) {
  const out = {};
  if (!engineId || engineId === $("speakRuntime").value) {
    document.querySelectorAll("#speakParams [data-key]").forEach((i) => {
      if (i.type === "checkbox") out[i.dataset.key] = i.checked;
      else { const v = parseFloat(i.value); if (!isNaN(v)) out[i.dataset.key] = v; }
    });
    const e = engineOf($("speakRuntime").value);  // "accent-free" = the engine's own params for it (studio/packs.py)
    if (e && e.accent_free && !$("speakAccentWrap").hidden && $("speakAccentFree").checked) Object.assign(out, e.accent_free);
    return out;
  }
  for (const p of (engineOf(engineId) || {}).params || []) out[p.key] = p.default;  // another engine: its defaults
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
  studio: () => refreshStudio(), batch: () => refreshBatches(), models: () => { renderModels(); loadStore(); } };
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
  if (S.state) { syncEngine("speak"); syncEngine("batch"); }
}
function currentVoice() { return S.voices.find((v) => v.id === $("speakVoice").value); }
function showVoiceMeta(setLanguage = true) {
  const key = $("speakVoice").value || "";
  if (key.startsWith("builtin:")) {
    const e = engineOf($("speakRuntime").value);
    const b = ((e && e.voices) || []).find((x) => "builtin:" + x.id === key);
    $("speakVoiceMeta").innerHTML = b ? [b.language, b.gender, b.grade && "grade " + b.grade].filter(Boolean).map((x) => `<span class="tag">${esc(x)}</span>`).join("") : "";
    if (b && setLanguage && [...$("speakLang").options].some((o) => o.value === b.language)) $("speakLang").value = b.language;
    return;
  }
  const v = currentVoice();
  $("speakVoiceMeta").innerHTML = v ? `${(v.tags || []).map((x) => `<span class="tag">${esc(x)}</span>`).join("")} ${esc(v.description || v.notes || "")}` : esc(t("speak.emptyLibrary"));
  if (v && v.language && setLanguage && [...$("speakLang").options].some((o) => o.value === v.language)) $("speakLang").value = v.language;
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
$("speakRuntime").addEventListener("change", () => { syncEngine("speak"); refreshTakes(); });
$("batchRuntime").addEventListener("change", () => syncEngine("batch"));
$("designRuntime").addEventListener("change", () => syncEngine("design"));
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
    const node = el(`<div class="take${r.id === FX.rec ? " selected" : ""}" data-rec="${esc(r.id)}">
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
    parseInt($("designCount").value) || 1, seedValue("designSeed"), $("designRuntime").value, readParams($("designRuntime").value));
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

// ---------------------------------------------------------------- studio: microphone, recordings
const REC = { timer: null, mode: null, reading: { lang: "en", index: 0 }, texts: null, checkLeft: 0 };
const READ_LANGS = [["en", "English"], ["uk", "Українська"], ["ru", "Русский"]];
function meter(level) {
  const db = level.peak_db ?? -120, fill = $("recMeter");
  fill.style.width = Math.max(0, Math.min(100, ((db + 60) / 60) * 100)) + "%";
  fill.className = db > -3 ? "bad" : db > -12 ? "warn" : "";
}
function verdictHtml(a) {
  if (!a || !a.verdicts) return "";
  const cls = (v) => (v === "good" ? "good" : ["no_signal", "clipping"].includes(v) ? "bad" : "mid");
  const stats = a.speech_db !== undefined ? `<span class="meta">${esc(t("rec.stats", { speech: a.speech_db, noise: a.noise_db, snr: a.snr_db }))}</span>` : "";
  return `<div class="verdicts">${a.verdicts.map((v) => `<span class="score ${cls(v)}">${esc(t("rec.v." + v))}</span>`).join("")} ${stats}</div>`;
}
function showReading() {
  const list = (REC.texts && REC.texts.texts[REC.reading.lang]) || [];
  $("recReading").textContent = list.length ? list[REC.reading.index % list.length] : "";
  $("recReading").classList.toggle("off", !$("recUseReading").checked);
}
async function refreshStudio() {
  if (!REC.texts) {
    REC.texts = await call("reading_texts");
    fillSelect($("recReadLang"), READ_LANGS, LANG === "uk" ? "uk" : "en");
    REC.reading.lang = $("recReadLang").value;
  }
  if (!REC.mode) {
    const devices = await call("rec_devices");
    const was = $("recDevice").value;
    fillSelect($("recDevice"), devices.map((d) => [String(d.id), d.name]), was || undefined);
  }
  fillSelect($("recAsrLang"), [["Auto", t("studio.auto")], ["English", "English"], ["Ukrainian", "Українська"], ["Russian", "Русский"]],
    $("recAsrLang").value || "Auto");
  $("recNoCleaner").hidden = !!S.state.enhance;
  showReading();
  const items = await call("recordings");
  renderRecordings(items);
  await renderFx(items);
}
function renderRecordings(items) {
  const box = $("recList");
  box.innerHTML = items.length ? "" : `<p class="hint">${esc(t("studio.empty"))}</p>`;
  for (const r of items) {
    const a = r.analysis || {}, c = r.clean;
    const origin = t(r.origin === "file" ? "studio.fromFile" : "studio.fromMic");
    const node = el(`<div class="take${r.id === FX.rec ? " selected" : ""}" data-rec="${esc(r.id)}">
      <div class="top"><b class="grow">${esc(r.name)}</b>
        <span class="meta">${a.duration ?? "?"} ${t("voices.sec")} · ${esc(origin)} · ${esc(r.created)}</span>
        <button class="small ghost danger" data-del>✕</button></div>
      ${verdictHtml(a)}
      <div class="row bar"><button class="small" data-play>${esc(t("studio.original"))}</button>
        ${r.clean_path ? `<button class="small primary" data-play-clean>${esc(t("studio.cleaned"))}</button>` : ""}
        <button class="small" data-clean>${esc(t("studio.clean"))}</button>
        ${c ? `<span class="meta">${esc(t("studio.cleanDone", { how: fxPresetName(c.preset) }))}${c.after && c.after.lufs !== undefined ? ` · ${c.after.lufs} LUFS` : ""}</span>` : ""}</div>
      <textarea rows="2" data-text placeholder="${esc(t("studio.textPh"))}">${esc(r.text || "")}</textarea>
      <div class="row bar">
        <button class="small" data-asr ${S.state.asr ? "" : "disabled"}>${esc(t("studio.transcribe"))}</button>
        <button class="small" data-voice>${esc(t("studio.makeVoice"))}</button>
        <button class="small" data-revoice>${esc(t("studio.revoice"))}</button>
        <span class="grow"></span>
        <button class="small ghost" data-folder>${esc(t("studio.folder"))}</button></div>
    </div>`);
    node.querySelector("[data-play]").onclick = () => play(r.path);
    const pc = node.querySelector("[data-play-clean]"); if (pc) pc.onclick = () => play(r.clean_path);
    node.querySelector("[data-del]").onclick = async () => {
      if (await confirmBox(t("studio.confirmDelete", { name: r.name }))) { await call("recording_delete", r.id); refreshStudio(); }
    };
    node.querySelector("[data-clean]").onclick = () => { fxSelect(r.id); fxApply(); };
    node.addEventListener("click", (e) => { if (!e.target.closest("button, textarea, input, select")) fxSelect(r.id); });
    const text = node.querySelector("[data-text]");
    text.onchange = () => call("recording_update", r.id, { text: text.value });
    node.querySelector("[data-asr]").onclick = async () => {
      watch(await call("recording_transcribe", r.id, $("recAsrLang").value), null, () => refreshStudio());
    };
    node.querySelector("[data-folder]").onclick = () => call("open_folder", r.folder);
    node.querySelector("[data-voice]").onclick = () => {
      if (!text.value.trim()) toast(t("studio.needText"), true);
      else if ((a.duration || 0) > 25) toast(t("studio.longForClone", { n: Math.round(a.duration) }));
      clonePath = r.clean_path || r.path;
      $("clonePath").textContent = clonePath; $("clonePath").removeAttribute("data-i18n");
      $("clonePlay").disabled = false; $("cloneTranscribe").disabled = false;
      $("cloneName").value = r.name; $("cloneText").value = text.value;
      const lang = (REC.texts && REC.texts.voice_language[r.language]) || "English";
      if ([...$("cloneLang").options].some((o) => o.value === lang)) $("cloneLang").value = lang;
      showTab("create");
    };
    node.querySelector("[data-revoice]").onclick = () => {
      if (!text.value.trim()) return toast(t("studio.needText"), true);
      showTab("speak");
      $("speakText").value = text.value;
      if (!$("speakAccentWrap").hidden) $("speakAccentFree").checked = true;
      toast(t("studio.revoiceHint"));
    };
    box.appendChild(node);
  }
}
// ---- the voice chain (studio/voicefx.py describes the stages; labels are fx.<stage>.* in i18n.js)
const FX = { spec: null, chain: null, preset: "", rec: "", items: [], curveTimer: null, saveTimer: null };
function fxPresetName(id) { return t("fx.preset." + (id || "custom")); }
function fxUnit(unit) { const k = "unit." + unit, v = t(k); return v === k ? unit : v; }
function fxFormat(p, v) {
  const n = Number(v), digits = p.step && p.step < 1 ? 1 : 0;
  if (p.unit === ":1") return `${n.toFixed(digits)}:1`;
  return `${n > 0 && /gain/.test(p.id) ? "+" : ""}${n.toFixed(digits)} ${fxUnit(p.unit)}`;
}
async function renderFx(items) {
  if (!FX.spec) {
    FX.spec = await call("fx_spec");
    FX.chain = FX.spec.chain; FX.preset = FX.spec.preset;
  }
  FX.items = items;
  if (!items.some((r) => r.id === FX.rec)) FX.rec = items.length ? items[0].id : "";
  fillSelect($("fxRec"), items.map((r) => [r.id, r.name]), FX.rec);
  const presets = Object.keys(FX.spec.presets).map((id) => [id, fxPresetName(id)]);
  if (FX.preset === "custom" || !FX.spec.presets[FX.preset]) presets.push(["custom", fxPresetName("custom")]);
  fillSelect($("fxPreset"), presets, FX.preset);
  renderFxChain();
  fxMeters();
  fxCurve();
  const has = !!FX.rec, rec = items.find((r) => r.id === FX.rec);
  $("fxApply").disabled = !has; $("fxPlayRaw").disabled = !has; $("fxExport").disabled = !has;
  $("fxPlayClean").disabled = !(rec && rec.clean_path); $("fxAB").disabled = !(rec && rec.clean_path);
}
function renderFxChain() {
  const box = $("fxChain");
  box.innerHTML = "";
  FX.spec.stages.forEach((stage, index) => {
    const s = FX.chain[stage.id];
    const missing = (stage.id === "denoise" && !S.state.enhance) || (stage.id === "restore" && !S.state.restore);
    const node = el(`<div class="fx${s.on && !missing ? "" : " off"}">
      <label class="inline fxhead"><input type="checkbox" ${s.on && !missing ? "checked" : ""} ${missing ? "disabled" : ""}>
        <span class="fxnum">${index + 1}</span><b>${esc(t(`fx.${stage.id}.name`))}</b></label>
      <div class="hint">${esc(t(missing ? (stage.id === "restore" ? "fx.restore.missing" : "studio.noCleaner") : `fx.${stage.id}.hint`))}</div>
    </div>`);
    node.querySelector("input[type=checkbox]").onchange = (e) => { s.on = e.target.checked; node.classList.toggle("off", !s.on); fxChanged(); };
    for (const p of stage.params) {
      const label = t(`fx.${stage.id}.${p.id}`);
      if (p.options) {
        const row = el(`<label class="fxparam"><span>${esc(label)}</span><select class="small"></select></label>`);
        const sel = row.querySelector("select");
        fillSelect(sel, p.options.map((o) => [String(o), t(`fx.${stage.id}.${p.id}.${o}`) !== `fx.${stage.id}.${p.id}.${o}` ? t(`fx.${stage.id}.${p.id}.${o}`) : `${o} ${fxUnit(p.unit)}`]), String(s[p.id]));
        sel.onchange = () => { s[p.id] = Number(sel.value); fxChanged(); };
        node.appendChild(row);
      } else {
        const row = el(`<div class="fxparam"><span>${esc(label)}</span>
          <input type="range" min="${p.min}" max="${p.max}" step="${p.step}" value="${s[p.id]}"><output></output></div>`);
        const range = row.querySelector("input"), out = row.querySelector("output");
        const show = () => (out.textContent = stage.id === "denoise" && Number(range.value) >= 100 ? t("fx.denoise.all") : fxFormat(p, range.value));
        show();
        range.oninput = () => { s[p.id] = Number(range.value); show(); fxChanged(true); };
        range.ondblclick = () => { range.value = p.default; s[p.id] = p.default; show(); fxChanged(); };
        node.appendChild(row);
      }
    }
    box.appendChild(node);
  });
}
function fxChanged(dragging) {
  if (FX.preset !== "custom") {
    FX.preset = "custom";
    if (![...$("fxPreset").options].some((o) => o.value === "custom")) $("fxPreset").appendChild(el(`<option value="custom">${esc(fxPresetName("custom"))}</option>`));
    $("fxPreset").value = "custom";
  }
  clearTimeout(FX.curveTimer); FX.curveTimer = setTimeout(fxCurve, dragging ? 40 : 0);
  clearTimeout(FX.saveTimer); FX.saveTimer = setTimeout(() => api.fx_remember(FX.chain, FX.preset), 600);
}
function fxSelect(id) {
  FX.rec = id; $("fxRec").value = id;
  document.querySelectorAll("#recList .take").forEach((n) => n.classList.toggle("selected", n.dataset.rec === id));
  const rec = FX.items.find((r) => r.id === id);
  $("fxPlayClean").disabled = !(rec && rec.clean_path); $("fxAB").disabled = !(rec && rec.clean_path);
  fxMeters(); fxCurve();
}
function fxMeters() {
  const rec = FX.items.find((r) => r.id === FX.rec), c = rec && rec.clean;
  const before = (c && c.before) || {}, after = (c && c.after) || {};
  const row = (key, unit) => `<tr><th>${esc(t("fx.m." + key))}</th><td>${before[key] ?? "—"}${before[key] !== undefined ? " " + unit : ""}</td>
    <td class="after">${after[key] ?? "—"}${after[key] !== undefined ? " " + unit : ""}</td></tr>`;
  $("fxMeters").innerHTML = `<table><tr><th></th><th>${esc(t("fx.before"))}</th><th>${esc(t("fx.after"))}</th></tr>
    ${row("lufs", "LUFS")}${row("true_peak", "dBTP")}${row("speech_db", "dB")}${row("noise_db", "dB")}</table>
    ${c && c.report && c.report.clicks !== undefined ? `<p class="fxreport">${esc(t("fx.report", { clicks: c.report.clicks, pauses: Math.round((c.report.pause_share || 0) * 100) }))}</p>` : ""}
    <p class="hint">${esc(t(c && c.after ? "fx.metersHint" : "fx.metersEmpty"))}</p>`;
}
async function fxCurve() {
  const data = await api.fx_curve(FX.chain, FX.rec || ""), cv = $("fxCurve"), g = cv.getContext("2d");
  const w = (cv.width = cv.clientWidth * devicePixelRatio || 900), h = (cv.height = cv.clientHeight * devicePixelRatio || 170);
  const top = 12, bottom = -24, x = (f) => (Math.log10(f / 20) / 3) * w, y = (db) => ((top - db) / (top - bottom)) * h;
  g.clearRect(0, 0, w, h);
  g.font = `${11 * devicePixelRatio}px Segoe UI`; g.lineWidth = devicePixelRatio;
  for (const f of [50, 100, 200, 500, 1000, 2000, 5000, 10000]) {
    g.strokeStyle = "#232931"; g.beginPath(); g.moveTo(x(f), 0); g.lineTo(x(f), h); g.stroke();
    g.fillStyle = "#6e7681"; g.fillText(f >= 1000 ? `${f / 1000}k` : String(f), x(f) + 3, h - 4);
  }
  for (const db of [12, 6, 0, -6, -12, -18]) {
    g.strokeStyle = db === 0 ? "#3a434e" : "#1f252c"; g.beginPath(); g.moveTo(0, y(db)); g.lineTo(w, y(db)); g.stroke();
    g.fillStyle = "#6e7681"; g.fillText(`${db > 0 ? "+" : ""}${db}`, 4, y(db) - 3);
  }
  g.beginPath();
  data.freqs.forEach((f, i) => (i ? g.lineTo(x(f), y(data.db[i])) : g.moveTo(x(f), y(data.db[i]))));
  g.lineTo(w, h); g.lineTo(0, h); g.closePath();
  g.fillStyle = "rgba(240,138,36,.12)"; g.fill();
  g.beginPath();
  data.freqs.forEach((f, i) => (i ? g.lineTo(x(f), y(data.db[i])) : g.moveTo(x(f), y(data.db[i]))));
  g.strokeStyle = "#f08a24"; g.lineWidth = 2 * devicePixelRatio; g.stroke();
}
async function fxPlay(which, from) {  // from: true = where the player is now, a number = that second
  const rec = FX.items.find((r) => r.id === FX.rec); if (!rec) return;
  const path = which === "clean" ? rec.clean_path : rec.path; if (!path) return;
  const p = $("player"), at = typeof from === "number" ? from : from && !p.paused ? p.currentTime : 0;
  p.src = await call("audio", path);
  p.dataset.fx = which;
  p.onloadedmetadata = () => { p.currentTime = Math.min(at, p.duration || at); p.onloadedmetadata = null; };
  p.play();
}
async function fxApply() {
  if (!FX.rec) return;
  clearTimeout(FX.saveTimer);
  const player = $("player"), at = player.paused ? 0 : player.currentTime;
  watch(await call("recording_clean", FX.rec, FX.chain, FX.preset), null, async (job) => {
    await refreshStudio();
    if (job.state === "done") await fxPlay("clean", at);
  });
}
$("fxRec").onchange = () => fxSelect($("fxRec").value);
$("fxPreset").onchange = () => {
  const id = $("fxPreset").value;
  if (!FX.spec.presets[id]) return;
  FX.preset = id; FX.chain = JSON.parse(JSON.stringify(FX.spec.presets[id]));
  renderFxChain(); fxCurve(); api.fx_remember(FX.chain, FX.preset);
};
$("fxReset").onclick = () => { $("fxPreset").value = FX.spec.default_preset; $("fxPreset").onchange(); };
$("fxApply").onclick = fxApply;
$("fxPlayRaw").onclick = () => fxPlay("raw", true);
$("fxPlayClean").onclick = () => fxPlay("clean", true);
$("fxStop").onclick = () => $("player").pause();
$("fxAB").onclick = () => fxPlay($("player").dataset.fx === "clean" ? "raw" : "clean", true);
$("fxExport").onclick = async () => { const saved = await call("recording_export", FX.rec); if (saved) toast(t("fx.exported", { path: saved })); };
window.addEventListener("resize", () => FX.spec && S.tab === "studio" && fxCurve());

function stopPolling() { clearInterval(REC.timer); REC.timer = null; }
function startPolling(onTick) {
  stopPolling();
  REC.timer = setInterval(async () => {
    const level = await api.rec_level();
    meter(level);
    onTick(level);
  }, 100);
}
function setRecButtons() {
  $("recGo").textContent = t(REC.mode === "record" ? "studio.stop" : "studio.record");
  $("recGo").classList.toggle("recording", REC.mode === "record");
  $("recGo").disabled = REC.mode === "check";
  $("recCheck").disabled = !!REC.mode;
  $("recDevice").disabled = !!REC.mode;
}
$("recReadLang").onchange = () => { REC.reading = { lang: $("recReadLang").value, index: 0 }; showReading(); };
$("recNextText").onclick = () => { REC.reading.index += 1; showReading(); };
$("recUseReading").onchange = showReading;
$("recNoCleanerGo").onclick = () => showTab("models");
$("recImport").onclick = async () => { if (await call("recording_import")) refreshStudio(); };
$("recCheck").onclick = async () => {
  await call("rec_start", $("recDevice").value);
  REC.mode = "check"; REC.checkLeft = 6; setRecButtons();
  const finish = async () => {
    stopPolling(); clearInterval(REC.countdown);
    const result = await call("rec_stop", false);
    REC.mode = null; setRecButtons(); meter({ peak_db: -120 });
    $("recCheckResult").innerHTML = verdictHtml(result.analysis);
  };
  $("recCheckResult").textContent = t("studio.checking", { n: REC.checkLeft });
  REC.countdown = setInterval(() => {
    REC.checkLeft -= 1;
    if (REC.checkLeft <= 0) finish();
    else $("recCheckResult").textContent = t("studio.checking", { n: REC.checkLeft });
  }, 1000);
  startPolling(() => {});
};
$("recGo").onclick = async () => {
  if (REC.mode === "record") {
    stopPolling();
    REC.mode = null; setRecButtons(); meter({ peak_db: -120 }); $("recTime").textContent = "";
    const reading = $("recUseReading").checked;
    const item = await call("rec_stop", true, $("recName").value, reading ? $("recReading").textContent : "",
      reading ? REC.reading.lang : "");
    $("recCheckResult").innerHTML = verdictHtml(item.analysis);
    refreshStudio();
    return;
  }
  await call("rec_start", $("recDevice").value);
  REC.mode = "record"; setRecButtons();
  startPolling((level) => {
    $("recTime").textContent = `${level.seconds} ${t("voices.sec")}`;
    if (level.full) $("recGo").click();
  });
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
    parseInt($("batchTakes").value) || 1, seedValue("batchSeed"), $("batchRuntime").value, readParams($("batchRuntime").value), readPresets("batch"), $("batch_asr").checked);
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
        <span class="kind">${esc(t("models." + (p.kind === "runtime" || p.kind === "libs" ? p.kind : "model")))}</span>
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
    const caps = [r.can_clone && t("models.canClone"), r.can_design && t("models.canDesign"), r.can_speak && t("models.canSpeak", { n: (r.voices || []).length }), t("models.batch", { n: r.batch_size })].filter(Boolean).join(" · ");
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
  document.querySelectorAll(".runtimeSelect").forEach((s) => {
    const list = s.id === "designRuntime" ? S.state.engines.filter((r) => r.can_design) : S.state.engines;
    fillSelect(s, list.map((r) => [r.id, r.label]), s.value || S.state.default_engine);
  });
  for (const prefix of ["speak", "batch", "design"]) syncEngine(prefix);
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
        <span class="kind">${esc(t("models." + (x.kind === "runtime" || x.kind === "libs" ? x.kind : "model")))}</span>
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
    await refreshMem();
  } catch (e) { /* window closing */ }
  setTimeout(pollJobs, 800);
}

// ---------------------------------------------------------------- loaded models (video memory)
async function refreshMem() {
  const loaded = await api.models_loaded();
  const key = loaded.map((m) => m.id).join("|");
  if (key === refreshMem.key) return;
  refreshMem.key = key;
  $("memBox").hidden = !loaded.length;
  $("memList").textContent = loaded.length ? t("mem.loaded", { names: loaded.map((m) => m.label).join(", ") }) : "";
}
$("memFree").onclick = async () => {
  const r = await call("models_release");
  refreshMem.key = null;
  await refreshMem();
  toast(r.busy.length ? t("mem.busy") : r.stopped.length ? t("mem.freed") : t("mem.nothing"));
};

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
  fillSelect($("cloneLang"), S.state.languages.map((l) => [l, l]), "English");  // cloning is Qwen's: its names
  await loadVoices();
  renderLanguage();
  applyState();
  if (!S.state.engines.length) showTab("models");
  renderUpdate(await call("update_check", false));  // in the background; the bar appears if there is news
  pollUpdate();
  pollJobs();
});
