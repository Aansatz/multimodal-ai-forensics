/* Chrome Extension Side Panel Controller — 5-Tab Multimodal AI Forensics */
const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

const state = {
  mode: "fast",
  online: false,
  health: null,
  enableVlm: false, // strictly OFF by default (100% local unless user opts in)
  geminiApiKey: "",
  githubToken: "",
};

const renderedResults = new WeakMap();

/* ------------------------------------------------------------------ language-reactive bindings */
const live = new Map();
function bindHtml(el, fn) {
  if (!fn) { live.delete(el); el.innerHTML = ""; return; }
  live.set(el, fn);
  el.innerHTML = fn();
}
function bindError(el, err) {
  if (!err) { live.delete(el); el.hidden = true; el.textContent = ""; return; }
  el.hidden = false;
  const fn = () => esc(err instanceof ApiError ? err.localized() : (err.message || String(err)));
  live.set(el, fn);
  el.innerHTML = fn();
}
function bindText(el, keyOrFn) {
  const fn = typeof keyOrFn === "function" ? keyOrFn : () => t(keyOrFn);
  live.set(el, () => esc(fn()));
  el.innerHTML = esc(fn());
}

/* ------------------------------------------------------------------ language / mode / status */
async function setLang(lang, persist = true) {
  LANG = lang === "en" ? "en" : "tr";
  document.documentElement.lang = LANG;
  $$(".lang-toggle button").forEach((b) => b.classList.toggle("active", b.dataset.lang === LANG));
  applyStaticI18n();
  updateModeUi();
  updateStatusUi();
  updateSettingsUi();
  syncVlmBars();
  updateTextCount();
  for (const [el, fn] of live) {
    if (el.isConnected) el.innerHTML = fn();
  }
  rerenderProgress();
  if (persist) chrome.storage.local.set({ lang: LANG });
}

function setMode(mode, persist = true) {
  state.mode = mode === "max" ? "max" : "fast";
  updateModeUi();
  if (persist) chrome.storage.local.set({ mode: state.mode });
}

function updateModeUi() {
  $$(".mode-btn").forEach((b) => {
    const on = b.dataset.mode === state.mode;
    b.classList.toggle("active", on);
    b.setAttribute("aria-checked", on ? "true" : "false");
  });
  $("#modeDesc").textContent = t(state.mode === "max" ? "modeMaxDesc" : "modeFastDesc");
  syncVlmBars();
}

function updateSettingsUi() {
  const badge = $("#keyStatusBadge");
  if (!badge) return;
  const hasKey = Boolean(state.geminiApiKey && state.geminiApiKey.trim().length >= 12);
  badge.textContent = t(hasKey ? "keySavedBadge" : "keyEmptyBadge");
  badge.classList.toggle("saved", hasKey);
}

function openSettingsAndFocusKey() {
  const panel = $("#settingsPanel");
  const btn = $("#btnSettings");
  if (panel) panel.hidden = false;
  if (btn) btn.classList.add("active");
  const inp = $("#geminiKeyInput");
  if (inp) inp.focus();
}

function syncVlmBars() {
  const hasKey = Boolean(state.geminiApiKey && state.geminiApiKey.trim().length >= 12);
  $$(".vlm-bar").forEach((bar) => {
    bar.hidden = false;
    const cb = $(".vlm-toggle-cb", bar);
    const note = $(".vlm-privacy-note", bar);
    const keyBtn = $(".btn-open-vlm-settings", bar);
    if (cb) cb.checked = state.enableVlm;
    if (note) note.hidden = !state.enableVlm;
    if (keyBtn) keyBtn.hidden = !(state.enableVlm && !hasKey);
  });
}

async function resolveSavedGeminiKey() {
  const domVal = ($("#geminiKeyInput") && $("#geminiKeyInput").value || "").trim();
  if (domVal.length >= 12 && domVal !== state.geminiApiKey) {
    state.geminiApiKey = domVal;
    await chrome.storage.local.set({ geminiApiKey: domVal });
    updateSettingsUi();
  }
  if (state.geminiApiKey && state.geminiApiKey.trim().length >= 12) {
    return state.geminiApiKey.trim();
  }
  try {
    const stored = await chrome.storage.local.get(["geminiApiKey"]);
    if (stored && stored.geminiApiKey) {
      state.geminiApiKey = String(stored.geminiApiKey).trim();
      if ($("#geminiKeyInput")) $("#geminiKeyInput").value = state.geminiApiKey;
      updateSettingsUi();
      return state.geminiApiKey;
    }
  } catch (_) {}
  return (state.geminiApiKey || domVal || "").trim();
}

function initSettingsAndVlm() {
  const panel = $("#settingsPanel");
  const btn = $("#btnSettings");
  const gemInp = $("#geminiKeyInput");
  const ghInp = $("#githubTokenInput");

  gemInp.value = state.geminiApiKey;
  ghInp.value = state.githubToken;
  updateSettingsUi();

  btn.onclick = () => {
    panel.hidden = !panel.hidden;
    btn.classList.toggle("active", !panel.hidden);
  };

  $("#btnToggleKeyVis").onclick = () => {
    const next = gemInp.type === "password" ? "text" : "password";
    gemInp.type = next;
    ghInp.type = next;
  };

  // Auto-persist immediately on paste/input so keys are saved even if user forgets to click Save
  const persistInputs = async () => {
    state.geminiApiKey = gemInp.value.trim();
    state.githubToken = ghInp.value.trim();
    await chrome.storage.local.set({
      geminiApiKey: state.geminiApiKey,
      githubToken: state.githubToken,
    });
    updateSettingsUi();
    syncVlmBars();
  };
  gemInp.addEventListener("input", persistInputs);
  gemInp.addEventListener("change", persistInputs);
  ghInp.addEventListener("change", persistInputs);

  $("#btnSaveKeys").onclick = async () => {
    await persistInputs();
    panel.hidden = true;
    btn.classList.remove("active");
  };

  $("#btnClearKeys").onclick = async () => {
    state.geminiApiKey = "";
    state.githubToken = "";
    state.enableVlm = false;
    gemInp.value = "";
    ghInp.value = "";
    await chrome.storage.local.remove(["geminiApiKey", "githubToken", "enableVlm"]);
    updateSettingsUi();
    syncVlmBars();
  };

  document.addEventListener("change", (e) => {
    if (e.target && e.target.classList && e.target.classList.contains("vlm-toggle-cb")) {
      state.enableVlm = Boolean(e.target.checked);
      chrome.storage.local.set({ enableVlm: state.enableVlm });
      if (state.enableVlm && state.mode !== "max") {
        setMode("max");
      } else {
        syncVlmBars();
      }
      if (state.enableVlm && (!state.geminiApiKey || state.geminiApiKey.trim().length < 12)) {
        openSettingsAndFocusKey();
      }
    }
  });

  document.addEventListener("click", (e) => {
    const openKeyBtn = e.target.closest && e.target.closest(".btn-open-vlm-settings");
    if (openKeyBtn) {
      openSettingsAndFocusKey();
      return;
    }
    const htmlBtn = e.target.closest && e.target.closest(".btn-export-html");
    if (htmlBtn) {
      const container = htmlBtn.closest(".result");
      const entry = container && renderedResults.get(container);
      if (entry && typeof downloadForensicReport === "function") {
        downloadForensicReport(entry.result, htmlBtn.dataset.kind || entry.kind, LANG, entry.extra || {});
      }
      return;
    }
    const pdfBtn = e.target.closest && e.target.closest(".btn-export-pdf");
    if (pdfBtn) {
      const container = pdfBtn.closest(".result");
      const entry = container && renderedResults.get(container);
      if (entry && typeof printForensicReportPdf === "function") {
        printForensicReportPdf(entry.result, pdfBtn.dataset.kind || entry.kind, LANG, entry.extra || {});
      }
    }
  });
}

function updateStatusUi() {
  const el = $("#status");
  el.className = "status " + (state.online ? "online" : "offline");
  $("#statusDot").textContent = state.online ? "🟢" : "🔴";
  $("#statusText").textContent = state.online ? t("statusOnline") : t("statusOffline");
  let tip = state.online ? t("statusOnlineTip") : t("statusOfflineTip");
  if (state.online && state.health) {
    tip += ` • RAM: ${state.health.ram_available_gb} GB`;
    if (state.health.loaded_model) tip += `\n${state.health.loaded_model.repo_id}`;
  }
  el.title = tip;
  $("#offlineBanner").hidden = state.online;
}

async function pollHealth() {
  const h = await checkHealth();
  state.online = !!h;
  state.health = h;
  updateStatusUi();
}

/* ------------------------------------------------------------------ tabs */
function activateTab(name) {
  $$(".tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  $$(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === "tab-" + name));
  chrome.storage.local.set({ tab: name });
  // Notify backend so unused resident models are freed on tab switch
  postJson("/tab/switch", { tab: name }).catch(() => {});
}

/* ------------------------------------------------------------------ async job runner with live progress */
const progressBlocks = new Set();
function makeProgress(container, onCancel) {
  const blk = { container, job: null, mode: state.mode, active: true, onCancel };
  const render = () => {
    if (!blk.active) { container.innerHTML = ""; return; }
    container.innerHTML = progressHtml(blk.job, blk.mode);
    const b = $(".btn-cancel-job", container);
    if (b) b.onclick = () => blk.onCancel();
  };
  blk.render = render;
  blk.update = (job) => { blk.job = job; render(); };
  blk.close = () => { blk.active = false; container.innerHTML = ""; progressBlocks.delete(blk); };
  progressBlocks.add(blk);
  render();
  return blk;
}
function rerenderProgress() { progressBlocks.forEach((b) => b.render()); }

async function runModalJob(startFn, renderFn, ui) {
  bindError(ui.errorEl, null);
  bindHtml(ui.resultEl, null);
  renderedResults.delete(ui.resultEl);
  ui.buttons.forEach((b) => { if (b) b.disabled = true; });
  const ctrl = new AbortController();
  const prog = makeProgress(ui.progressEl, () => ctrl.abort());
  try {
    const result = await runJob(startFn, { onProgress: (j) => prog.update(j), signal: ctrl.signal });
    const extra = ui.getExtra ? await ui.getExtra() : {};
    renderedResults.set(ui.resultEl, { result, kind: ui.kind || "text", extra });
    bindHtml(ui.resultEl, () => renderFn(result));
    ui.resultEl.scrollIntoView({ behavior: "smooth", block: "nearest" });
  } catch (e) {
    if (e.name !== "AbortError") bindError(ui.errorEl, e);
  } finally {
    prog.close();
    ui.buttons.forEach((b) => { if (b) b.disabled = false; });
    if (ui.afterRun) ui.afterRun();
    pollHealth();
  }
}

function blobToDataUrl(blob) {
  return new Promise((resolve) => {
    if (!blob) return resolve("");
    const fr = new FileReader();
    fr.onload = () => resolve(typeof fr.result === "string" ? fr.result : "");
    fr.onerror = () => resolve("");
    fr.readAsDataURL(blob);
  });
}

/* ------------------------------------------------------------------ screenshot crop helpers */
function dataUrlToImage(dataUrl) {
  return new Promise((res, rej) => {
    const i = new Image();
    i.onload = () => res(i);
    i.onerror = rej;
    i.src = dataUrl;
  });
}
function canvasToBlob(canvas) {
  return new Promise((res) => canvas.toBlob(res, "image/png"));
}
async function cropCapture(dataUrl, rect, viewport) {
  const img = await dataUrlToImage(dataUrl);
  if (!rect) {
    const c = document.createElement("canvas");
    c.width = img.naturalWidth;
    c.height = img.naturalHeight;
    c.getContext("2d").drawImage(img, 0, 0);
    return canvasToBlob(c);
  }
  const sx = img.naturalWidth / Math.max(1, viewport.w);
  const sy = img.naturalHeight / Math.max(1, viewport.h);
  const x = Math.min(img.naturalWidth - 1, Math.max(0, Math.round(rect.x * sx)));
  const y = Math.min(img.naturalHeight - 1, Math.max(0, Math.round(rect.y * sy)));
  const w = Math.max(1, Math.min(img.naturalWidth - x, Math.round(rect.w * sx)));
  const h = Math.max(1, Math.min(img.naturalHeight - y, Math.round(rect.h * sy)));
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  c.getContext("2d").drawImage(img, x, y, w, h, 0, 0, w, h);
  return canvasToBlob(c);
}

async function getActiveTab() {
  let tabs = await chrome.tabs.query({ active: true, currentWindow: true });
  if (!tabs || !tabs.length) tabs = await chrome.tabs.query({ active: true, lastFocusedWindow: true });
  return tabs && tabs[0];
}

/* ------------------------------------------------------------------ Image & Screenshot/OCR Pane */
let pendingCapturePane = null;
const panes = [];

class ImagePane {
  constructor(host) {
    this.source = host.dataset.source; // "capture" | "upload"
    host.appendChild(document.getElementById("tpl-pane").content.cloneNode(true));
    this.root = host;
    this.blob = null;
    this.url = null;
    this.name = "image.png";
    const q = (s) => $(s, host);
    this.el = {
      srcCapture: q(".source-capture"),
      srcUpload: q(".source-upload"),
      previewCard: q(".preview-card"),
      img: q(".preview-img"),
      meta: q(".preview-meta"),
      busy: q(".busy"),
      busyText: q(".busy-text"),
      paneProgress: q(".pane-progress"),
      error: q(".error-box"),
      ocrCard: q(".ocr-card"),
      ocrWarn: q(".ocr-warning"),
      ocrText: q(".ocr-text"),
      ocrMeta: q(".ocr-meta"),
      btnConfirm: q(".btn-confirm"),
      btnAnalyze: q(".btn-analyze"),
      btnOcr: q(".btn-ocr"),
      btnCapture: q(".btn-capture"),
      btnVisible: q(".btn-visible"),
      progress: q(".text-progress"),
      textError: q(".text-error"),
      textResult: q(".text-result"),
      imageResult: q(".image-result"),
    };
    (this.source === "capture" ? this.el.srcCapture : this.el.srcUpload).hidden = false;
    applyStaticI18n(host);

    $$(".dropzone", host).forEach((dz) => {
      const input = $("input", dz);
      input.addEventListener("change", () => {
        if (input.files[0]) this.setImage(input.files[0], input.files[0].name);
        input.value = "";
      });
      dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("drag"); });
      dz.addEventListener("dragleave", () => dz.classList.remove("drag"));
      dz.addEventListener("drop", (e) => {
        e.preventDefault();
        dz.classList.remove("drag");
        const f = [...e.dataTransfer.files].find((x) => x.type.startsWith("image/"));
        if (f) this.setImage(f, f.name);
      });
    });

    this.el.btnCapture.onclick = () => this.startRegionCapture();
    this.el.btnVisible.onclick = () => this.captureVisible();
    this.el.btnAnalyze.onclick = () => this.analyzeImage();
    this.el.btnOcr.onclick = () => this.runOcr();
    this.el.btnConfirm.onclick = () => this.confirmText();
    panes.push(this);
  }

  setBusy(text) {
    if (text) {
      bindText(this.el.busyText, text);
      this.el.busy.hidden = false;
    } else {
      live.delete(this.el.busyText);
      this.el.busy.hidden = true;
    }
    [this.el.btnAnalyze, this.el.btnOcr, this.el.btnCapture, this.el.btnVisible].forEach(
      (b) => (b.disabled = !!text)
    );
  }

  resetResults() {
    bindError(this.el.error, null);
    bindError(this.el.textError, null);
    bindHtml(this.el.textResult, null);
    bindHtml(this.el.imageResult, null);
    if (this.el.ocrWarn) {
      bindHtml(this.el.ocrWarn, null);
      this.el.ocrWarn.hidden = true;
    }
    this.el.ocrCard.hidden = true;
  }

  setImage(blob, name) {
    if (this.url) URL.revokeObjectURL(this.url);
    this.blob = blob;
    this.name = name || "image.png";
    this.url = URL.createObjectURL(blob);
    this.el.img.src = this.url;
    this.el.img.onload = () => {
      bindText(
        this.el.meta,
        () => `${t("previewMeta")}: ${this.el.img.naturalWidth}×${this.el.img.naturalHeight} • ${(blob.size / 1024).toFixed(0)} KB`
      );
    };
    this.el.previewCard.hidden = false;
    this.resetResults();
  }

  async startRegionCapture() {
    this.resetResults();
    try {
      const tab = await getActiveTab();
      if (!tab || !tab.id) throw new Error(t("captureFailed"));
      pendingCapturePane = this;
      this.setBusy("captureWaiting");
      const resp = await chrome.runtime.sendMessage({ type: "START_SELECTION", tabId: tab.id });
      if (!resp || !resp.ok) throw new Error(t("captureFailed") + (resp && resp.error ? ` (${resp.error})` : ""));
    } catch (e) {
      pendingCapturePane = null;
      this.setBusy(null);
      bindError(this.el.error, e);
    }
  }

  async captureVisible() {
    this.resetResults();
    try {
      const tab = await getActiveTab();
      const resp = await chrome.runtime.sendMessage({ type: "CAPTURE_VISIBLE", windowId: tab && tab.windowId });
      if (!resp || !resp.ok) throw new Error(t("captureFailed") + (resp && resp.error ? ` (${resp.error})` : ""));
      const blob = await cropCapture(resp.dataUrl, null, null);
      this.setImage(blob, "screenshot.png");
    } catch (e) {
      bindError(this.el.error, e);
    }
  }

  async onCaptured(msg) {
    this.setBusy(null);
    try {
      const blob = await cropCapture(msg.dataUrl, msg.rect, msg.viewport);
      this.setImage(blob, "screenshot.png");
    } catch (e) {
      bindError(this.el.error, e);
    }
  }

  need() {
    if (!this.blob) {
      bindError(this.el.error, new Error(t("errNoImage")));
      return false;
    }
    return true;
  }

  async analyzeImage() {
    if (!this.need()) return;
    const cbEl = $(".vlm-toggle-cb", this.root);
    const useVlm = Boolean(state.enableVlm || (cbEl && cbEl.checked));
    const apiKey = useVlm ? await resolveSavedGeminiKey() : "";
    if (useVlm && apiKey.length < 12) {
      openSettingsAndFocusKey();
      bindError(this.el.error, new Error(t("vlmNeedKeyPrompt")));
      return;
    }
    this.resetResults();
    const url = this.url;
    const blobRef = this.blob;
    const fields = {
      mode: state.mode,
      async_mode: true,
      enable_vlm: useVlm ? "true" : "false",
      lang: LANG,
    };
    const headers = {};
    if (useVlm && apiKey) {
      fields.gemini_api_key = apiKey;
      headers["X-Gemini-Api-Key"] = apiKey;
    }
    runModalJob(
      () => postFile("/analyze/image", this.blob, this.name, fields, headers),
      (res) => renderImageResult(res, url),
      {
        kind: "image",
        getExtra: async () => ({ originalDataUrl: await blobToDataUrl(blobRef) }),
        progressEl: this.el.paneProgress,
        errorEl: this.el.error,
        resultEl: this.el.imageResult,
        buttons: [this.el.btnAnalyze, this.el.btnOcr, this.el.btnCapture, this.el.btnVisible],
      }
    );
  }

  async runOcr() {
    if (!this.need()) return;
    this.resetResults();
    this.setBusy("ocrBusy");
    try {
      const res = await postFile("/ocr", this.blob, this.name);
      this.el.ocrCard.hidden = false;
      if (this.el.ocrWarn) {
        if (res.ocr_quality_warning) {
          this.el.ocrWarn.hidden = false;
          bindHtml(this.el.ocrWarn, () => guardBannerHtml("warn", "ocrGuardTitle", res.ocr_quality_warning));
        } else {
          bindHtml(this.el.ocrWarn, null);
          this.el.ocrWarn.hidden = true;
        }
      }
      this.el.ocrText.value = res.text || "";
      bindText(this.el.ocrMeta, () =>
        res.text
          ? t("ocrMeta", { lines: res.lines, conf: Math.round(res.avg_confidence * 100), sec: res.elapsed_seconds })
          : t("ocrEmpty")
      );
      this.el.ocrText.focus();
    } catch (e) {
      bindError(this.el.error, e);
    } finally {
      this.setBusy(null);
    }
  }

  confirmText() {
    const text = this.el.ocrText.value.trim();
    if (!text) {
      bindError(this.el.textError, new Error(t("errNoText")));
      return;
    }
    runModalJob(
      () => postJson("/analyze/text", { text, mode: state.mode, async_mode: true }),
      renderTextResult,
      {
        kind: "ocr_text",
        progressEl: this.el.progress,
        errorEl: this.el.textError,
        resultEl: this.el.textResult,
        buttons: [this.el.btnConfirm, this.el.btnOcr, this.el.btnAnalyze],
      }
    );
  }
}

chrome.runtime.onMessage.addListener((msg) => {
  if (!msg || !pendingCapturePane) return;
  const pane = pendingCapturePane;
  if (msg.type === "CAPTURED") {
    pendingCapturePane = null;
    pane.onCaptured(msg);
  } else if (msg.type === "CAPTURE_CANCELLED") {
    pendingCapturePane = null;
    pane.setBusy(null);
  } else if (msg.type === "CAPTURE_ERROR") {
    pendingCapturePane = null;
    pane.setBusy(null);
    bindError(pane.el.error, new Error(t("captureFailed") + ` (${msg.error})`));
  }
});

/* ------------------------------------------------------------------ 1. Document & Text Tab */
function updateTextCount() {
  const v = $("#textInput").value.trim();
  const words = v ? v.split(/\s+/).length : 0;
  $("#textCount").textContent = `${words} ${t("words")} • ${v.length} ${t("chars")}`;
}

function initTextTab() {
  let docFile = null;
  const ui = {
    kind: "text",
    progressEl: $("#textProgress"),
    errorEl: $("#textError"),
    resultEl: $("#textResult"),
    buttons: [$("#btnAnalyzeText"), $("#btnAnalyzeDoc")],
    afterRun: () => { $("#btnAnalyzeDoc").disabled = !docFile; },
  };

  $("#textInput").addEventListener("input", updateTextCount);
  $("#btnClearText").onclick = () => {
    $("#textInput").value = "";
    docFile = null;
    bindText($("#docName"), "noFile");
    $("#btnAnalyzeDoc").disabled = true;
    updateTextCount();
    bindHtml(ui.resultEl, null);
    bindError(ui.errorEl, null);
  };

  $("#btnAnalyzeText").onclick = () => {
    const text = $("#textInput").value.trim();
    if (!text) {
      bindError(ui.errorEl, new Error(t("errNoText")));
      return;
    }
    runModalJob(
      () => postJson("/analyze/text", { text, mode: state.mode, async_mode: true }),
      renderTextResult,
      ui
    );
  };

  const setDocFile = (f) => {
    docFile = f || null;
    const nameEl = $("#docName");
    if (docFile) {
      live.delete(nameEl);
      nameEl.textContent = `${docFile.name} (${(docFile.size / 1024).toFixed(0)} KB)`;
    } else {
      bindText(nameEl, "noFile");
    }
    $("#btnAnalyzeDoc").disabled = !docFile;
  };

  const dz = $("#docDropzone");
  const input = $("#docInput");
  input.addEventListener("change", () => { if (input.files[0]) setDocFile(input.files[0]); });
  dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("drag"); });
  dz.addEventListener("dragleave", () => dz.classList.remove("drag"));
  dz.addEventListener("drop", (e) => {
    e.preventDefault();
    dz.classList.remove("drag");
    if (e.dataTransfer.files[0]) setDocFile(e.dataTransfer.files[0]);
  });

  $("#btnAnalyzeDoc").onclick = () => {
    if (!docFile) {
      bindError(ui.errorEl, new Error(t("errNoDoc")));
      return;
    }
    runModalJob(
      () => postFile("/analyze/document", docFile, docFile.name, { mode: state.mode, async_mode: true }),
      renderTextResult,
      ui
    );
  };
}

/* ------------------------------------------------------------------ 3. Code Tab */
const EXT_LANG_MAP = {
  py: "python", cpp: "cpp", hpp: "cpp", c: "c", h: "c", js: "javascript", ts: "typescript",
  jsx: "jsx", tsx: "tsx", java: "java", cs: "csharp", go: "go", rs: "rust", php: "php",
  rb: "ruby", html: "html", css: "css", tex: "latex", sh: "shell", sql: "sql",
};

function initCodeTab() {
  let loadedFilename = "";
  const pasteBox = $("#codePasteBox");
  const githubBox = $("#codeGithubBox");
  const btnSubPaste = $("#btnSubCodePaste");
  const btnSubGh = $("#btnSubCodeGithub");

  const ui = {
    kind: "code",
    progressEl: $("#codeProgress"),
    errorEl: $("#codeError"),
    resultEl: $("#codeResult"),
    buttons: [$("#btnAnalyzeCode"), $("#btnAnalyzeGithub")],
  };

  const setCodeSubTab = (sub) => {
    const isGh = sub === "github";
    pasteBox.hidden = isGh;
    githubBox.hidden = !isGh;
    btnSubPaste.classList.toggle("active", !isGh);
    btnSubGh.classList.toggle("active", isGh);
    bindError(ui.errorEl, null);
    bindHtml(ui.resultEl, null);
  };
  btnSubPaste.onclick = () => setCodeSubTab("paste");
  btnSubGh.onclick = () => setCodeSubTab("github");

  $("#btnAnalyzeCode").onclick = () => {
    const code = $("#codeInput").value;
    if (!code.trim()) {
      bindError(ui.errorEl, new Error(t("errNoCode")));
      return;
    }
    const langSel = $("#codeLangSelect").value;
    ui.kind = "code";
    runModalJob(
      () =>
        postJson("/analyze/code", {
          code,
          mode: state.mode,
          language: langSel === "auto" ? null : langSel,
          filename: loadedFilename,
          async_mode: true,
        }),
      renderCodeResult,
      ui
    );
  };

  $("#btnClearCode").onclick = () => {
    $("#codeInput").value = "";
    loadedFilename = "";
    $("#codeLangSelect").value = "auto";
    bindError(ui.errorEl, null);
    bindHtml(ui.resultEl, null);
  };

  $("#btnAnalyzeGithub").onclick = () => {
    const repoUrl = $("#githubUrlInput").value.trim();
    if (!repoUrl) {
      bindError(ui.errorEl, new Error(t("errNoGithubUrl")));
      return;
    }
    ui.kind = "github";
    const headers = state.githubToken ? { "X-GitHub-Token": state.githubToken.trim() } : {};
    runModalJob(
      () =>
        postJson(
          "/analyze/github",
          { repo_url: repoUrl, mode: state.mode, async_mode: true },
          headers
        ),
      renderGitHubResult,
      ui
    );
  };

  $("#btnClearGithub").onclick = () => {
    $("#githubUrlInput").value = "";
    bindError(ui.errorEl, null);
    bindHtml(ui.resultEl, null);
  };

  $("#codeFileInput").addEventListener("change", async (e) => {
    const f = e.target.files[0];
    if (f) {
      loadedFilename = f.name;
      $("#codeInput").value = await f.text();
      const ext = (f.name.split(".").pop() || "").toLowerCase();
      if (EXT_LANG_MAP[ext]) $("#codeLangSelect").value = EXT_LANG_MAP[ext];
    }
    e.target.value = "";
  });
}

/* ------------------------------------------------------------------ 4. Audio Tab */
function initAudioTab() {
  let audioFile = null;
  let audioUrl = null;
  const player = $("#audioPlayer");
  const previewBox = $("#audioPreviewBox");
  const nameEl = $("#audioFileName");
  const btnAnalyze = $("#btnAnalyzeAudio");

  const ui = {
    kind: "audio",
    progressEl: $("#audioProgress"),
    errorEl: $("#audioError"),
    resultEl: $("#audioResult"),
    buttons: [btnAnalyze],
    afterRun: () => { btnAnalyze.disabled = !audioFile; },
  };

  const setAudio = (f) => {
    if (audioUrl) URL.revokeObjectURL(audioUrl);
    audioFile = f || null;
    bindError(ui.errorEl, null);
    bindHtml(ui.resultEl, null);
    if (audioFile) {
      audioUrl = URL.createObjectURL(audioFile);
      player.src = audioUrl;
      nameEl.textContent = `🎵 ${audioFile.name} (${(audioFile.size / 1024).toFixed(0)} KB)`;
      previewBox.hidden = false;
      btnAnalyze.disabled = false;
    } else {
      player.removeAttribute("src");
      previewBox.hidden = true;
      btnAnalyze.disabled = true;
    }
  };

  const dz = $("#audioDropzone");
  const input = $("#audioInput");
  input.addEventListener("change", () => { if (input.files[0]) setAudio(input.files[0]); input.value = ""; });
  dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("drag"); });
  dz.addEventListener("dragleave", () => dz.classList.remove("drag"));
  dz.addEventListener("drop", (e) => {
    e.preventDefault();
    dz.classList.remove("drag");
    if (e.dataTransfer.files[0]) setAudio(e.dataTransfer.files[0]);
  });

  $("#btnClearAudio").onclick = () => setAudio(null);
  btnAnalyze.onclick = () => {
    if (!audioFile) {
      bindError(ui.errorEl, new Error(t("errNoAudio")));
      return;
    }
    runModalJob(
      () => postFile("/analyze/audio", audioFile, audioFile.name, { mode: state.mode, async_mode: true }),
      renderAudioResult,
      ui
    );
  };
}

/* ------------------------------------------------------------------ 5. Video Tab */
const MAX_VIDEO_MB = 50;

function initVideoTab() {
  let videoFile = null;
  let videoUrl = null;
  const player = $("#videoPlayer");
  const previewBox = $("#videoPreviewBox");
  const nameEl = $("#videoFileName");
  const btnAnalyze = $("#btnAnalyzeVideo");

  const ui = {
    kind: "video",
    progressEl: $("#videoProgress"),
    errorEl: $("#videoError"),
    resultEl: $("#videoResult"),
    buttons: [btnAnalyze],
    afterRun: () => { btnAnalyze.disabled = !videoFile; },
  };

  const setVideo = (f) => {
    if (videoUrl) URL.revokeObjectURL(videoUrl);
    videoFile = null;
    bindError(ui.errorEl, null);
    bindHtml(ui.resultEl, null);

    if (!f) {
      player.removeAttribute("src");
      previewBox.hidden = true;
      btnAnalyze.disabled = true;
      return;
    }

    if (f.size > MAX_VIDEO_MB * 1024 * 1024) {
      player.removeAttribute("src");
      previewBox.hidden = true;
      btnAnalyze.disabled = true;
      bindError(
        ui.errorEl,
        new ApiError({
          key: "video_too_large",
          label: { tr: I18N.tr.errVideoTooLarge, en: I18N.en.errVideoTooLarge },
        }, 413)
      );
      return;
    }

    videoFile = f;
    videoUrl = URL.createObjectURL(videoFile);
    player.src = videoUrl;
    nameEl.textContent = `🎬 ${videoFile.name} (${(videoFile.size / (1024 * 1024)).toFixed(2)} MB)`;
    previewBox.hidden = false;
    btnAnalyze.disabled = false;
  };

  const dz = $("#videoDropzone");
  const input = $("#videoInput");
  input.addEventListener("change", () => {
    if (input.files[0]) setVideo(input.files[0]);
    input.value = "";
  });
  dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("drag"); });
  dz.addEventListener("dragleave", () => dz.classList.remove("drag"));
  dz.addEventListener("drop", (e) => {
    e.preventDefault();
    dz.classList.remove("drag");
    if (e.dataTransfer.files[0]) setVideo(e.dataTransfer.files[0]);
  });

  $("#btnClearVideo").onclick = () => setVideo(null);
  btnAnalyze.onclick = async () => {
    if (!videoFile) {
      bindError(ui.errorEl, new Error(t("errNoVideo")));
      return;
    }
    const cbEl = $("#tab-video .vlm-toggle-cb");
    const useVlm = Boolean(state.enableVlm || (cbEl && cbEl.checked));
    const apiKey = useVlm ? await resolveSavedGeminiKey() : "";
    if (useVlm && apiKey.length < 12) {
      openSettingsAndFocusKey();
      bindError(ui.errorEl, new Error(t("vlmNeedKeyPrompt")));
      return;
    }
    const fields = {
      mode: state.mode,
      async_mode: true,
      enable_vlm: useVlm ? "true" : "false",
      lang: LANG,
    };
    const headers = {};
    if (useVlm && apiKey) {
      fields.gemini_api_key = apiKey;
      headers["X-Gemini-Api-Key"] = apiKey;
    }
    runModalJob(
      () => postFile("/analyze/video", videoFile, videoFile.name, fields, headers),
      renderVideoResult,
      ui
    );
  };
}

/* ------------------------------------------------------------------ Init */
async function init() {
  const stored = await chrome.storage.local.get(["lang", "mode", "tab", "geminiApiKey", "githubToken", "enableVlm"]);
  const uiLang = (chrome.i18n && chrome.i18n.getUILanguage ? chrome.i18n.getUILanguage() : navigator.language) || "tr";
  const lang = stored.lang || (uiLang.toLowerCase().startsWith("tr") ? "tr" : "en");
  state.mode = stored.mode === "max" ? "max" : "fast";
  state.geminiApiKey = stored.geminiApiKey || "";
  state.githubToken = stored.githubToken || "";
  state.enableVlm = Boolean(stored.enableVlm); // OFF by default on install, remembers user's explicit toggle

  $$(".lang-toggle button").forEach((b) => b.addEventListener("click", () => setLang(b.dataset.lang)));
  $$(".mode-btn").forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));
  $$(".tab").forEach((b) => b.addEventListener("click", () => activateTab(b.dataset.tab)));

  $$(".pane-host").forEach((h) => new ImagePane(h));
  initSettingsAndVlm();
  initTextTab();
  initCodeTab();
  initAudioTab();
  initVideoTab();

  document.addEventListener("paste", (e) => {
    const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
    if (!item) return;
    const active = $(".tab-panel.active .pane-host");
    const pane = panes.find((p) => p.root === active);
    if (pane) {
      e.preventDefault();
      pane.setImage(item.getAsFile(), "pasted.png");
    }
  });

  await setLang(lang, true);
  if (stored.tab && $(`.tab[data-tab="${stored.tab}"]`)) activateTab(stored.tab);
  await pollHealth();
  setInterval(pollHealth, 5000);
}

init();
