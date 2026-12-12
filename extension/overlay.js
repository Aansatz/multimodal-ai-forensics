/* Lightweight region-selection overlay injected into the active tab (programmatically, on demand). */
(async () => {
  if (window.__aiDetectOverlayActive) return;
  window.__aiDetectOverlayActive = true;

  const STR = {
    tr: { hint: "Yakalamak istediğiniz bölgeyi sürükleyerek seçin", full: "Görünür sekmenin tamamı", cancel: "İptal (Esc)" },
    en: { hint: "Drag to select the region to capture", full: "Full visible tab", cancel: "Cancel (Esc)" },
  };
  let lang = "tr";
  try { lang = (await chrome.storage.local.get("lang")).lang || "tr"; } catch (_) { /* ignore */ }

  const root = document.createElement("div");
  root.id = "__ai_detect_overlay__";
  root.style.cssText = "position:fixed;inset:0;z-index:2147483647;cursor:crosshair;background:rgba(0,0,0,.28);" +
    "user-select:none;-webkit-user-select:none;touch-action:none;";
  const box = document.createElement("div");
  box.style.cssText = "position:fixed;display:none;border:2px dashed #6ea8fe;background:rgba(110,168,254,.08);" +
    "box-shadow:0 0 0 100vmax rgba(0,0,0,.45);pointer-events:none;";
  const bar = document.createElement("div");
  bar.style.cssText = "position:fixed;top:14px;left:50%;transform:translateX(-50%);display:flex;gap:8px;align-items:center;" +
    "padding:8px 12px;border-radius:999px;background:#0d1117;color:#e6edf3;font:13px/1.2 Segoe UI,system-ui,sans-serif;" +
    "border:1px solid #2b3440;box-shadow:0 6px 24px rgba(0,0,0,.5);cursor:default;";
  const mkBtn = (label) => {
    const b = document.createElement("button");
    b.textContent = label;
    b.style.cssText = "all:unset;cursor:pointer;padding:4px 10px;border-radius:999px;background:#1f2630;border:1px solid #2b3440;font:12px Segoe UI,system-ui,sans-serif;color:#e6edf3;";
    return b;
  };
  const hint = document.createElement("span");
  const btnFull = mkBtn("");
  const btnCancel = mkBtn("");
  const applyOverlayLang = (code) => {
    const cur = STR[code] || STR.tr;
    hint.textContent = "📸 " + cur.hint;
    btnFull.textContent = "🖥️ " + cur.full;
    btnCancel.textContent = "✖ " + cur.cancel;
  };
  applyOverlayLang(lang);
  const onStorage = (changes, area) => {
    if (area === "local" && changes.lang) applyOverlayLang(changes.lang.newValue);
  };
  try { chrome.storage.onChanged.addListener(onStorage); } catch (_) { /* ignore */ }
  bar.append(hint, btnFull, btnCancel);
  root.append(box, bar);
  document.documentElement.appendChild(root);

  let start = null;
  const rectOf = (x1, y1, x2, y2) => ({ x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1), h: Math.abs(y2 - y1) });
  const viewport = () => ({ w: window.innerWidth, h: window.innerHeight });

  function cleanup() {
    window.removeEventListener("keydown", onKey, true);
    try { chrome.storage.onChanged.removeListener(onStorage); } catch (_) { /* ignore */ }
    root.remove();
    window.__aiDetectOverlayActive = false;
  }
  // wait until the page has repainted without the overlay, then notify the extension
  const afterPaint = (fn) => requestAnimationFrame(() => requestAnimationFrame(() => setTimeout(fn, 120)));
  const cancel = () => { cleanup(); chrome.runtime.sendMessage({ type: "SELECTION_CANCELLED" }); };
  function onKey(e) { if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); cancel(); } }
  window.addEventListener("keydown", onKey, true);

  btnCancel.addEventListener("click", (e) => { e.stopPropagation(); cancel(); });
  btnFull.addEventListener("click", (e) => {
    e.stopPropagation(); cleanup();
    afterPaint(() => chrome.runtime.sendMessage({ type: "SELECTION_VISIBLE", viewport: viewport() }));
  });
  bar.addEventListener("pointerdown", (e) => e.stopPropagation());

  root.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    start = { x: e.clientX, y: e.clientY };
    root.setPointerCapture(e.pointerId);
    Object.assign(box.style, { display: "block", left: start.x + "px", top: start.y + "px", width: "0px", height: "0px" });
    bar.style.display = "none";
    e.preventDefault();
  });
  root.addEventListener("pointermove", (e) => {
    if (!start) return;
    const r = rectOf(start.x, start.y, e.clientX, e.clientY);
    Object.assign(box.style, { left: r.x + "px", top: r.y + "px", width: r.w + "px", height: r.h + "px" });
  });
  root.addEventListener("pointerup", (e) => {
    if (!start) return;
    const r = rectOf(start.x, start.y, e.clientX, e.clientY);
    start = null;
    if (r.w < 8 || r.h < 8) { box.style.display = "none"; bar.style.display = "flex"; return; }
    cleanup();
    afterPaint(() => chrome.runtime.sendMessage({ type: "SELECTION_DONE", rect: r, viewport: viewport() }));
  });
})();
