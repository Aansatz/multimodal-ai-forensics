/* Client-side White-Box Forensic Report Generator (.HTML download & 1-click Printable PDF).
 * Zero backend overhead, zero external CDN dependencies, Manifest V3 CSP-safe.
 */
function pickLang(label, lang) {
  if (label == null) return "";
  if (typeof label === "string") return label;
  return label[lang] ?? label.en ?? label.tr ?? "";
}

function escHtml(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function bandHex(p, lowConf) {
  if (lowConf || p == null) return "#b45309";
  return p >= 60 ? "#dc2626" : p < 35 ? "#15803d" : "#b45309";
}

function buildForensicReportHtml(r, kind = "text", lang = "tr", extra = {}) {
  const isTr = lang !== "en";
  const nowStr = new Date().toLocaleString(isTr ? "tr-TR" : "en-US");
  const kindLabels = {
    text: isTr ? "Belge & Metin Adli Analizi" : "Document & Text Forensics",
    ocr_text: isTr ? "Ekran Görüntüsü (OCR) Metin Analizi" : "Screenshot (OCR) Text Forensics",
    image: isTr ? "Görsel Adli Analizi" : "Image Forensics",
    code: isTr ? "Kaynak Kod Adli Analizi" : "Source Code Forensics",
    github: isTr ? "GitHub Depo & Commit Adli Analizi" : "GitHub Repository & Commit Forensics",
    audio: isTr ? "Ses Deepfake & Akustik Analiz" : "Audio Deepfake & Acoustic Forensics",
    video: isTr ? "Video Deepfake & Kare Analizi" : "Video Deepfake & Keyframe Forensics",
  };

  const modalityTitle = kindLabels[kind] || kindLabels.text;
  const modeText = pickLang(r.mode_label, lang) || (r.mode === "max" ? (isTr ? "Maksimum Doğruluk" : "Maximum Accuracy") : (isTr ? "Hızlı Mod" : "Fast Mode"));
  const vlmUsed = Boolean(r.vlm && r.vlm.used);
  const dispProb = r.ai_probability != null ? `${r.ai_probability}%` : (isTr ? "Belirsiz / Düşük Güven" : "Uncertain / Low Confidence");
  const verdictText = pickLang(r.verdict?.label, lang) || "—";
  const scoreColor = bandHex(r.ai_probability, r.low_confidence);

  // Guardrail & VLM Error banners
  const vlmErrorMsg =
    r.vlm && r.vlm.enabled && !r.vlm.used
      ? pickLang(r.vlm.error_message || r.vlm.warning, lang)
      : "";
  const vlmErrorHtml = vlmErrorMsg
    ? `<div class="alert-box" style="background:#fef2f2;border-color:#ef4444;color:#991b1b">⚠️ <b>${isTr ? "VLM Hatası" : "VLM Error"}:</b> ${escHtml(vlmErrorMsg)}</div>`
    : "";

  const guardAlerts = [];
  if (r.screenshot_warning) guardAlerts.push(pickLang(r.screenshot_warning, lang));
  if (r.low_resolution_warning) guardAlerts.push(pickLang(r.low_resolution_warning, lang));
  if (r.input_warning) guardAlerts.push(pickLang(r.input_warning, lang));

  const guardHtml =
    vlmErrorHtml +
    (guardAlerts.length
      ? guardAlerts.map((g) => `<div class="alert-box">⚠️ ${escHtml(g)}</div>`).join("")
      : "");

  // Component breakdown cards
  const compCards = [];
  if (r.neural_score != null) {
    compCards.push([isTr ? "Nöral Sinyal (%85)" : "Neural Signal (85%)", `${r.neural_score}%`]);
  }
  if (r.heuristic_score != null) {
    compCards.push([isTr ? "Adli / Stilometri (%15)" : "Forensics / Stylometry (15%)", `${r.heuristic_score}%`]);
  }
  if (vlmUsed && r.vlm.semantic_ai_probability != null) {
    compCards.push([isTr ? `VLM Anlamsal (${r.vlm.model})` : `VLM Semantic (${r.vlm.model})`, `${r.vlm.semantic_ai_probability}%`]);
  }
  if (r.visual_ai_probability != null) {
    compCards.push([isTr ? "Görsel Kare Sinyali" : "Visual Keyframe Signal", `${r.visual_ai_probability}%`]);
  }
  if (r.audio_ai_probability != null) {
    compCards.push([isTr ? "Ses Kanalı Sinyali" : "Audio Track Signal", `${r.audio_ai_probability}%`]);
  }
  if (r.signals && r.signals.binoculars_ratio != null) {
    compCards.push(["Binoculars Ratio", String(r.signals.binoculars_ratio)]);
    compCards.push(["Fast-DetectGPT (d)", String(r.signals.fast_detectgpt_curvature_d)]);
  }

  const compGridHtml = compCards.length
    ? `<div class="stat-grid">${compCards.map(([k, v]) => `<div class="stat-box"><span>${escHtml(k)}</span><b>${escHtml(v)}</b></div>`).join("")}</div>`
    : "";

  // VLM Semantic Section
  let vlmHtml = "";
  if (vlmUsed) {
    const anoms = (r.vlm.anomalies || []).map((a) => `<li>${escHtml(pickLang(a, lang))}</li>`).join("");
    vlmHtml = `<section class="section">
      <h2>🧠 ${isTr ? "Anlamsal Derin Analiz (Gemini VLM)" : "Semantic Deep Analysis (Gemini VLM)"}</h2>
      <div class="sub-card">
        <p><b>${isTr ? "Kategori" : "Category"}:</b> ${escHtml(pickLang(r.vlm.category_label, lang))} (${r.vlm.semantic_ai_probability}%)</p>
        <p><b>${isTr ? "Sahne Özeti" : "Scene Summary"}:</b> ${escHtml(pickLang(r.vlm.scene_summary, lang))}</p>
        ${anoms ? `<p><b>${isTr ? "Tespit Edilen Anomaliler" : "Detected Anomalies"}:</b></p><ul>${anoms}</ul>` : ""}
      </div>
    </section>`;
  }

  // Reasons & Warnings
  const reasonsList = (r.reasons || []).map((x) => `<li>${escHtml(pickLang(x, lang))}</li>`).join("");
  const reasonsSection = reasonsList
    ? `<section class="section"><h2>📋 ${isTr ? "Analiz Bulguları & Kanıtlar" : "Forensic Findings & Evidence"}</h2><ul>${reasonsList}</ul></section>`
    : "";

  // Modality-specific visual & textual evidence
  let detailHtml = "";

  // 1) Text / Document Forensic Evidence & Section Heatmap
  if (r.forensic_evidence) {
    const ev = r.forensic_evidence;
    const ss = ev.style_shift || {};
    const cliches = (ev.ai_cliches || [])
      .map((c) => `<li><b>“${escHtml(c.phrase)}”</b> <span class="tag">${escHtml(pickLang(c.badge, lang))}</span> — <i>${escHtml(c.quote)}</i></li>`)
      .join("");
    const humans = (ev.human_artifacts || [])
      .map((h) => `<li><b>${escHtml(h.phrase)}</b> <span class="tag">${escHtml(pickLang(h.badge, lang))}</span> (${escHtml(pickLang(h.category, lang))}) — <i>${escHtml(h.quote)}</i></li>`)
      .join("");
    detailHtml += `<section class="section">
      <h2>🔬 ${isTr ? "Açıklanabilir Adli Kanıtlar" : "Explainable Forensic Evidence"}</h2>
      ${ss.headline ? `<div class="sub-card"><b>${escHtml(pickLang(ss.headline, lang))}</b><p>${escHtml(pickLang(ss.explanation, lang))}</p></div>` : ""}
      <div class="two-col">
        <div class="sub-card"><h3>🤖 ${isTr ? "AI / Dil Düzeltmesi İzleri" : "AI & Polishing Clues"} (${(ev.ai_cliches || []).length})</h3>${cliches ? `<ul>${cliches}</ul>` : `<p class="muted">—</p>`}</div>
        <div class="sub-card"><h3>✍️ ${isTr ? "İnsan Yazımı İzleri" : "Human-Authorship Clues"} (${(ev.human_artifacts || []).length})</h3>${humans ? `<ul>${humans}</ul>` : `<p class="muted">—</p>`}</div>
      </div>
    </section>`;
  }

  const sections = r.sections || r.chunks || [];
  if (sections.length) {
    const rows = sections
      .map(
        (c) => `<tr>
          <td>#${c.index}${c.page_start ? ` (p.${c.page_start}${c.page_end && c.page_end !== c.page_start ? "-" + c.page_end : ""})` : ""}</td>
          <td><b style="color:${bandHex(c.ai_probability, false)}">${c.ai_probability}%</b></td>
          <td>${escHtml(pickLang(c.verdict?.label, lang))}</td>
          <td>${escHtml(c.excerpt)}</td>
        </tr>`
      )
      .join("");
    detailHtml += `<section class="section">
      <h2>📊 ${isTr ? "Bölüm Bazlı AI Isı Haritası" : "Section-by-Section AI Heatmap"} (${sections.length})</h2>
      <table><thead><tr><th>${isTr ? "Bölüm" : "Section"}</th><th>AI %</th><th>${isTr ? "Karar" : "Verdict"}</th><th>${isTr ? "Kesit" : "Excerpt"}</th></tr></thead><tbody>${rows}</tbody></table>
    </section>`;
  }

  // 2) Image Spectrum & ELA
  if (r.spectrum_png_base64) {
    const origImgTag = extra.originalDataUrl
      ? `<figure><img src="${escHtml(extra.originalDataUrl)}" alt="Original" /><figcaption>${isTr ? "İncelenen Görsel" : "Analyzed Image"}</figcaption></figure>`
      : "";
    detailHtml += `<section class="section">
      <h2>🖼️ ${isTr ? "2B FFT Spektrum & Piksel Adli Analizi" : "2D FFT Spectrum & Pixel Forensics"}</h2>
      <div class="media-grid">
        ${origImgTag}
        <figure><img src="data:image/png;base64,${r.spectrum_png_base64}" alt="2D FFT" /><figcaption>${isTr ? "2B FFT Log-Genlik Spektrumu" : "2D FFT Log-Magnitude Spectrum"}</figcaption></figure>
      </div>
      ${r.ela ? `<p class="small"><b>JPEG ELA:</b> mean=${r.ela.ela_mean}, p95=${r.ela.ela_p95}, regional contrast=${r.ela.regional_contrast}×</p>` : ""}
    </section>`;
  }

  // 3) Code Line Heatmap
  if (r.line_scores && r.line_scores.length) {
    const codeLines = r.line_scores
      .slice(0, 180)
      .map((ls) => {
        const pct = Math.round((Number(ls.ai_likelihood) || 0) * 100);
        const bg = pct >= 60 ? "#fee2e2" : pct >= 35 ? "#fef3c7" : "#dcfce7";
        return `<div class="code-row" style="background:${bg}"><span class="ln">${ls.line}</span><span class="lp">${r.low_confidence ? "—" : pct + "%"}</span><code>${escHtml(ls.text || " ")}</code></div>`;
      })
      .join("");
    detailHtml += `<section class="section">
      <h2>💻 ${isTr ? "Satır Bazlı Şaşkınlık Isı Haritası" : "Line-by-Line Surprisal Heatmap"} (${escHtml(r.language_name || r.language || "")})</h2>
      <div class="code-box">${codeLines}</div>
    </section>`;
  }

  // 4) GitHub Repository Commit Forensics
  if (r.repo && r.commit_metrics) {
    const cm = r.commit_metrics;
    const suspRows = (r.suspicious_commits || [])
      .map(
        (sc) => `<tr>
          <td><code>${escHtml(sc.sha)}</code></td>
          <td>+${sc.additions} / -${sc.deletions}</td>
          <td>${escHtml(sc.message)}</td>
          <td>${(sc.reasons || []).map((x) => escHtml(pickLang(x, lang))).join("; ")}</td>
        </tr>`
      )
      .join("");
    const fileRows = (r.analyzed_files || [])
      .map(
        (af) => `<tr>
          <td><code>${escHtml(af.path)}</code></td>
          <td>${escHtml(af.language)}</td>
          <td><b style="color:${bandHex(af.ai_probability, false)}">${af.ai_probability}%</b></td>
          <td>${af.binoculars_ratio ?? "—"}</td>
        </tr>`
      )
      .join("");
    detailHtml += `<section class="section">
      <h2>🐙 ${isTr ? "GitHub Depo & Commit Geçmişi Metrikleri" : "GitHub Repository & Commit Metrics"} — ${escHtml(r.repo.full_name)}</h2>
      <div class="stat-grid">
        <div class="stat-box"><span>${isTr ? "İncelenen Commit" : "Commits Analyzed"}</span><b>${cm.commits_fetched}</b></div>
        <div class="stat-box"><span>${isTr ? "Toplam Ekleme / Silme" : "Additions / Deletions"}</span><b>+${cm.total_additions} / -${cm.total_deletions}</b></div>
        <div class="stat-box"><span>${isTr ? "Tek Seferlik Yığınlar" : "Single-Shot Dumps"}</span><b>${cm.single_shot_dumps}</b></div>
        <div class="stat-box"><span>${isTr ? "Hız Patlamaları" : "Velocity Bursts"}</span><b>${cm.velocity_bursts}</b></div>
      </div>
      ${suspRows ? `<h3>⚠️ ${isTr ? "Şüpheli Commitler" : "Suspicious Commits"}</h3><table><thead><tr><th>SHA</th><th>+/-</th><th>${isTr ? "Mesaj" : "Message"}</th><th>${isTr ? "Adli Neden" : "Forensic Flag"}</th></tr></thead><tbody>${suspRows}</tbody></table>` : ""}
      ${fileRows ? `<h3>📂 ${isTr ? "Nöral Taranan Temsilî Dosyalar" : "Neural-Scanned Source Files"}</h3><table><thead><tr><th>${isTr ? "Dosya" : "File"}</th><th>${isTr ? "Dil" : "Language"}</th><th>AI %</th><th>Binoculars</th></tr></thead><tbody>${fileRows}</tbody></table>` : ""}
    </section>`;
  }

  // 5) Audio Mel-Spectrogram
  if (r.mel_spectrogram_png_base64) {
    detailHtml += `<section class="section">
      <h2>🎙️ ${isTr ? "Mel-Spektrogram & Akustik Sinyaller" : "Mel-Spectrogram & Acoustic Signals"}</h2>
      <img class="wide-img" src="data:image/png;base64,${r.mel_spectrogram_png_base64}" alt="Mel-Spectrogram" />
    </section>`;
  }

  // 6) Video Keyframes
  if (r.frames && r.frames.length) {
    const fcards = r.frames
      .map(
        (fr) => `<div class="sub-card">
          <div class="media-grid">
            <img src="data:image/jpeg;base64,${fr.thumbnail_jpeg_base64}" alt="Keyframe" />
            <img src="data:image/png;base64,${fr.spectrum_png_base64}" alt="FFT" />
          </div>
          <p class="small"><b>t=${fr.timestamp_sec}s</b> • AI: <b style="color:${bandHex(fr.ai_probability, false)}">${fr.ai_probability}%</b>${fr.sharpness_score != null ? ` • ${isTr ? "Keskinlik" : "Sharpness"}: ${fr.sharpness_score}` : ""}</p>
        </div>`
      )
      .join("");
    detailHtml += `<section class="section">
      <h2>🎬 ${isTr ? "Seçilen En Net Anahtar Kareler" : "Selected Sharpest Keyframes"} (${r.frames.length})</h2>
      <div class="two-col">${fcards}</div>
    </section>`;
  }

  const disclaimer = isTr
    ? "Yasal & Bilimsel Uyarı: Yapay zekâ tespit skorları olasılıksal adli tahminlerdir; tek başına kesin delil olarak kullanılmamalı, uzman incelemesiyle birlikte değerlendirilmelidir."
    : "Disclaimer: Statistical and neural AI detection signals are probabilistic forensic estimates rather than infallible proof, and must be interpreted alongside human domain review.";

  return `<!DOCTYPE html>
<html lang="${escHtml(lang)}">
<head>
<meta charset="UTF-8" />
<title>${escHtml(modalityTitle)} — Multimodal AI Forensics Report</title>
<style>
  :root { --ink:#111827; --muted:#4b5563; --line:#d1d5db; --bg:#f9fafb; --card:#ffffff; }
  * { box-sizing:border-box; }
  body { margin:0; padding:28px; font:13.5px/1.55 "Segoe UI",system-ui,-apple-system,sans-serif; color:var(--ink); background:var(--bg); }
  .sheet { max-width:940px; margin:0 auto; background:var(--card); border:1px solid var(--line); border-radius:12px; padding:28px 32px; }
  header { display:flex; justify-content:space-between; align-items:flex-start; gap:16px; border-bottom:2px solid #1f2937; padding-bottom:14px; margin-bottom:18px; }
  h1 { font-size:20px; margin:0 0 4px; }
  h2 { font-size:15.5px; margin:0 0 10px; border-bottom:1px solid var(--line); padding-bottom:5px; }
  h3 { font-size:13.5px; margin:10px 0 6px; }
  .meta { font-size:12px; color:var(--muted); text-align:right; }
  .pill { display:inline-block; padding:3px 10px; border-radius:999px; font-size:11.5px; font-weight:700; background:#eef2ff; color:#3730a3; border:1px solid #c7d2fe; margin-right:6px; }
  .pill.vlm { background:#f3e8ff; color:#6b21a8; border-color:#d8b4fe; }
  .hero { display:flex; align-items:center; justify-content:space-between; gap:18px; padding:16px 20px; border:1.5px solid var(--line); border-radius:10px; background:#f8fafc; margin-bottom:16px; }
  .hero-score { font-size:32px; font-weight:800; color:${scoreColor}; }
  .hero-verdict { font-size:17px; font-weight:700; color:${scoreColor}; }
  .alert-box { padding:10px 14px; border-radius:8px; background:#fffbeb; border:1px solid #f59e0b; color:#92400e; font-weight:600; margin-bottom:14px; }
  .stat-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:10px; margin-bottom:16px; }
  .stat-box { border:1px solid var(--line); border-radius:8px; padding:9px 12px; background:#fff; }
  .stat-box span { display:block; font-size:11.5px; color:var(--muted); }
  .stat-box b { font-size:15px; }
  .section { margin-top:20px; page-break-inside:avoid; }
  .two-col { display:grid; grid-template-columns:1fr 1fr; gap:12px; }
  .sub-card { border:1px solid var(--line); border-radius:8px; padding:11px 13px; background:#fcfcfd; margin-bottom:10px; }
  .tag { display:inline-block; padding:1px 7px; border-radius:999px; font-size:11px; background:#e5e7eb; font-weight:600; }
  table { width:100%; border-collapse:collapse; font-size:12.3px; margin-top:6px; }
  th, td { border:1px solid var(--line); padding:7px 9px; text-align:left; vertical-align:top; }
  th { background:#f3f4f6; font-weight:700; }
  .media-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:10px; }
  .media-grid img, .wide-img { width:100%; max-height:280px; object-fit:contain; background:#000; border-radius:6px; border:1px solid var(--line); }
  figure { margin:0; text-align:center; }
  figcaption { font-size:11.5px; color:var(--muted); margin-top:4px; }
  .code-box { border:1px solid var(--line); border-radius:8px; overflow:hidden; font-family:Consolas,monospace; font-size:11.5px; }
  .code-row { display:grid; grid-template-columns:38px 46px 1fr; gap:8px; padding:2px 8px; border-bottom:1px solid rgba(0,0,0,.04); white-space:pre-wrap; word-break:break-all; }
  .ln, .lp { color:var(--muted); text-align:right; font-weight:600; }
  footer { margin-top:24px; padding-top:12px; border-top:1px solid var(--line); font-size:11.5px; color:var(--muted); }
  @media print {
    body { background:#fff; padding:0; }
    .sheet { border:0; border-radius:0; padding:10px; max-width:none; }
  }
</style>
</head>
<body>
  <div class="sheet">
    <header>
      <div>
        <h1>🔍 Multimodal AI Forensics — ${escHtml(modalityTitle)}</h1>
        <div>
          <span class="pill">${escHtml(modeText)}</span>
          ${vlmUsed ? `<span class="pill vlm">🧠 VLM Active (${escHtml(r.vlm.model)})</span>` : ""}
          ${r.filename ? `<span class="pill">${escHtml(r.filename)}</span>` : ""}
        </div>
      </div>
      <div class="meta">
        <div><b>${isTr ? "Rapor Tarihi" : "Generated"}:</b> ${escHtml(nowStr)}</div>
        <div>Local-First White-Box Forensics v2.1</div>
      </div>
    </header>

    ${guardHtml}

    <div class="hero">
      <div>
        <div style="font-size:12px;color:var(--muted);font-weight:700;text-transform:uppercase">${isTr ? "Adli Karar" : "Forensic Verdict"}</div>
        <div class="hero-verdict">${escHtml(verdictText)}</div>
      </div>
      <div style="text-align:right">
        <div style="font-size:12px;color:var(--muted);font-weight:700">${isTr ? "AI Olasılığı" : "AI Probability"}</div>
        <div class="hero-score">${escHtml(dispProb)}</div>
      </div>
    </div>

    ${vlmHtml}
    ${compGridHtml}
    ${reasonsSection}
    ${detailHtml}

    <footer>${escHtml(disclaimer)}</footer>
  </div>
</body>
</html>`;
}

function downloadForensicReport(r, kind = "text", lang = "tr", extra = {}) {
  const html = buildForensicReportHtml(r, kind, lang, extra);
  const blob = new Blob([html], { type: "text/html;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const stamp = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
  const a = document.createElement("a");
  a.href = url;
  a.download = `ai-forensics-report-${kind}-${stamp}.html`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 3000);
}

async function printForensicReportPdf(r, kind = "text", lang = "tr", extra = {}) {
  const html = buildForensicReportHtml(r, kind, lang, extra);
  await chrome.storage.local.set({ last_printable_report_html: html });
  const printUrl = chrome.runtime && chrome.runtime.getURL ? chrome.runtime.getURL("report_print.html") : "report_print.html";
  if (chrome.tabs && chrome.tabs.create) {
    chrome.tabs.create({ url: printUrl });
  } else {
    window.open(printUrl, "_blank");
  }
}
