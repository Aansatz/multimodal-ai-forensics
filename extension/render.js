/* Pure HTML renderers for all 5 AI Forensics modalities (reactive to TR | EN toggle). */
const esc = (s) =>
  String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function fmtDuration(sec) {
  sec = Math.max(0, Math.round(sec || 0));
  if (sec < 60) return LANG === "tr" ? `${sec} sn` : `${sec}s`;
  const m = Math.floor(sec / 60), s = sec % 60;
  if (m < 60) return LANG === "tr" ? `${m} dk ${s} sn` : `${m}m ${s}s`;
  const h = Math.floor(m / 60);
  return LANG === "tr" ? `${h} sa ${m % 60} dk` : `${h}h ${m % 60}m`;
}

/* Standardized Calibrated Verdict Bands: 0-35% green, 35-60% amber, 60-100% red */
function probColor(p) {
  if (p == null) return "var(--warn)";
  return p >= 60 ? "var(--bad)" : p < 35 ? "var(--good)" : "var(--warn)";
}
function chunkColor(p) {
  const clamped = Math.max(0, Math.min(100, Number(p) || 0));
  return `hsl(${Math.round(125 - 1.25 * clamped)}, 72%, 44%)`;
}
function verdictClass(key) {
  return {
    likely_ai: "ai",
    likely_human: "human",
    hybrid: "unsure",
    insufficient: "unsure",
    ui_screenshot: "unsure",
    low_resolution: "unsure",
  }[key] || "unsure";
}

function resTopBarHtml(r, kind) {
  const badgeCls = r.mode === "fast" ? "fast" : "max";
  const badgeIco = r.mode === "fast" ? "⚡ " : "🎯 ";
  const badgeText = pick(r.badge || { tr: "Adli Analiz", en: "Forensic Analysis" });
  const vlmPill =
    r.vlm && r.vlm.used
      ? ` <span class="badge vlm-active">🧠 VLM</span>`
      : "";
  return `<div class="res-top-bar">
    <div><span class="badge ${badgeCls}">${badgeIco}${esc(badgeText)}</span>${vlmPill}</div>
    <div class="export-btns">
      <button type="button" class="btn small-btn btn-export-html" data-kind="${esc(kind)}" title="${esc(t("exportReportTip"))}">${esc(t("exportReportBtn"))}</button>
      <button type="button" class="btn small-btn ghost btn-export-pdf" data-kind="${esc(kind)}" title="${esc(t("exportPdfTip"))}">${esc(t("exportPdfBtn"))}</button>
    </div>
  </div>`;
}

function renderVlmCard(vlm) {
  if (!vlm) return "";
  if (vlm.enabled && !vlm.used) {
    return guardBannerHtml("vlm-err", "vlmErrorTitle", vlm.error_message || vlm.warning);
  }
  if (!vlm.used) return "";
  const anoms = vlm.anomalies || [];
  const anomHtml = anoms.length
    ? `<div class="small" style="margin-top:6px"><b>${esc(t("vlmAnomaliesLabel"))}:</b>
        <ul class="bullets">${anoms.map((a) => `<li>${esc(pick(a))}</li>`).join("")}</ul></div>`
    : `<div class="muted small" style="margin-top:5px">${esc(t("vlmNoAnomalies"))}</div>`;

  return `<div class="vlm-card">
    <div class="vlm-card-head">
      <span>${esc(t("vlmCardTitle"))} (${esc(vlm.model || "Gemini")})</span>
      <span class="vlm-cat-pill">${esc(pick(vlm.category_label))} • ${vlm.semantic_ai_probability}%</span>
    </div>
    <div class="small"><b>${esc(t("vlmSceneLabel"))}:</b> ${esc(pick(vlm.scene_summary))}</div>
    ${anomHtml}
  </div>`;
}

function guardBannerHtml(kind, titleKey, bodyLabel) {
  const msg = pick(bodyLabel);
  if (!msg) return "";
  return `<div class="guard-banner ${esc(kind)}" role="status">
    <div class="guard-banner-title">${esc(t(titleKey))}</div>
    <div class="guard-banner-body">${esc(msg)}</div>
  </div>`;
}

function warningsHtml(list) {
  if (!list || !list.length) return "";
  return `<ul class="warn-list" aria-label="${esc(t("warnings"))}">${list
    .map((w) => `<li>${esc(pick(w.label))}</li>`)
    .join("")}</ul>`;
}

function gaugeHtml(p, caption, lowConf = false) {
  if (lowConf || p == null) {
    return `<div class="gauge" style="--p:100;--c:var(--warn)"><div><span><b>⚠️</b><small>${esc(t("lowConfBadge"))}</small></span></div></div>`;
  }
  const val = Math.round(Number(p) * 10) / 10;
  return `<div class="gauge" style="--p:${val};--c:${probColor(val)}"><div><span><b>${val}%</b><small>${esc(caption)}</small></span></div></div>`;
}

function fusionPillsHtml(r) {
  if (r.neural_score == null && r.heuristic_score == null && r.vlm_semantic_score == null) return "";
  const ns = r.neural_score != null ? `${r.neural_score}%` : "—";
  const hs = r.heuristic_score != null ? `${r.heuristic_score}%` : "—";
  const vlmPill =
    r.vlm_semantic_score != null
      ? `<div class="pill-stat"><span>${esc(t("vlmScoreLabel"))}</span><b>${r.vlm_semantic_score}%</b></div>`
      : "";
  return `<div class="pill-grid">
    <div class="pill-stat"><span>${esc(t("neuralScore"))}</span><b>${esc(ns)}</b></div>
    <div class="pill-stat"><span>${esc(t("heuristicScore"))}</span><b>${esc(hs)}</b></div>
    ${vlmPill}
  </div>`;
}

function dualLmSignalsHtml(sig) {
  if (!sig || sig.binoculars_ratio == null) return "";
  return `<div class="pill-grid">
    <div class="pill-stat"><span>${esc(t("binocularsRatio"))}</span><b>${sig.binoculars_ratio}</b></div>
    <div class="pill-stat"><span>${esc(t("curvatureD"))}</span><b>${sig.fast_detectgpt_curvature_d >= 0 ? "+" : ""}${sig.fast_detectgpt_curvature_d}</b></div>
    <div class="pill-stat"><span>${esc(t("top5Hit"))}</span><b>${(sig.top5_token_hit_rate * 100).toFixed(1)}%</b></div>
    <div class="pill-stat"><span>${esc(t("meanLogRank"))}</span><b>${sig.mean_log_rank}</b></div>
  </div>`;
}

/* ------------------------------------------------------------------ 1. Document & Text */
function highlightQuoteHtml(quote, phrase) {
  const safeQ = esc(quote || "");
  const safeP = esc(phrase || "");
  if (!safeP || safeP.endsWith("…")) return `&ldquo;${safeQ}&rdquo;`;
  const idx = safeQ.toLowerCase().indexOf(safeP.toLowerCase());
  if (idx < 0) return `&ldquo;${safeQ}&rdquo;`;
  return `&ldquo;${safeQ.slice(0, idx)}<mark>${safeQ.slice(idx, idx + safeP.length)}</mark>${safeQ.slice(idx + safeP.length)}&rdquo;`;
}

function renderForensicEvidenceCard(ev) {
  if (!ev) return "";
  const ss = ev.style_shift || {};
  const avgs = ss.structural_averages || {};
  const roleEntries = [
    ["roleAbstract", avgs.abstract_ai_pct],
    ["roleIntro", avgs.introduction_ai_pct],
    ["roleBody", avgs.body_ai_pct],
    ["roleConclusion", avgs.conclusion_ai_pct],
    ["roleAck", avgs.acknowledgements_ai_pct],
  ].filter(([, val]) => val != null);

  const rolePills = roleEntries.length
    ? `<div class="role-pills">${roleEntries
        .map(
          ([k, val]) =>
            `<span class="role-pill">${esc(t(k))}: <b style="color:${probColor(val)}">${val}%</b></span>`
        )
        .join("")}</div>`
    : "";

  const shiftBanner = ss.headline
    ? `<div class="style-banner ${esc(ss.pattern || "")}">
        <div class="style-banner-tag">${esc(t("styleShiftLabel"))}</div>
        <div class="style-banner-head">${esc(pick(ss.headline))}</div>
        <p class="style-banner-desc">${esc(pick(ss.explanation))}</p>
        ${rolePills}
      </div>`
    : "";

  const cliches = ev.ai_cliches || [];
  const humans = ev.human_artifacts || [];

  const aiItemsHtml = cliches.length
    ? `<div class="ev-list">${cliches
        .map(
          (c) => `<div class="ev-item ai">
            <div class="ev-item-top">
              <span class="ev-phrase">&ldquo;${esc(c.phrase)}&rdquo;</span>
              <span class="page-badge">${esc(pick(c.badge))}</span>
            </div>
            <div class="ev-cat">${esc(pick(c.category))}</div>
            <div class="ev-quote">${highlightQuoteHtml(c.quote, c.phrase)}</div>
          </div>`
        )
        .join("")}</div>`
    : `<div class="muted small">${esc(t("noAiClues"))}</div>`;

  const humanItemsHtml = humans.length
    ? `<div class="ev-list">${humans
        .map(
          (h) => `<div class="ev-item human">
            <div class="ev-item-top">
              <span class="ev-phrase">${esc(h.phrase)}</span>
              <span class="page-badge">${esc(pick(h.badge))}</span>
            </div>
            <div class="ev-cat">${esc(pick(h.category))}</div>
            <div class="ev-quote">${highlightQuoteHtml(h.quote, h.phrase)}</div>
          </div>`
        )
        .join("")}</div>`
    : `<div class="muted small">${esc(t("noHumanClues"))}</div>`;

  return `<div class="res-card">
    <p class="res-title">${esc(t("forensicPanelTitle"))}</p>
    ${shiftBanner}
    <div class="forensic-cols">
      <div class="ev-col">
        <div class="ev-col-head">
          <span>${esc(t("aiCluesTitle"))}</span>
          <span class="ev-count ai">${cliches.length}</span>
        </div>
        ${aiItemsHtml}
      </div>
      <div class="ev-col">
        <div class="ev-col-head">
          <span>${esc(t("humanCluesTitle"))}</span>
          <span class="ev-count human">${humans.length}</span>
        </div>
        ${humanItemsHtml}
      </div>
    </div>
  </div>`;
}

function renderEmbeddedImagesCard(emb) {
  if (!emb || !emb.total_found) return "";
  const title = t("embeddedImagesTitle", {
    analyzed: emb.analyzed_count,
    total: emb.total_found,
    flagged: emb.ai_flagged_count,
  });
  const cards = (emb.items || [])
    .map((it) => {
      const unitLbl = it.location_type === "slide" ? t("slide") : t("page");
      const vcls = verdictClass(it.verdict?.key);
      return `<div class="emb-item">
        <div class="emb-imgs">
          <img src="data:image/jpeg;base64,${it.thumbnail_jpeg_base64}" alt="embedded" />
          <img src="data:image/png;base64,${it.spectrum_png_base64}" alt="fft" />
        </div>
        <div class="row between"><b>${esc(unitLbl)} ${it.location}</b><b style="color:${probColor(it.ai_probability)}">${it.ai_probability}%</b></div>
        <div class="small ${vcls}">${esc(pick(it.verdict?.label))}</div>
      </div>`;
    })
    .join("");
  return `<div class="res-card">
    <p class="res-title">${esc(title)}</p>
    <div class="emb-grid">${cards}</div>
  </div>`;
}

function renderTextResult(r) {
  const badgeCls = r.mode === "fast" ? "fast" : "max";
  const badgeIco = r.mode === "fast" ? "⚡ " : "🎯 ";
  const vcls = verdictClass(r.verdict?.key);
  const s = r.stats || {};
  const chunks = r.sections || r.chunks || [];

  let docBanner = "";
  const ltx = r.latex || (r.document && r.document.latex);
  if (ltx && ltx.is_latex) {
    docBanner += `<div><span class="latex-pill">${esc(
      t("latexBadge", { math: ltx.stripped_math_segments || 0, comments: ltx.stripped_comments || 0 })
    )}</span></div>`;
  }
  if (r.text_quality && r.text_quality.markdown_cleaned) {
    docBanner += `<div><span class="latex-pill">${esc(t("mdCleanedBadge"))}</span></div>`;
  }
  if (r.document) {
    const unitWord = r.document.unit === "slide" ? t("slide").toLowerCase() : t("page").toLowerCase();
    docBanner += `<div class="muted small" style="margin-bottom:6px">${esc(
      t("docInfo", {
        name: r.document.filename || "",
        fmt: (r.document.format || "").toUpperCase(),
        pages: r.document.pages,
        unit: unitWord,
      })
    )}</div>`;
    const builders = r.document.ai_builder_signatures || [];
    if (builders.length) {
      docBanner += `<div style="margin-bottom:8px">${builders
        .map((b) => `<span class="sig">${esc(t("builderDetected"))}: ${esc(b.builder)} (${esc(b.source)})</span>`)
        .join("")}</div>`;
    }
  }

  const topGuardBanner =
    r.input_warning || r.low_confidence
      ? guardBannerHtml(
          "warn",
          "inputGuardTitle",
          r.input_warning || (r.warnings && r.warnings[0] && r.warnings[0].label)
        )
      : "";

  const unitLabel = r.document && r.document.unit === "slide" ? t("slide") : t("page");
  const chunkMap = chunks
    .map(
      (c) =>
        `<i style="background:${chunkColor(c.ai_probability)}" title="${esc(t("section"))} ${c.index}: ${c.ai_probability}%"></i>`
    )
    .join("");
  const chunkRows = chunks
    .map((c) => {
      const locInfo = c.page_start
        ? ` • ${c.page_start === c.page_end ? `${unitLabel} ${c.page_start}` : `${unitLabel} ${c.page_start}–${c.page_end}`}`
        : "";
      return `<div class="chunk" style="border-left-color:${chunkColor(c.ai_probability)};background:linear-gradient(90deg, ${chunkColor(c.ai_probability)}18, var(--bg) 42%)">
        <div class="ch-head"><span>${esc(t("section"))} ${c.index}${esc(locInfo)}</span><span style="color:${probColor(c.ai_probability)}">${c.ai_probability}%</span></div>
        <div class="muted small">${esc(pick(c.verdict?.label))} • ${c.words || c.tokens} ${esc(t("words"))}</div>
        <div class="ch-ex">${esc(c.excerpt)}</div>
      </div>`;
    })
    .join("");

  const mdlText = r.models
    ? r.models.observer && r.models.performer
      ? `${r.models.observer.split("/").pop()} + ${r.models.performer.split("/").pop()}`
      : r.models.classifier
        ? r.models.classifier.split("/").pop()
        : "—"
    : "—";

  const reasonsHtml =
    r.reasons && r.reasons.length
      ? `<div class="small" style="margin-top:8px"><b>${esc(t("reasons"))}:</b>
          <ul class="bullets">${r.reasons.map((x) => `<li>${esc(pick(x))}</li>`).join("")}</ul></div>`
      : "";

  const heatmapHtml = chunks.length
    ? `<hr>
      <div class="muted small">${esc(t("sectionsTitle"))} (${chunks.length})</div>
      <div class="chunk-map">${chunkMap}</div>
      <div class="chunk-list">${chunkRows}</div>`
    : "";

  return `<div class="res-card">
    ${resTopBarHtml(r, "text")}
    ${topGuardBanner}
    ${docBanner}
    <div class="score-row">
      ${gaugeHtml(r.ai_probability, t("aiProbability"), r.low_confidence)}
      <div>
        <div class="verdict ${vcls}">${esc(pick(r.verdict?.label))}</div>
        <div class="muted small">${esc(t("modelsUsed"))}: ${esc(mdlText)}</div>
        <div class="muted small">${s.total_words || 0} ${esc(t("words"))} • ${esc(fmtDuration(s.elapsed_seconds))}</div>
      </div>
    </div>
    ${fusionPillsHtml(r)}
    ${dualLmSignalsHtml(r.signals)}
    ${reasonsHtml}
    ${warningsHtml(r.warnings)}
    ${heatmapHtml}
    <p class="disclaimer">${esc(t("disclaimer"))}</p>
  </div>
  ${renderForensicEvidenceCard(r.forensic_evidence)}
  ${renderEmbeddedImagesCard(r.embedded_images)}`;
}

/* ------------------------------------------------------------------ 2. Image Forensics */
function renderImageResult(r, originalUrl) {
  const isUi = Boolean(r.is_screenshot_or_ui);
  const vlmUsed = Boolean(r.vlm && r.vlm.used);
  const isLowResUncertain = Boolean(r.low_resolution && !vlmUsed && r.low_confidence);
  const vcls = isUi || isLowResUncertain ? "unsure" : verdictClass(r.verdict?.key);
  const p = isUi || isLowResUncertain ? null : (r.ai_probability ?? r.ai_signal_score);

  let topBanner = "";
  if (isUi || r.screenshot_warning) {
    topBanner = guardBannerHtml(
      "ui",
      "uiGuardTitle",
      r.screenshot_warning || (r.warnings && r.warnings[0] && r.warnings[0].label)
    );
  } else if (r.low_resolution_warning) {
    topBanner = guardBannerHtml("warn", "lowResGuardTitle", r.low_resolution_warning);
  } else if (r.low_confidence && r.warnings && r.warnings.length) {
    topBanner = guardBannerHtml("warn", "inputGuardTitle", r.warnings[0].label);
  }

  const cropPill =
    r.letterbox_crop && r.letterbox_crop.cropped
      ? `<div><span class="latex-pill">${esc(
          t("letterboxBadge", {
            w: r.letterbox_crop.cropped_size[0],
            h: r.letterbox_crop.cropped_size[1],
          })
        )}</span></div>`
      : "";

  const sigs =
    r.metadata && r.metadata.ai_signatures && r.metadata.ai_signatures.length
      ? r.metadata.ai_signatures
          .map((s) => `<span class="sig" title="${esc(s.snippet)}">${esc(s.keyword)} ← ${esc(s.source)}</span>`)
          .join("")
      : `<span class="muted">${esc(t("noSignatures"))}</span>`;

  const cam =
    r.metadata && r.metadata.camera_detected
      ? esc(
          Object.entries(r.metadata.camera)
            .slice(0, 4)
            .map(([k, v]) => `${k}: ${v}`)
            .join(" • ")
        )
      : `<span class="muted">${esc(t("none"))}</span>`;

  const elaRow = r.ela
    ? `<dt>${esc(t("elaLabel"))}</dt><dd>${r.ela.ela_mean} / ${r.ela.regional_contrast}×</dd>`
    : "";

  return `<div class="res-card">
    ${resTopBarHtml(r, "image")}
    <p class="res-title">🖼️ ${esc(t("imageForensics"))}</p>
    ${renderVlmCard(r.vlm)}
    ${topBanner}
    ${cropPill}
    <div class="score-row">
      ${gaugeHtml(p, t("aiProbability"), r.low_confidence || isUi || isLowResUncertain)}
      <div>
        <div class="verdict ${vcls}">${esc(pick(r.verdict?.label))}</div>
        <div class="muted small">${r.image.width}×${r.image.height} • ${esc(r.image.format || "?")} • ${(r.image.size_bytes / 1024).toFixed(0)} KB</div>
      </div>
    </div>
    ${fusionPillsHtml(r)}
    <div class="img-pair">
      <figure><img src="${esc(originalUrl || "")}" alt="original"><figcaption>${esc(t("original"))}</figcaption></figure>
      <figure><img src="data:image/png;base64,${r.spectrum_png_base64}" alt="spectrum" title="${esc(t("spectrumTip"))}"><figcaption>${esc(t("spectrum"))}</figcaption></figure>
    </div>
    <dl class="kv">
      <dt>${esc(t("hfRatio"))}</dt><dd>${r.fft.hf_energy_percent}%</dd>
      <dt>${esc(t("spikes"))}</dt><dd>${r.fft.spectral_spikes}</dd>
      ${elaRow}
      <dt>${esc(t("cameraMeta"))}</dt><dd>${cam}</dd>
    </dl>
    <div class="small"><b>${esc(t("aiSignatures"))}:</b><br>${sigs}</div>
    <div class="small" style="margin-top:8px"><b>${esc(t("reasons"))}:</b>
      <ul class="bullets">${(r.reasons || []).map((x) => `<li>${esc(pick(x))}</li>`).join("")}</ul></div>
    ${warningsHtml(r.warnings)}
    <p class="disclaimer">${esc(t("disclaimer"))}</p>
  </div>`;
}

/* ------------------------------------------------------------------ 3. Multi-Language Code Forensics */
function lineBgStyle(aiLike) {
  const p = Math.max(0, Math.min(1, Number(aiLike) || 0));
  const pct = Math.round(p * 100);
  if (pct >= 60) {
    const a = (0.12 + 0.22 * ((pct - 60) / 40)).toFixed(3);
    return { border: "#f85149", bg: `rgba(248,81,73,${a})`, fg: "#ff9b96", pct };
  }
  if (pct >= 35) {
    return { border: "#d29922", bg: "rgba(210,153,34,0.12)", fg: "#f0d18a", pct };
  }
  return { border: "#3fb950", bg: "rgba(63,185,80,0.10)", fg: "#7ee787", pct };
}

function renderCodeResult(r) {
  const badgeCls = r.mode === "fast" ? "fast" : "max";
  const badgeIco = r.mode === "fast" ? "⚡ " : "🎯 ";
  const m = r.metrics || {};
  const p = r.ai_probability;
  const vcls = verdictClass(r.verdict?.key);

  const linesHtml = (r.line_scores || [])
    .map((ls) => {
      const st = lineBgStyle(ls.ai_likelihood);
      return `<div class="hm-line" style="border-left-color:${st.border};background:${st.bg}">
        <span class="hm-no">${ls.line}</span>
        <span class="hm-pct" style="color:${st.fg}">${r.low_confidence ? "—" : st.pct + "%"}</span>
        <span class="hm-txt">${esc(ls.text || " ")}</span>
      </div>`;
    })
    .join("");

  const mdlName = r.models
    ? `${r.models.observer.split("/").pop()} + ${r.models.performer.split("/").pop()}`
    : "—";

  return `<div class="res-card">
    ${resTopBarHtml(r, "code")}
    <p class="res-title">💻 ${esc(t("codeForensicsTitle"))}</p>
    <div class="score-row">
      ${gaugeHtml(p, t("aiProbability"), r.low_confidence)}
      <div>
        <div class="verdict ${vcls}">${esc(pick(r.verdict?.label))}</div>
        <div class="muted small">${esc(t("detectedLang"))}: <b>${esc(r.language_name || r.language)}</b></div>
        <div class="muted small">${esc(mdlName)} • ${m.token_count || 0} token</div>
      </div>
    </div>
    ${fusionPillsHtml(r)}
    ${dualLmSignalsHtml(r.signals)}
    <div class="small" style="margin-top:8px"><b>${esc(t("reasons"))}:</b>
      <ul class="bullets">${(r.reasons || []).map((x) => `<li>${esc(pick(x))}</li>`).join("")}</ul></div>
    ${warningsHtml(r.warnings)}
    <hr>
    <div class="small"><b>${esc(t("lineHeatmapTitle"))}</b></div>
    <div class="code-heatmap">${linesHtml}</div>
    <hr>
    <details class="chunks">
      <summary class="small">${esc(t("metrics"))}</summary>
      <dl class="kv">
        <dt>${esc(t("loc"))}</dt><dd>${m.lines_of_code ?? 0}</dd>
        <dt>${esc(t("commentRatio"))}</dt><dd>${((m.comment_ratio || 0) * 100).toFixed(1)}%</dd>
        ${m.docstring_coverage != null ? `<dt>${esc(t("docCoverage"))}</dt><dd>${(m.docstring_coverage * 100).toFixed(0)}%</dd>` : ""}
        <dt>${esc(t("avgIdent"))}</dt><dd>${m.avg_identifier_length ?? 0}</dd>
        <dt>${esc(t("entropy"))}</dt><dd>${m.naming_entropy_per_name ?? 0}</dd>
        <dt>${esc(t("styleMix"))}</dt><dd>snake ${m.style_counts?.snake_case ?? 0} / camel ${m.style_counts?.camelCase ?? 0} (${esc(m.style_mixed ? t("mixedYes") : t("mixedNo"))})</dd>
      </dl>
    </details>
    <p class="disclaimer">${esc(t("disclaimer"))}</p>
  </div>`;
}

function renderGitHubResult(r) {
  const vcls = verdictClass(r.verdict?.key);
  const repo = r.repo || {};
  const cm = r.commit_metrics || {};
  const cn = r.code_neural_score != null ? `${r.code_neural_score}%` : "—";
  const cp = r.process_forensic_score != null ? `${r.process_forensic_score}%` : "—";

  const susp = r.suspicious_commits || [];
  const suspHtml = susp.length
    ? `<div class="gh-commit-list">${susp
        .map(
          (sc) => `<div class="gh-commit">
            <div class="row between">
              <code style="font-weight:700">${esc(sc.sha)}</code>
              <span class="page-badge">+${sc.additions} / -${sc.deletions}</span>
            </div>
            <div style="font-weight:600;margin:3px 0">${esc(sc.message)}</div>
            <ul class="bullets" style="margin-top:3px">${(sc.reasons || []).map((x) => `<li>${esc(pick(x))}</li>`).join("")}</ul>
          </div>`
        )
        .join("")}</div>`
    : `<div class="muted small" style="margin-top:4px">${esc(t("noSuspiciousCommits"))}</div>`;

  const files = r.analyzed_files || [];
  const filesHtml = files.length
    ? `<hr>
      <div class="small"><b>${esc(t("sampledRepoFilesTitle"))} (${files.length})</b></div>
      <div class="gh-commit-list">${files
        .map(
          (af) => `<div class="chunk" style="border-left-color:${chunkColor(af.ai_probability)}">
            <div class="ch-head"><span class="mono">${esc(af.path)}</span><span style="color:${probColor(af.ai_probability)}">${af.ai_probability}%</span></div>
            <div class="muted small">${esc(af.language)} • ${af.lines_of_code} LOC • Binoculars: ${af.binoculars_ratio ?? "—"}</div>
          </div>`
        )
        .join("")}</div>`
    : "";

  return `<div class="res-card">
    ${resTopBarHtml(r, "github")}
    <p class="res-title">🐙 ${esc(t("githubForensicsTitle"))}</p>
    <div class="score-row">
      ${gaugeHtml(r.ai_probability, t("aiProbability"), r.low_confidence)}
      <div>
        <div class="verdict ${vcls}">${esc(pick(r.verdict?.label))}</div>
        <div class="small" style="font-weight:700">${esc(repo.full_name || "")}</div>
        <div class="muted small">${esc(repo.primary_language || "—")} • ⭐ ${repo.stars ?? 0} • ${esc(fmtDuration(r.elapsed_seconds))}</div>
      </div>
    </div>
    <div class="pill-grid">
      <div class="pill-stat"><span>${esc(t("codeNeuralPill"))}</span><b>${esc(cn)}</b></div>
      <div class="pill-stat"><span>${esc(t("commitProcessPill"))}</span><b>${esc(cp)}</b></div>
    </div>
    <dl class="kv">
      <dt>${esc(t("commitsAnalyzedLabel"))}</dt><dd>${cm.commits_fetched ?? 0}</dd>
      <dt>${esc(t("addDelLabel"))}</dt><dd>+${cm.total_additions ?? 0} / -${cm.total_deletions ?? 0}</dd>
      <dt>${esc(t("singleShotLabel"))}</dt><dd>${cm.single_shot_dumps ?? 0}</dd>
      <dt>${esc(t("velocityBurstsLabel"))}</dt><dd>${cm.velocity_bursts ?? 0}</dd>
    </dl>
    <div class="small" style="margin-top:8px"><b>${esc(t("suspiciousCommitsTitle"))} (${susp.length}):</b>${suspHtml}</div>
    ${filesHtml}
    <div class="small" style="margin-top:8px"><b>${esc(t("reasons"))}:</b>
      <ul class="bullets">${(r.reasons || []).map((x) => `<li>${esc(pick(x))}</li>`).join("")}</ul></div>
    ${warningsHtml(r.warnings)}
    <p class="disclaimer">${esc(t("disclaimer"))}</p>
  </div>`;
}

/* ------------------------------------------------------------------ 4. Audio Deepfake Forensics */
function renderAudioResult(r) {
  const badgeCls = r.mode === "fast" ? "fast" : "max";
  const badgeIco = r.mode === "fast" ? "⚡ " : "🎯 ";
  const vcls = verdictClass(r.verdict?.key);
  const ac = r.acoustic || {};

  const segHtml =
    r.segments && r.segments.length
      ? `<hr><div class="small"><b>${esc(t("audioSegments"))}</b></div>
        <div class="seg-bars">${r.segments
          .map(
            (s) => `<div class="seg-row">
              <span class="muted">${s.start_sec}–${s.end_sec}s</span>
              <div class="seg-track"><i style="width:${s.deepfake_probability}%;background:${probColor(s.deepfake_probability)}"></i></div>
              <b style="text-align:right;color:${probColor(s.deepfake_probability)}">${s.deepfake_probability}%</b>
            </div>`
          )
          .join("")}</div>`
      : "";

  return `<div class="res-card">
    ${resTopBarHtml(r, "audio")}
    <p class="res-title">🎙️ ${esc(t("melTitle"))}</p>
    <div class="score-row">
      ${gaugeHtml(r.ai_probability, t("aiProbability"), r.low_confidence)}
      <div>
        <div class="verdict ${vcls}">${esc(pick(r.verdict?.label))}</div>
        <div class="muted small">${esc(t("durationLabel"))}: ${r.duration_seconds}s • ${ac.native_sample_rate || 16000} Hz</div>
        ${r.model ? `<div class="muted small">${esc(r.model.repo_id.split("/").pop())}</div>` : ""}
      </div>
    </div>
    ${fusionPillsHtml(r)}
    <img class="mel-img" src="data:image/png;base64,${r.mel_spectrogram_png_base64}" alt="Mel-Spectrogram" />
    <dl class="kv">
      <dt>${esc(t("hfCutoffLabel"))} (&gt;${((ac.hf_cutoff_hz || 8000) / 1000).toFixed(1)} kHz)</dt><dd>${ac.hf_cutoff_percent ?? 0}%</dd>
      <dt>${esc(t("flatnessLabel"))}</dt><dd>${ac.spectral_flatness ?? 0}</dd>
      <dt>${esc(t("zcrVarLabel"))}</dt><dd>${ac.zcr_variance ?? 0}</dd>
    </dl>
    ${segHtml}
    <div class="small" style="margin-top:8px"><b>${esc(t("reasons"))}:</b>
      <ul class="bullets">${(r.reasons || []).map((x) => `<li>${esc(pick(x))}</li>`).join("")}</ul></div>
    ${warningsHtml(r.warnings)}
    <p class="disclaimer">${esc(t("disclaimer"))}</p>
  </div>`;
}

/* ------------------------------------------------------------------ 5. Video Deepfake Forensics */
function renderVideoResult(r) {
  const badgeCls = r.mode === "fast" ? "fast" : "max";
  const badgeIco = r.mode === "fast" ? "⚡ " : "🎯 ";
  const vcls = verdictClass(r.verdict?.key);
  const vmeta = r.video || {};
  const aud = r.audio_track || {};

  const sigs = (vmeta.ai_signatures || []).length
    ? vmeta.ai_signatures
        .map((s) => `<span class="sig">${esc(s.generator)} ← ${esc(s.source)}</span>`)
        .join("")
    : `<span class="muted">${esc(t("noVideoSigs"))}</span>`;

  const audPillVal = aud.available && aud.ai_probability != null ? `${aud.ai_probability}%` : "—";
  const vlmPillHtml =
    r.vlm_semantic_score != null
      ? `<div class="pill-stat"><span>${esc(t("vlmScoreLabel"))}</span><b>${r.vlm_semantic_score}%</b></div>`
      : "";
  const signalPills = `<div class="pill-grid">
    <div class="pill-stat"><span>${esc(t("visualSignalLabel"))}</span><b>${r.visual_ai_probability ?? "—"}%</b></div>
    <div class="pill-stat"><span>${esc(t("audioSignalLabel"))}</span><b>${esc(audPillVal)}</b></div>
    ${vlmPillHtml}
  </div>`;

  const framesHtml = (r.frames || [])
    .map((fr) => {
      const fvcls = verdictClass(fr.verdict?.key);
      const sharpTxt = fr.sharpness_score != null ? `${t("sharpnessLabel")}: ${fr.sharpness_score}` : "";
      return `<div class="emb-item">
        <div class="emb-imgs">
          <img src="data:image/jpeg;base64,${fr.thumbnail_jpeg_base64}" alt="keyframe" />
          <img src="data:image/png;base64,${fr.spectrum_png_base64}" alt="fft" />
        </div>
        <div class="row between">
          <span class="page-badge">⏱️ ${fr.timestamp_sec}s</span>
          <b style="color:${probColor(fr.ai_probability)}">${fr.ai_probability}%</b>
        </div>
        <div class="small ${fvcls}" style="margin-top:3px">${esc(pick(fr.verdict?.label))}</div>
        ${sharpTxt ? `<div class="muted small" style="font-size:10.5px">${esc(sharpTxt)}</div>` : ""}
      </div>`;
    })
    .join("");

  const audioCardHtml = aud.available
    ? `<div class="res-card">
        <p class="res-title">${esc(t("videoAudioTitle"))} (${aud.analyzed_seconds}s)</p>
        <div class="row between small" style="margin-bottom:6px">
          <span class="${verdictClass(aud.verdict?.key)}" style="font-weight:700">${esc(pick(aud.verdict?.label))}</span>
          <b style="color:${probColor(aud.ai_probability)}">${aud.ai_probability}%</b>
        </div>
        ${aud.mel_spectrogram_png_base64 ? `<img class="mel-img" src="data:image/png;base64,${aud.mel_spectrogram_png_base64}" alt="Mel-Spectrogram" />` : ""}
      </div>`
    : `<div class="res-card">
        <p class="res-title">${esc(t("videoAudioTitle"))}</p>
        <div class="muted small">${esc(t("videoNoAudioMsg"))}</div>
      </div>`;

  const smartBadge =
    r.selection_method === "sharpness_and_scene_diversity"
      ? `<div><span class="latex-pill">${esc(t("smartKeyframesBadge"))}</span></div>`
      : "";

  return `<div class="res-card">
    ${resTopBarHtml(r, "video")}
    <p class="res-title">🎬 ${esc(t("videoForensicsTitle"))}</p>
    ${renderVlmCard(r.vlm)}
    ${smartBadge}
    <div class="score-row">
      ${gaugeHtml(r.ai_probability, t("aiProbability"), r.low_confidence)}
      <div>
        <div class="verdict ${vcls}">${esc(pick(r.verdict?.label))}</div>
        <div class="muted small">${vmeta.width || "?"}×${vmeta.height || "?"} • ${vmeta.duration_seconds || 0}s • ${vmeta.fps || 0} fps</div>
        <div class="muted small">${((vmeta.size_bytes || 0) / (1024 * 1024)).toFixed(2)} MB • ${esc(fmtDuration(r.elapsed_seconds))}</div>
      </div>
    </div>
    ${signalPills}
    <div class="small"><b>${esc(t("videoContainerSigs"))}:</b><br>${sigs}</div>
    <div class="small" style="margin-top:8px"><b>${esc(t("reasons"))}:</b>
      <ul class="bullets">${(r.reasons || []).map((x) => `<li>${esc(pick(x))}</li>`).join("")}</ul></div>
    ${warningsHtml(r.warnings)}
    <hr>
    <div class="small"><b>${esc(t("keyframesTitle"))} (${(r.frames || []).length})</b></div>
    <div class="emb-grid">${framesHtml}</div>
    <p class="disclaimer">${esc(t("disclaimer"))}</p>
  </div>
  ${audioCardHtml}`;
}

/* ------------------------------------------------------------------ Progress card */
function progressHtml(job, mode) {
  let label, pct = 0, indeterminate = false;
  if (!job || job.status === "queued") {
    label = t("stQueued");
    indeterminate = true;
  } else if (job.status === "loading_models" || job.status === "extracting") {
    label = job.stage_label ? pick(job.stage_label) : t("stLoading");
    indeterminate = true;
  } else {
    const stg = job.stage_label ? pick(job.stage_label) : t("stScanning", { done: job.done, total: job.total });
    label = job.total > 1 ? `${stg} (${job.done}/${job.total})` : stg;
    pct = job.percent || 0;
    if (pct <= 0) indeterminate = true;
  }
  const meta = [];
  if (job) {
    meta.push(t("elapsed", { t: fmtDuration(job.elapsed_seconds) }));
    if (job.eta_seconds != null) meta.push(t("eta", { t: fmtDuration(job.eta_seconds) }));
  }
  const banner =
    mode === "max"
      ? `<div class="deep-note"><b>${esc(t("deepScanTitle"))}</b>${esc(t("deepScanBody"))}</div>`
      : `<div class="muted small" style="margin-top:6px">${esc(t("fastScanTitle"))}</div>`;

  return `<div class="progress-card">
    <div class="progress-top"><span>${esc(label)}</span><span class="muted small">${indeterminate ? "" : pct + "%"}</span></div>
    <div class="bar ${indeterminate ? "indeterminate" : ""}"><i style="width:${pct}%"></i></div>
    <div class="row between" style="margin-top:8px">
      <span class="muted small">${esc(meta.join(" • "))}</span>
      <button class="btn ghost small-btn btn-cancel-job" type="button">${esc(t("cancel"))}</button>
    </div>
    ${banner}
  </div>`;
}
