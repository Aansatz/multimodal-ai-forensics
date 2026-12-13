const API_BASE = "http://127.0.0.1:8000";

class ApiError extends Error {
  constructor(payload, status) {
    super(payload?.detail || "error");
    this.payload = payload; // {key, label:{tr,en}, detail}
    this.status = status;
  }
  /** Localized message resolved at display time. */
  localized() {
    const lbl = this.payload && this.payload.label ? pick(this.payload.label) : t("errGeneric");
    const d = this.payload && this.payload.detail ? ` (${this.payload.detail})` : "";
    return lbl + d;
  }
}

async function apiFetch(path, options = {}) {
  let res;
  try {
    res = await fetch(API_BASE + path, options);
  } catch (e) {
    if (e.name === "AbortError") throw e;
    throw new ApiError({ key: "network", label: { tr: I18N.tr.errNetwork, en: I18N.en.errNetwork } }, 0);
  }
  let body = null;
  try { body = await res.json(); } catch (_) { /* empty body */ }
  if (!res.ok) {
    let payload = body && body.detail;
    if (!payload || typeof payload !== "object" || !payload.label) {
      payload = { key: "unknown", label: { tr: I18N.tr.errGeneric, en: I18N.en.errGeneric },
                  detail: typeof payload === "string" ? payload : JSON.stringify(payload || "").slice(0, 200) };
    }
    throw new ApiError(payload, res.status);
  }
  return body;
}

const postJson = (path, data, extraHeaders = {}) => apiFetch(path, {
  method: "POST",
  headers: { "Content-Type": "application/json", ...extraHeaders },
  body: JSON.stringify(data),
});

function postFile(path, blob, filename, fields = {}, extraHeaders = {}) {
  const fd = new FormData();
  fd.append("file", blob, filename);
  for (const [k, v] of Object.entries(fields)) {
    if (v !== undefined && v !== null) fd.append(k, String(v));
  }
  return apiFetch(path, { method: "POST", headers: { ...extraHeaders }, body: fd });
}

/** Start an async backend job and poll until it finishes. */
async function runJob(startFn, { onProgress, signal } = {}) {
  const started = await startFn();
  const id = started.job_id;
  let cancelSent = false;
  for (;;) {
    if (signal && signal.aborted && !cancelSent) {
      cancelSent = true;
      fetch(`${API_BASE}/jobs/${id}`, { method: "DELETE" }).catch(() => {});
      throw new DOMException("cancelled", "AbortError");
    }
    const job = await apiFetch(`/jobs/${id}`);
    if (onProgress) onProgress(job);
    if (job.status === "done") return job.result;
    if (job.status === "cancelled") throw new DOMException("cancelled", "AbortError");
    if (job.status === "error") throw new ApiError(job.error, 500);
    await new Promise((r) => setTimeout(r, 700));
  }
}

async function checkHealth() {
  try {
    const ctrl = new AbortController();
    const to = setTimeout(() => ctrl.abort(), 2500);
    const res = await fetch(`${API_BASE}/health`, { signal: ctrl.signal });
    clearTimeout(to);
    return res.ok ? await res.json() : null;
  } catch (_) {
    return null;
  }
}
