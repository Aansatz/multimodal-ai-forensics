/* Manifest V3 CSP-safe printable PDF helper (`script-src 'self'`). */
(async function () {
  try {
    const data = await chrome.storage.local.get(["last_printable_report_html"]);
    const html = data && data.last_printable_report_html;
    if (!html) {
      document.getElementById("reportMount").textContent = "No report found to print.";
      return;
    }
    const parsed = new DOMParser().parseFromString(html, "text/html");
    document.title = parsed.title || document.title;
    parsed.querySelectorAll("style").forEach((st) => document.head.appendChild(st.cloneNode(true)));
    document.body.innerHTML = parsed.body.innerHTML;
    setTimeout(() => window.print(), 350);
  } catch (err) {
    document.body.textContent = "Print view error: " + (err && err.message ? err.message : String(err));
  }
})();
