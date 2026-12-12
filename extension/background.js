/* Service worker: opens the side panel, injects the selection overlay and captures the tab. */
const enablePanelOnClick = () =>
  chrome.sidePanel.setPanelBehavior({ openPanelOnActionClick: true }).catch(() => {});

enablePanelOnClick();
chrome.runtime.onInstalled.addListener(enablePanelOnClick);
chrome.runtime.onStartup.addListener(enablePanelOnClick);

async function captureTab(windowId) {
  return chrome.tabs.captureVisibleTab(windowId ?? chrome.windows.WINDOW_ID_CURRENT, { format: "png" });
}

chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  switch (msg && msg.type) {
    case "START_SELECTION": {
      (async () => {
        try {
          await chrome.scripting.executeScript({ target: { tabId: msg.tabId }, files: ["overlay.js"] });
          sendResponse({ ok: true });
        } catch (e) {
          sendResponse({ ok: false, error: String(e && e.message || e) });
        }
      })();
      return true;
    }
    case "CAPTURE_VISIBLE": {
      (async () => {
        try {
          const dataUrl = await captureTab(msg.windowId);
          sendResponse({ ok: true, dataUrl });
        } catch (e) {
          sendResponse({ ok: false, error: String(e && e.message || e) });
        }
      })();
      return true;
    }
    case "SELECTION_DONE": {
      // sent by overlay.js after it removed itself from the page
      (async () => {
        try {
          const dataUrl = await captureTab(sender.tab && sender.tab.windowId);
          chrome.runtime.sendMessage({ type: "CAPTURED", dataUrl, rect: msg.rect, viewport: msg.viewport }).catch(() => {});
        } catch (e) {
          chrome.runtime.sendMessage({ type: "CAPTURE_ERROR", error: String(e && e.message || e) }).catch(() => {});
        }
      })();
      return false;
    }
    case "SELECTION_VISIBLE": {
      (async () => {
        try {
          const dataUrl = await captureTab(sender.tab && sender.tab.windowId);
          chrome.runtime.sendMessage({ type: "CAPTURED", dataUrl, rect: null, viewport: msg.viewport }).catch(() => {});
        } catch (e) {
          chrome.runtime.sendMessage({ type: "CAPTURE_ERROR", error: String(e && e.message || e) }).catch(() => {});
        }
      })();
      return false;
    }
    case "SELECTION_CANCELLED": {
      chrome.runtime.sendMessage({ type: "CAPTURE_CANCELLED" }).catch(() => {});
      return false;
    }
    default:
      return false;
  }
});
