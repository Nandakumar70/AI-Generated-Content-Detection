const MENU_ID = "verify-with-veritasai";
const API_ENDPOINTS = [
  "http://127.0.0.1:8000/verify-url",
  "http://localhost:8000/verify-url"
];

chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.removeAll(() => {
    chrome.contextMenus.create({
      id: MENU_ID,
      title: "Verify with VERITASAI",
      contexts: ["image", "selection"]
    });
  });
});

async function callVerifyApi(payload) {
  let lastErr = null;
  for (const url of API_ENDPOINTS) {
    try {
      const resp = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        throw new Error(data.detail || `HTTP ${resp.status}`);
      }
      return data;
    } catch (err) {
      lastErr = err;
    }
  }
  throw lastErr || new Error("Could not reach VERITASAI backend at http://127.0.0.1:8000.");
}

async function renderOverlayInTab(tabId, state) {
  if (!tabId || tabId < 0) return;
  try {
    await chrome.scripting.executeScript({
      target: { tabId },
      args: [state],
      func: (overlayState) => {
        const ROOT_ID = "veritasai-in-tab-card";
        let host = document.getElementById(ROOT_ID);
        if (!host) {
          host = document.createElement("div");
          host.id = ROOT_ID;
          host.style.cssText = [
            "position:fixed",
            "top:16px",
            "right:16px",
            "width:340px",
            "max-width:calc(100vw - 32px)",
            "z-index:2147483647",
            "font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Inter,Roboto,sans-serif",
            "box-shadow:0 20px 40px rgba(15,23,42,0.28)",
            "border-radius:14px",
            "overflow:hidden",
            "background:#ffffff",
            "border:1px solid #cbd5e1",
            "color:#0f172a"
          ].join(";");
          document.documentElement.appendChild(host);
        }

        const esc = (s) => String(s || "")
          .replace(/&/g, "&amp;")
          .replace(/</g, "&lt;")
          .replace(/>/g, "&gt;")
          .replace(/"/g, "&quot;");

        if (overlayState.status === "loading") {
          host.innerHTML = `
            <div style="background:#0f172a;color:#fff;padding:10px 14px;display:flex;align-items:center;justify-content:space-between;">
              <span style="font-size:12px;font-weight:700;letter-spacing:0.02em;">VERITASAI Inspector</span>
              <button id="veritasai-close-btn" style="background:none;border:none;color:#94a3b8;font-size:16px;cursor:pointer;line-height:1;">&times;</button>
            </div>
            <div style="padding:18px 14px;font-size:12px;color:#334155;display:flex;align-items:center;gap:10px;">
              <span style="width:14px;height:14px;border:2px solid #cbd5e1;border-top-color:#0f172a;border-radius:50%;display:inline-block;animation:veritas-spin 0.8s linear infinite;"></span>
              <span>Running CLIP-ViT &amp; Attention Rollout analysis...</span>
            </div>
            <style>@keyframes veritas-spin{to{transform:rotate(360deg)}}</style>
          `;
          document.getElementById("veritasai-close-btn").onclick = () => host.remove();
          return;
        }

        if (overlayState.status === "error") {
          host.innerHTML = `
            <div style="background:#9f1239;color:#fff;padding:10px 14px;display:flex;align-items:center;justify-content:space-between;">
              <span style="font-size:12px;font-weight:700;">VERITASAI Error</span>
              <button id="veritasai-close-btn" style="background:none;border:none;color:#fecdd3;font-size:16px;cursor:pointer;line-height:1;">&times;</button>
            </div>
            <div style="padding:14px;font-size:12px;color:#881337;line-height:1.45;">
              ${esc(overlayState.error)}
            </div>
          `;
          document.getElementById("veritasai-close-btn").onclick = () => host.remove();
          return;
        }

        const r = overlayState.result || {};
        const isAI = /ai|fake|generated/i.test(r.prediction || "");
        const accent = isAI ? "#e11d48" : "#059669";
        const bgTint = isAI ? "#fff1f2" : "#ecfdf5";
        const borderTint = isAI ? "#fecdd3" : "#a7f3d0";
        const realPct = typeof r.real_probability === "number" ? r.real_probability : (isAI ? (100 - r.confidence_score) : r.confidence_score);
        const aiPct = typeof r.ai_probability === "number" ? r.ai_probability : (isAI ? r.confidence_score : (100 - r.confidence_score));

        const heatmapHtml = r.xai_heatmap_base64
          ? `
            <div style="margin-top:10px;">
              <div style="font-size:10px;font-weight:700;color:#475569;text-transform:uppercase;letter-spacing:0.04em;margin-bottom:5px;">
                CLIP-ViT Attention Rollout (XAI)
              </div>
              <img src="data:image/png;base64,${esc(r.xai_heatmap_base64)}" alt="Attention Rollout Heatmap"
                style="width:100%;max-height:210px;object-fit:contain;border-radius:8px;background:#020617;border:1px solid #e2e8f0;" />
            </div>
          `
          : "";

        const ocrHtml = r.has_text && r.text_prediction
          ? `<div style="margin-top:8px;padding:7px 9px;border-radius:8px;background:#f8fafc;border:1px solid #e2e8f0;font-size:11px;color:#334155;">
               <strong>Embedded Text:</strong> ${esc(r.text_prediction)} (${esc(r.text_confidence)}%)
             </div>`
          : "";

        host.innerHTML = `
          <div style="background:#0f172a;color:#fff;padding:10px 14px;display:flex;align-items:center;justify-content:space-between;">
            <span style="font-size:12px;font-weight:700;letter-spacing:0.02em;">VERITASAI Forensic Verdict</span>
            <button id="veritasai-close-btn" style="background:none;border:none;color:#94a3b8;font-size:16px;cursor:pointer;line-height:1;">&times;</button>
          </div>
          <div style="padding:13px 14px;">
            <div style="padding:10px 12px;border-radius:10px;background:${bgTint};border:1px solid ${borderTint};">
              <div style="font-size:10px;font-weight:700;text-transform:uppercase;letter-spacing:0.05em;color:${accent};">
                ${r.mode === "text" ? "Linguistic Inspection" : "Visual + XAI Inspection"}
              </div>
              <div style="font-size:15px;font-weight:800;color:#0f172a;margin-top:2px;">
                ${esc(r.prediction)}
              </div>
              <div style="font-size:11px;color:#475569;margin-top:2px;">
                Confidence: <strong>${esc(r.confidence_score)}%</strong>
              </div>
            </div>

            <div style="margin-top:10px;">
              <div style="display:flex;justify-content:space-between;font-size:11px;font-weight:600;margin-bottom:4px;">
                <span style="color:#059669;">Real: ${esc(realPct)}%</span>
                <span style="color:#e11d48;">AI: ${esc(aiPct)}%</span>
              </div>
              <div style="width:100%;height:8px;border-radius:999px;background:#e2e8f0;overflow:hidden;display:flex;">
                <div style="width:${Math.max(0, Math.min(100, realPct))}%;background:#10b981;"></div>
                <div style="width:${Math.max(0, Math.min(100, aiPct))}%;background:#f43f5e;"></div>
              </div>
            </div>

            ${ocrHtml}
            ${heatmapHtml}

            <div style="margin-top:10px;display:flex;justify-content:space-between;align-items:center;font-size:10px;color:#64748b;">
              <span>${esc(r.xai_method || "RoBERTa + Heuristics")}</span>
              <a href="http://127.0.0.1:8000" target="_blank" style="color:#2563eb;text-decoration:none;font-weight:600;">Dashboard &rarr;</a>
            </div>
          </div>
        `;
        document.getElementById("veritasai-close-btn").onclick = () => host.remove();
      }
    });
  } catch (_) {
    // Restricted pages (chrome://, Chrome Web Store) forbid script injection; popup.html still shows stored result
  }
}

chrome.contextMenus.onClicked.addListener(async (info, tab) => {
  if (info.menuItemId !== MENU_ID) return;

  const payload = info.srcUrl
    ? { image_url: info.srcUrl }
    : info.selectionText
      ? { text: info.selectionText }
      : null;

  if (!payload) return;

  const tabId = tab && tab.id ? tab.id : null;
  await chrome.storage.local.set({
    veritasLastResult: { status: "loading", timestamp: Date.now(), payload }
  });
  chrome.action.setBadgeText({ text: "..." });
  chrome.action.setBadgeBackgroundColor({ color: "#334155" });

  await renderOverlayInTab(tabId, { status: "loading" });

  try {
    const result = await callVerifyApi(payload);
    const isAI = /ai|fake|generated/i.test(result.prediction || "");

    await chrome.storage.local.set({
      veritasLastResult: { status: "done", timestamp: Date.now(), result }
    });
    chrome.action.setBadgeText({ text: isAI ? "AI" : "REAL" });
    chrome.action.setBadgeBackgroundColor({ color: isAI ? "#e11d48" : "#059669" });

    await renderOverlayInTab(tabId, { status: "done", result });
  } catch (err) {
    const errMsg = err && err.message ? err.message : "Verification failed.";
    await chrome.storage.local.set({
      veritasLastResult: { status: "error", timestamp: Date.now(), error: errMsg }
    });
    chrome.action.setBadgeText({ text: "ERR" });
    chrome.action.setBadgeBackgroundColor({ color: "#b91c1c" });

    await renderOverlayInTab(tabId, { status: "error", error: errMsg });
  }
});
