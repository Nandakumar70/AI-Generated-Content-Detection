const VERIFY_URLS = [
  "http://127.0.0.1:8000/verify-url",
  "http://localhost:8000/verify-url"
];

function renderState(entry) {
  const emptyEl = document.getElementById("emptyState");
  const loadEl = document.getElementById("loadingState");
  const errEl = document.getElementById("errorState");
  const resEl = document.getElementById("resultCard");

  emptyEl.classList.add("hidden");
  loadEl.classList.add("hidden");
  errEl.classList.add("hidden");
  resEl.classList.add("hidden");

  if (!entry) {
    emptyEl.classList.remove("hidden");
    return;
  }

  if (entry.status === "loading") {
    loadEl.classList.remove("hidden");
    return;
  }

  if (entry.status === "error") {
    document.getElementById("errorText").textContent = entry.error || "Verification failed.";
    errEl.classList.remove("hidden");
    return;
  }

  const r = entry.result;
  if (!r) {
    emptyEl.classList.remove("hidden");
    return;
  }

  const isAI = /ai|fake|generated/i.test(r.prediction || "");
  const verdictBox = document.getElementById("verdictBox");
  const verdictTag = document.getElementById("verdictTag");

  verdictBox.className = `verdict-box ${isAI ? "verdict-ai" : "verdict-real"}`;
  verdictTag.style.color = isAI ? "#e11d48" : "#059669";
  verdictTag.textContent = r.mode === "text" ? "Highlighted Text Analysis" : "Image URL Analysis";
  document.getElementById("verdictTitle").textContent = r.prediction || "--";
  document.getElementById("verdictConf").textContent = `Confidence: ${r.confidence_score ?? "--"}%`;

  const realPct = typeof r.real_probability === "number" ? r.real_probability : 0;
  const aiPct = typeof r.ai_probability === "number" ? r.ai_probability : 0;
  document.getElementById("realLabel").textContent = `Real: ${realPct}%`;
  document.getElementById("aiLabel").textContent = `AI: ${aiPct}%`;
  document.getElementById("realBar").style.width = `${Math.max(0, Math.min(100, realPct))}%`;
  document.getElementById("aiBar").style.width = `${Math.max(0, Math.min(100, aiPct))}%`;

  const ocrEl = document.getElementById("ocrSnippet");
  if (r.has_text && r.text_prediction) {
    ocrEl.textContent = `Embedded Text: ${r.text_prediction} (${r.text_confidence}%)`;
    ocrEl.classList.remove("hidden");
  } else {
    ocrEl.classList.add("hidden");
  }

  const heatmapWrap = document.getElementById("heatmapWrap");
  if (r.xai_heatmap_base64) {
    document.getElementById("heatmapImg").src = `data:image/png;base64,${r.xai_heatmap_base64}`;
    heatmapWrap.classList.remove("hidden");
  } else {
    heatmapWrap.classList.add("hidden");
  }

  resEl.classList.remove("hidden");
}

async function verifyManualUrl() {
  const input = document.getElementById("manualUrlInput");
  const url = input.value.trim();
  if (!url) return;

  renderState({ status: "loading" });

  let lastErr = null;
  for (const endpoint of VERIFY_URLS) {
    try {
      const resp = await fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image_url: url })
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
      const entry = { status: "done", timestamp: Date.now(), result: data };
      await chrome.storage.local.set({ veritasLastResult: entry });
      renderState(entry);
      return;
    } catch (err) {
      lastErr = err;
    }
  }

  renderState({
    status: "error",
    error: lastErr ? lastErr.message : "Could not reach VERITASAI backend."
  });
}

document.addEventListener("DOMContentLoaded", async () => {
  const stored = await chrome.storage.local.get("veritasLastResult");
  renderState(stored.veritasLastResult || null);

  document.getElementById("manualVerifyBtn").addEventListener("click", verifyManualUrl);
  document.getElementById("manualUrlInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter") verifyManualUrl();
  });

  chrome.storage.onChanged.addListener((changes, area) => {
    if (area === "local" && changes.veritasLastResult) {
      renderState(changes.veritasLastResult.newValue);
    }
  });
});
