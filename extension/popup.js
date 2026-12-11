const captureButton = document.getElementById("capture");
const statusElement = document.getElementById("status");

function setStatus(message, kind = "") {
  statusElement.textContent = message;
  statusElement.className = "status " + kind;
}

async function postCaptureToLocalApp(dataUrl, tab, platform) {
  const imageResponse = await fetch(dataUrl);
  const imageBlob = await imageResponse.blob();
  const form = new FormData();
  form.append("file", imageBlob, "visible-tab.jpg");

  const extractResponse = await fetch("http://127.0.0.1:8000/api/extract", {
    method: "POST",
    body: form
  });
  const extraction = await extractResponse.json();
  if (!extractResponse.ok) throw new Error(extraction.detail || "Local OCR failed.");

  const blocks = extraction.blocks.map(block => ({
    ...block,
    role: "other",
    parent_id: null
  }));
  const recordResponse = await fetch("http://127.0.0.1:8000/api/records", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      platform,
      source_url: typeof tab.url === "string" ? tab.url.slice(0, 2048) : null,
      screenshot_id: extraction.screenshot_id,
      post_caption: "",
      hashtags: [],
      blocks
    })
  });
  const record = await recordResponse.json();
  if (!recordResponse.ok) throw new Error(record.detail || "Could not save the draft record.");

  return { recordId: record.record_id, blockCount: extraction.blocks.length };
}

captureButton.addEventListener("click", async () => {
  captureButton.disabled = true;
  setStatus("Capturing the visible tab…");
  try {
    const tabs = await chrome.tabs.query({ active: true, lastFocusedWindow: true });
    const tab = tabs[0];
    if (!tab || typeof tab.windowId !== "number") throw new Error("No active browser tab was found.");

    const dataUrl = await chrome.tabs.captureVisibleTab(tab.windowId, {
      format: "jpeg",
      quality: 88
    });
    const result = await postCaptureToLocalApp(
      dataUrl,
      tab,
      document.getElementById("platform").value
    );
    setStatus(
      "Draft saved. " + result.blockCount + " text regions detected. Record: " +
      result.recordId.slice(0, 8) + ". Open the app to review and classify them.",
      "success"
    );
  } catch (error) {
    const message = error.message || "Capture failed.";
    const offline = message.includes("Failed to fetch");
    setStatus(
      offline
        ? "Could not reach the local app. Start it at http://127.0.0.1:8000 and try again."
        : message,
      "error"
    );
  } finally {
    captureButton.disabled = false;
  }
});
