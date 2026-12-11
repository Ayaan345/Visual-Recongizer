# Visual Recognizer Capture extension

A small Manifest V3 Chrome extension for **manual, one-shot capture** of the currently visible browser tab. It sends the screenshot to the local Visual Recognizer API, runs OCR, and saves a draft record whose semantic roles remain unconfirmed.

## Install

1. Start Visual Recognizer from the repository root:

   ```powershell
   python -m uvicorn app.main:app --reload
   ```

2. Open `chrome://extensions`.
3. Enable **Developer mode**.
4. Click **Load unpacked** and select this repository's `extension/` folder.
5. Pin **Visual Recognizer Capture** to the toolbar.

## Use

1. Manually open a page and navigate to content you are authorized to process.
2. Scroll manually until the relevant post, caption or comments are visible.
3. Click the extension icon, choose the platform, and click **Capture visible tab**.
4. Open http://127.0.0.1:8000, find the new draft in Saved dataset, open it, and confirm or correct each detected region.
5. Expand replies and capture additional visible states manually when needed.

The extension captures only the currently visible tab viewport, not the entire scrollable page. Repeated captures may overlap; review duplicates before labeling.

## Permissions

- `activeTab`: lets the user-activated extension capture the current tab.
- `http://127.0.0.1:8000/*` and `http://localhost:8000/*`: allow the extension to send screenshots to the local app.

No account passwords, cookies or browsing history are read. No screenshots are sent to a third-party service. The extension does not automate scrolling, clicking page controls, background collection or video recording.

Use it only where automated screenshot collection is allowed and with content you are authorized to process. Some platforms restrict automated collection even when screenshots are taken through a browser extension; a user click does not override those rules.
