# Deepfake Image Detector (Browser Extension)

This is a starter Chrome/Firefox-compatible extension for detecting deepfakes in images. The current analysis is a placeholder heuristic. Replace it with a real on-device model (ONNX/WebAssembly).

## Features
- Right-click any image and run analysis
- Optional auto-scan on page load
- On-image badge display
- Popup settings and advanced options page

## Getting Started
1. Open Chrome and navigate to `chrome://extensions`.
2. Enable **Developer mode**.
3. Click **Load unpacked** and select this folder.
4. Visit a page with images and try the right-click menu.

## Wiring an ONNX Model
- Place your model file in `models/` (for example `models/deepfake.onnx`).
- Add `onnxruntime-web` to the extension bundle (local copy). Remote CDN scripts are blocked by MV3.
- Replace the placeholder in `src/background/model.js` with real inference.

## Firefox Notes
- Firefox support is improving for MV3. If you run into issues, you can add a MV2 manifest and switch background to a persistent script.

## Roadmap
- Add real model inference
- Add batch scans with progress UI
- Provide local caching of scores
