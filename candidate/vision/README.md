# Level 3 — Live Prompt-Driven Object Segmentation & Localization

A dual-loop computer vision pipeline in `candidate/vision/` combining **asynchronous plain-English VLM/LLM grounding** with a **high-FPS ($\sim 147\text{ FPS}$ CPU) local segmentation, morphological mask cleaning, and geometry extraction engine**.

## Files
- `grounder.py` — `VisionGrounder` adapter supporting OpenAI-compatible and Gemini REST APIs via env vars (`VISION_API_URL`, `VISION_API_KEY`, `VISION_MODEL`) in a non-blocking background thread, plus an offline `mock` mode.
- `segmenter_tracker.py` — `SegmenterTracker.process_frame(frame_rgb, timestamp_ms, description)` with vectorized NumPy morphological opening/closing, connected-component selection, exact moment-based geometry (`centroid_px`, `centroid_norm`, `bbox`, `orientation_deg`, `area_px`, `area_pct`), teleport rejection, and `TRACKING` / `REACQUIRING` / `LOST` state machine.
- `runner.py` — Unified CLI accepting `--prompt` and either `--video <path.mp4>` or `--live <synthetic|frame_dir|camera_idx>`. Outputs `out/tracks.jsonl` and `out/annotated_preview.gif` (plus `out/annotated.mp4` when `opencv-python-headless` is installed).
- `test_and_benchmark.py` — Mask-geometry unit test, end-to-end absence/re-acquisition test, and 120-frame CPU FPS benchmark.
- `.env.example` & `requirements.txt` — Credential template and Python dependencies (`numpy`, `pillow`, `requests`; optional `opencv-python-headless` for `.mp4`/webcam).

## Quick Start (< 2 Minutes)
1. **Run offline verification & CPU FPS benchmark** (works out-of-the-box with `numpy`, `pillow`, `requests`):
   ```bash
   python candidate/vision/test_and_benchmark.py
   ```
2. **Run with a live VLM API key + unseen video or frame stream**:
   ```bash
   # Optional for .mp4 / webcam: pip install opencv-python-headless
   set VISION_API_URL=https://api.openai.com/v1/chat/completions
   set VISION_API_KEY=<your-key>
   set VISION_MODEL=gpt-4o-mini

   python candidate/vision/runner.py --prompt "the red coffee mug near the left edge" --video path/to/video.mp4
   # Or from a live camera / frame directory:
   python candidate/vision/runner.py --prompt "the silver wrench" --live 0
   ```
