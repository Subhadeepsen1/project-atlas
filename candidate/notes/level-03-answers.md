# Level 3 Engineering Answers

1. **Hybrid Architecture & Sampling Rate**:
   `VisionGrounder` (`candidate/vision/grounder.py`) executes VLM/LLM requests asynchronously on a 1-worker `ThreadPoolExecutor`, while `SegmenterTracker.process_frame()` (`candidate/vision/segmenter_tracker.py`) never blocks waiting for the API and segments frames locally using an adaptive RGB appearance model + dynamic ROI. On a `640×480` 120-frame CPU benchmark (`candidate/vision/test_and_benchmark.py`), the pipeline sustained **147.7 FPS** with **6.74 ms** average latency and **8.07 ms** p95 latency.

2. **Mask Image Processing**:
   Every frame's binary mask undergoes vectorized morphological opening and closing (`morph_clean`: 3×3 erosion/dilation) and connected-component selection (`select_best_component`) before computing `area_px`, `area_pct`, tight `bbox`, `centroid_px`/`centroid_norm` (1st-order moments), and `orientation_deg` via 2nd-order central moments ($\frac{1}{2}\operatorname{atan2}(2\mu_{11}, \mu_{20} - \mu_{02})$). Verified against a synthetic $120 \times 40$ rectangle rotated at $35.0^\circ$ centered at $(310.0, 220.0)$: measured `centroid=(310.0, 220.0)`, `area=4807 px`, `angle=34.99°`.

3. **Failure & Re-Acquisition Handling**:
   When the foreground component falls below `min_area_px` or jumps further than `max_jump_norm` in a single frame without VLM re-grounding, the tracker zeroes the mask (`area_px = 0`, `centroid_px = None`), transitions `TRACKING -> REACQUIRING -> LOST`, and triggers an asynchronous `VisionGrounder` re-query. In the 65-frame synthetic test with a 15-frame absence window, it achieved `24/25` pre-absence `TRACKING`, `14/14` `LOST` with `area_px = 0` during absence, and `23/23` `TRACKING` after re-entry.

4. **Live API Readiness**:
   The evaluator only needs to set `VISION_API_URL`, `VISION_API_KEY`, and `VISION_MODEL` (OpenAI-compatible or Gemini REST) in the environment or `candidate/vision/.env` and run `python candidate/vision/runner.py --prompt "<description>" --video <file>` (or `--live <camera|frame_dir>`), installing `opencv-python-headless` if reading `.mp4`/webcam. An edge case that could still challenge the local appearance tracker is severe lighting/shadow shifts or a distractor with the exact same color overlapping the target between VLM keyframe updates.
