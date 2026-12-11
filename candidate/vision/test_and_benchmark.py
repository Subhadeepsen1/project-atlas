"""
Verification & CPU FPS Benchmark Suite for Level 3 (`candidate/vision/`).

Tests:
1. Synthetic rotated shape mask-geometry unit test (centroid, area, orientation_deg).
2. End-to-end dual-loop pipeline on a 65-frame sequence with an absence window,
   verifying TRACKING -> LOST (area_px == 0) -> REACQUIRING -> TRACKING and
   writing `candidate/vision/out/tracks.jsonl` + `annotated_preview.gif`.
3. Sustained CPU FPS benchmark at 640x480 over 120 frames (proving >= 15 FPS).
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np

from grounder import VisionGrounder
from runner import generate_synthetic_frame, run_pipeline
from segmenter_tracker import SegmenterTracker, extract_mask_geometry


def test_mask_geometry_ground_truth() -> None:
    h, w = 480, 640
    cx_gt, cy_gt = 310.0, 220.0
    angle_gt = 35.0
    half_len, half_wid = 60.0, 20.0

    yy, xx = np.mgrid[0:h, 0:w]
    rad = math.radians(angle_gt)
    rx = (xx - cx_gt) * math.cos(rad) + (yy - cy_gt) * math.sin(rad)
    ry = -(xx - cx_gt) * math.sin(rad) + (yy - cy_gt) * math.cos(rad)
    mask = (np.abs(rx) <= half_len) & (np.abs(ry) <= half_wid)

    geom = extract_mask_geometry(mask)
    cx, cy = geom["centroid_px"]
    expected_area = (2 * half_len) * (2 * half_wid)

    assert abs(cx - cx_gt) < 1.0, f"Centroid X error: {cx} vs {cx_gt}"
    assert abs(cy - cy_gt) < 1.0, f"Centroid Y error: {cy} vs {cy_gt}"
    assert abs(geom["area_px"] - expected_area) / expected_area < 0.03, f"Area mismatch: {geom['area_px']} vs {expected_area}"
    assert abs(geom["orientation_deg"] - angle_gt) < 1.5, f"Angle mismatch: {geom['orientation_deg']} vs {angle_gt}"
    print(
        f"[PASS] Mask geometry unit test: centroid=({cx}, {cy}) vs ({cx_gt}, {cy_gt}), "
        f"area={geom['area_px']}px, angle={geom['orientation_deg']}deg (gt={angle_gt}deg)"
    )


def test_end_to_end_absence_and_reacquisition() -> None:
    out_dir = Path(__file__).resolve().parent / "out"
    frames = ((generate_synthetic_frame(i, absent_range=(25, 40)), i * (1000.0 / 30.0)) for i in range(65))
    records = run_pipeline(
        frames,
        prompt="the red rectangular module",
        mode="mock",
        out_dir=out_dir,
        save_visuals=True,
    )

    pre_track = [r for r in records[:25] if r["status"] == "TRACKING"]
    absent_lost = [r for r in records[26:40] if r["status"] == "LOST" and r["area_px"] == 0]
    post_track = [r for r in records[42:] if r["status"] == "TRACKING"]

    assert len(pre_track) >= 15, f"Expected initial TRACKING frames, got {len(pre_track)}"
    assert len(absent_lost) >= 10, f"Expected LOST (area_px=0) during absence, got {len(absent_lost)}"
    assert len(post_track) >= 15, f"Expected re-acquisition TRACKING frames, got {len(post_track)}"
    assert (out_dir / "tracks.jsonl").exists()
    print(
        f"[PASS] End-to-end absence/reacquisition test: "
        f"pre_track={len(pre_track)}/25, absent_lost={len(absent_lost)}/14, post_track={len(post_track)}/23"
    )


def benchmark_cpu_fps(num_frames: int = 120) -> None:
    grounder = VisionGrounder(mode="mock")
    tracker = SegmenterTracker(grounder=grounder)
    # Pre-generate frames so benchmark measures pipeline throughput, not synthetic drawing
    frames = [generate_synthetic_frame(i % 65, absent_range=(999, 1000)) for i in range(num_frames)]

    latencies_ms = []
    try:
        t_total_0 = time.perf_counter()
        for i, frame in enumerate(frames):
            rec = tracker.process_frame(frame, i * (1000.0 / 30.0), "the red rectangular module")
            latencies_ms.append(rec["process_ms"])
        total_s = time.perf_counter() - t_total_0
    finally:
        grounder.shutdown()

    lat_sorted = sorted(latencies_ms)
    avg_ms = sum(latencies_ms) / len(latencies_ms)
    p95_ms = lat_sorted[int(0.95 * len(lat_sorted))]
    sustained_fps = num_frames / total_s

    assert sustained_fps >= 15.0, f"Sustained FPS {sustained_fps:.2f} < 15.0 requirement"
    print(
        f"[PASS] CPU FPS benchmark (640x480, {num_frames} frames): "
        f"sustained={sustained_fps:.1f} FPS | avg={avg_ms:.2f} ms | p95={p95_ms:.2f} ms"
    )


if __name__ == "__main__":
    test_mask_geometry_ground_truth()
    test_end_to_end_absence_and_reacquisition()
    benchmark_cpu_fps()
