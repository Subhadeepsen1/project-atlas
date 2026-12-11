"""
CLI & Stream Runner for Level 3 Prompt-Driven Object Segmentation & Localization.

Supports:
  --prompt "<plain English description>"
  --video <path.mp4>                  (requires opencv-python if .mp4)
  --live <camera_idx|frame_dir|synthetic>
  --mode <auto|live|mock>             (default: auto; uses live VLM if VISION_API_KEY is set)
  --out-dir <dir>                     (default: candidate/vision/out)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

from grounder import VisionGrounder
from segmenter_tracker import SegmenterTracker, binary_erode

HAS_CV2 = importlib.util.find_spec("cv2") is not None


def generate_synthetic_frame(
    frame_idx: int,
    width: int = 640,
    height: int = 480,
    absent_range: Tuple[int, int] = (25, 40),
) -> np.ndarray:
    """
    Generate a 640x480 RGB test frame with a textured background, a blue distractor,
    and a moving/rotating red target box that disappears during `absent_range`.
    """
    yy, xx = np.mgrid[0:height, 0:width]
    bg = np.zeros((height, width, 3), dtype=np.uint8)
    bg[:, :, 0] = 38 + ((xx // 16 + yy // 16) % 2) * 10
    bg[:, :, 1] = 44 + ((xx // 16 + yy // 16) % 2) * 10
    bg[:, :, 2] = 54 + ((xx // 16 + yy // 16) % 2) * 10

    # Distractor blue circle on the right
    dx, dy = 500, 140
    dist_mask = (xx - dx) ** 2 + (yy - dy) ** 2 <= 28 ** 2
    bg[dist_mask] = [45, 95, 220]

    # Target red rotated rectangle (absent during occlusion/absence window)
    if not (absent_range[0] <= frame_idx < absent_range[1]):
        cx = 130.0 + frame_idx * 6.5
        cy = 240.0 + 70.0 * math.sin(frame_idx * 0.12)
        theta = math.radians(25.0 + frame_idx * 2.5)
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        rx = (xx - cx) * cos_t + (yy - cy) * sin_t
        ry = -(xx - cx) * sin_t + (yy - cy) * cos_t
        target_mask = (np.abs(rx) <= 46) & (np.abs(ry) <= 20)
        bg[target_mask] = [215, 45, 45]

    return bg


def iter_frames_from_dir(frame_dir: Path) -> Iterator[Tuple[np.ndarray, float]]:
    exts = {".png", ".jpg", ".jpeg", ".bmp"}
    files = sorted(p for p in frame_dir.iterdir() if p.suffix.lower() in exts)
    for idx, f in enumerate(files):
        arr = np.array(Image.open(f).convert("RGB"))
        yield arr, idx * (1000.0 / 30.0)


def iter_frames_from_video(video_path: str) -> Iterator[Tuple[np.ndarray, float]]:
    if not HAS_CV2:
        raise RuntimeError(
            "opencv-python-headless is required to read .mp4 files. "
            "Install it (`pip install opencv-python-headless`) or pass a frame directory with `--live <dir>`."
        )
    import cv2  # type: ignore

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        idx = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            ts = cap.get(cv2.CAP_PROP_POS_MSEC) or (idx * 1000.0 / fps)
            yield rgb, float(ts)
            idx += 1
    finally:
        cap.release()


def iter_frames_from_camera(cam_idx: int, max_frames: int = 150) -> Iterator[Tuple[np.ndarray, float]]:
    if not HAS_CV2:
        raise RuntimeError("opencv-python-headless is required for live camera capture.")
    import cv2  # type: ignore

    cap = cv2.VideoCapture(cam_idx)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open camera index {cam_idx}")
    try:
        t_start = time.perf_counter()
        for _ in range(max_frames):
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            yield rgb, (time.perf_counter() - t_start) * 1000.0
    finally:
        cap.release()


def render_overlay(frame_rgb: np.ndarray, mask: Optional[np.ndarray], rec: Dict[str, Any]) -> Image.Image:
    """Draw semi-transparent mask, contour, centroid crosshair, principal-axis arrow, status & FPS."""
    vis = frame_rgb.astype(np.float32).copy()
    if mask is not None and rec["area_px"] > 0:
        overlay_color = np.array([40.0, 235.0, 140.0], dtype=np.float32)
        vis[mask] = 0.62 * vis[mask] + 0.38 * overlay_color
        contour = mask & (~binary_erode(mask, radius=1))
        vis[contour] = [255.0, 255.0, 255.0]

    img = Image.fromarray(np.clip(vis, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(img)

    if rec["area_px"] > 0 and rec["centroid_px"] is not None:
        bx, by, bw, bh = rec["bbox"]
        draw.rectangle([bx, by, bx + bw, by + bh], outline=(0, 220, 255), width=2)
        cx, cy = rec["centroid_px"]
        draw.line([(cx - 8, cy), (cx + 8, cy)], fill=(255, 255, 0), width=2)
        draw.line([(cx, cy - 8), (cx, cy + 8)], fill=(255, 255, 0), width=2)
        rad = math.radians(rec["orientation_deg"])
        ax = cx + 36.0 * math.cos(rad)
        ay = cy + 36.0 * math.sin(rad)
        draw.line([(cx, cy), (ax, ay)], fill=(255, 80, 220), width=3)

    badge = (
        f"{rec['status']} | FPS:{rec['fps_instant']} | "
        f"Area:{rec['area_px']}px | Ang:{rec['orientation_deg']}deg"
    )
    draw.rectangle([8, 8, 430, 30], fill=(15, 20, 28))
    draw.text((14, 13), badge, fill=(235, 245, 255))
    return img


def run_pipeline(
    frame_iter: Iterator[Tuple[np.ndarray, float]],
    prompt: str,
    mode: str = "auto",
    out_dir: Path = Path(__file__).resolve().parent / "out",
    save_visuals: bool = True,
) -> List[Dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tracks_path = out_dir / "tracks.jsonl"

    grounder = VisionGrounder(mode=mode)
    tracker = SegmenterTracker(grounder=grounder)
    records: List[Dict[str, Any]] = []
    overlay_frames: List[Image.Image] = []

    try:
        with tracks_path.open("w", encoding="utf-8") as fp:
            for frame_rgb, ts_ms in frame_iter:
                rec = tracker.process_frame(frame_rgb, ts_ms, prompt)
                records.append(rec)
                fp.write(json.dumps(rec) + "\n")
                if save_visuals:
                    overlay_frames.append(render_overlay(frame_rgb, tracker.last_mask, rec))
    finally:
        grounder.shutdown()

    if save_visuals and overlay_frames:
        gif_path = out_dir / "annotated_preview.gif"
        overlay_frames[0].save(
            gif_path,
            save_all=True,
            append_images=overlay_frames[1:],
            duration=40,
            loop=0,
        )
        if HAS_CV2:
            import cv2  # type: ignore

            h, w = np.array(overlay_frames[0]).shape[:2]
            mp4_path = out_dir / "annotated.mp4"
            writer = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (w, h))
            for im in overlay_frames:
                writer.write(cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR))
            writer.release()

    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Level 3 Prompt-Driven Object Segmentation & Localization")
    parser.add_argument("--prompt", required=True, help="Plain-English target object description")
    parser.add_argument("--video", default=None, help="Path to video file (.mp4)")
    parser.add_argument("--live", default=None, help="Live source: 'synthetic', frame dir path, or camera index")
    parser.add_argument("--mode", default="auto", choices=["auto", "live", "mock"], help="Grounding mode")
    parser.add_argument("--frames", type=int, default=65, help="Frame count for synthetic stream")
    parser.add_argument("--out-dir", default=str(Path(__file__).resolve().parent / "out"))
    args = parser.parse_args()

    if args.video:
        frames = iter_frames_from_video(args.video)
    elif args.live == "synthetic" or (args.live is None and args.video is None):
        frames = ((generate_synthetic_frame(i), i * (1000.0 / 30.0)) for i in range(args.frames))
    elif args.live and Path(args.live).is_dir():
        frames = iter_frames_from_dir(Path(args.live))
    elif args.live and args.live.isdigit():
        frames = iter_frames_from_camera(int(args.live), max_frames=args.frames)
    else:
        raise ValueError(f"Unsupported --live source: {args.live}")

    records = run_pipeline(frames, prompt=args.prompt, mode=args.mode, out_dir=Path(args.out_dir))
    print(f"Processed {len(records)} frames -> {Path(args.out_dir) / 'tracks.jsonl'}")


if __name__ == "__main__":
    main()
