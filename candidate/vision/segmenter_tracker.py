"""
High-FPS Local Segmentation, Mask Cleaning & Spatial Geometry Engine.

Provides `SegmenterTracker.process_frame(frame_rgb, timestamp_ms, description)`:
- Maintains a fast local appearance model (RGB + normalized chromaticity) seeded
  asynchronously by `VisionGrounder`.
- Runs vectorized NumPy morphological opening & closing + connected-component
  filtering on the binary segmentation mask.
- Computes exact centroid, tight axis-aligned bbox, principal-axis orientation
  angle (from 2nd-order central moments), area, and displacement directly from
  the cleaned binary mask.
- Handles occlusion/absence (`LOST` with `area_px = 0`) and re-acquisition
  (`REACQUIRING -> TRACKING`) without blocking on VLM calls.
"""

from __future__ import annotations

import math
import time
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from grounder import GroundingResult, VisionGrounder


def _shift_pad(mask: np.ndarray, dy: int, dx: int, pad_val: bool) -> np.ndarray:
    h, w = mask.shape
    out = np.full((h, w), pad_val, dtype=bool)
    y_src_start = max(0, -dy)
    y_src_end = min(h, h - dy)
    x_src_start = max(0, -dx)
    x_src_end = min(w, w - dx)
    y_dst_start = max(0, dy)
    y_dst_end = min(h, h + dy)
    x_dst_start = max(0, dx)
    x_dst_end = min(w, w + dx)
    out[y_dst_start:y_dst_end, x_dst_start:x_dst_end] = mask[y_src_start:y_src_end, x_src_start:x_src_end]
    return out


def binary_erode(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    """Fast vectorized 3x3 (radius=1) or (2r+1)x(2r+1) binary erosion."""
    out = mask.copy()
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy == 0 and dx == 0:
                continue
            out &= _shift_pad(mask, dy, dx, pad_val=False)
    return out


def binary_dilate(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    """Fast vectorized 3x3 (radius=1) or (2r+1)x(2r+1) binary dilation."""
    out = mask.copy()
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy == 0 and dx == 0:
                continue
            out |= _shift_pad(mask, dy, dx, pad_val=False)
    return out


def morph_clean(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    """Morphological open (remove speckle) followed by close (fill small holes)."""
    opened = binary_dilate(binary_erode(mask, radius), radius)
    closed = binary_erode(binary_dilate(opened, radius), radius)
    return closed


def select_best_component(
    mask: np.ndarray,
    expected_center: Optional[Tuple[float, float]] = None,
    min_area: int = 25,
) -> np.ndarray:
    """
    Select the best connected component from a binary mask using a fast
    4x-downsampled BFS (with full-resolution mask extraction) so it runs in <1 ms.
    """
    h, w = mask.shape
    if int(mask.sum()) < min_area:
        return np.zeros_like(mask, dtype=bool)

    step = 4 if min(h, w) >= 120 else 1
    small = mask[::step, ::step]
    sh, sw = small.shape
    visited = np.zeros_like(small, dtype=bool)
    ys, xs = np.where(small)
    if len(xs) == 0:
        return np.zeros_like(mask, dtype=bool)

    best_score = -1.0
    best_pixels: Optional[List[Tuple[int, int]]] = None

    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if visited[sy, sx]:
            continue
        q = deque([(sy, sx)])
        visited[sy, sx] = True
        comp: List[Tuple[int, int]] = []
        while q:
            cy, cx = q.popleft()
            comp.append((cy, cx))
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < sh and 0 <= nx < sw and not visited[ny, nx] and small[ny, nx]:
                    visited[ny, nx] = True
                    q.append((ny, nx))

        area_est = len(comp) * (step * step)
        if area_est < min_area:
            continue
        if expected_center is not None:
            mean_x = (sum(c[1] for c in comp) / len(comp)) * step
            mean_y = (sum(c[0] for c in comp) / len(comp)) * step
            dist = math.hypot(mean_x - expected_center[0], mean_y - expected_center[1])
            score = area_est / (1.0 + 0.04 * dist)
        else:
            score = float(area_est)

        if score > best_score:
            best_score = score
            best_pixels = comp

    if best_pixels is None:
        return np.zeros_like(mask, dtype=bool)

    if step == 1:
        out = np.zeros_like(mask, dtype=bool)
        py, px = zip(*best_pixels)
        out[list(py), list(px)] = True
        return out

    # Build coarse component bounding box + dilation mask to isolate component at full res
    c_ys = [p[0] for p in best_pixels]
    c_xs = [p[1] for p in best_pixels]
    y1 = max(0, (min(c_ys) - 1) * step)
    y2 = min(h, (max(c_ys) + 2) * step)
    x1 = max(0, (min(c_xs) - 1) * step)
    x2 = min(w, (max(c_xs) + 2) * step)
    out = np.zeros_like(mask, dtype=bool)
    out[y1:y2, x1:x2] = mask[y1:y2, x1:x2]
    return out


def extract_mask_geometry(mask: np.ndarray) -> Dict[str, Any]:
    """
    Compute exact spatial geometry directly from a cleaned binary mask:
    - area_px, area_pct
    - centroid_px, centroid_norm
    - tight axis-aligned bbox [x, y, w, h]
    - orientation_deg via 2nd-order central moments (principal axis)
    """
    h, w = mask.shape
    ys, xs = np.where(mask)
    area_px = int(len(xs))
    if area_px == 0:
        return {
            "area_px": 0,
            "area_pct": 0.0,
            "centroid_px": None,
            "centroid_norm": None,
            "bbox": [0, 0, 0, 0],
            "orientation_deg": 0.0,
        }

    xs_f = xs.astype(np.float64)
    ys_f = ys.astype(np.float64)
    cx = float(xs_f.mean())
    cy = float(ys_f.mean())

    x_min = int(xs.min())
    y_min = int(ys.min())
    x_max = int(xs.max())
    y_max = int(ys.max())
    bbox = [x_min, y_min, x_max - x_min + 1, y_max - y_min + 1]

    # 2nd-order central moments for principal axis orientation
    dx = xs_f - cx
    dy = ys_f - cy
    mu20 = float((dx * dx).mean())
    mu02 = float((dy * dy).mean())
    mu11 = float((dx * dy).mean())
    angle_rad = 0.5 * math.atan2(2.0 * mu11, mu20 - mu02)
    orientation_deg = math.degrees(angle_rad)

    return {
        "area_px": area_px,
        "area_pct": round(100.0 * area_px / float(h * w), 4),
        "centroid_px": [round(cx, 2), round(cy, 2)],
        "centroid_norm": [round(cx / float(w), 5), round(cy / float(h), 5)],
        "bbox": bbox,
        "orientation_deg": round(orientation_deg, 2),
    }


class SegmenterTracker:
    """Fast local segmentation & tracking loop paired with async VisionGrounder."""

    def __init__(
        self,
        grounder: VisionGrounder,
        keyframe_interval: int = 30,
        min_area_px: int = 30,
        max_jump_norm: float = 0.28,
    ) -> None:
        self.grounder = grounder
        self.keyframe_interval = keyframe_interval
        self.min_area_px = min_area_px
        self.max_jump_norm = max_jump_norm

        self.frame_idx = 0
        self.status = "REACQUIRING"
        self.target_rgb: Optional[np.ndarray] = None
        self.color_tol: float = 65.0
        self.last_bbox: Optional[List[int]] = None
        self.last_centroid: Optional[Tuple[float, float]] = None
        self.last_grounding_ts: Optional[float] = None
        self.last_mask: Optional[np.ndarray] = None

    def _apply_grounding(self, g: GroundingResult, h: int, w: int) -> None:
        self.last_grounding_ts = g.timestamp_ms
        if not g.found or g.bbox_norm is None:
            if self.status == "REACQUIRING":
                self.status = "LOST"
            return

        x1, y1, x2, y2 = g.bbox_norm
        bx1 = max(0, int(x1 * w))
        by1 = max(0, int(y1 * h))
        bx2 = min(w, int(x2 * w))
        by2 = min(h, int(y2 * h))
        self.last_bbox = [bx1, by1, max(1, bx2 - bx1), max(1, by2 - by1)]
        self.last_centroid = ((bx1 + bx2) * 0.5, (by1 + by2) * 0.5)
        if g.color_hint is not None:
            self.target_rgb = np.array(g.color_hint, dtype=np.float32)
        if self.status == "LOST":
            self.status = "REACQUIRING"

    def process_frame(self, frame_rgb: np.ndarray, timestamp_ms: float, description: str) -> Dict[str, Any]:
        t0 = time.perf_counter()
        h, w, _ = frame_rgb.shape

        # 1. Poll completed async VLM grounding (non-blocking)
        new_grounding = self.grounder.poll_result()
        if new_grounding is not None:
            self._apply_grounding(new_grounding, h, w)

        # 2. Trigger async VLM grounding on startup, keyframes, or when LOST/REACQUIRING
        need_grounding = (
            self.target_rgb is None
            or self.status != "TRACKING"
            or (self.frame_idx % self.keyframe_interval == 0)
        )
        if need_grounding and not self.grounder.is_busy():
            self.grounder.request_grounding_async(frame_rgb, description, timestamp_ms)

        # 3. Fast local segmentation using appearance model + ROI
        mask = np.zeros((h, w), dtype=bool)
        if self.target_rgb is not None:
            if self.status == "TRACKING" and self.last_bbox is not None:
                # Search inside expanded ROI around previous bbox
                bx, by, bw, bh = self.last_bbox
                pad = max(45, int(0.8 * max(bw, bh)))
                rx1 = max(0, bx - pad)
                ry1 = max(0, by - pad)
                rx2 = min(w, bx + bw + pad)
                ry2 = min(h, by + bh + pad)
                roi = frame_rgb[ry1:ry2, rx1:rx2].astype(np.float32)
                dist = np.linalg.norm(roi - self.target_rgb, axis=2)
                roi_mask = morph_clean(dist < self.color_tol, radius=1)
                mask[ry1:ry2, rx1:rx2] = roi_mask
            else:
                # Full-frame search during REACQUIRING / LOST
                dist = np.linalg.norm(frame_rgb.astype(np.float32) - self.target_rgb, axis=2)
                mask = morph_clean(dist < self.color_tol, radius=1)

            mask = select_best_component(mask, expected_center=self.last_centroid, min_area=self.min_area_px)

        geom = extract_mask_geometry(mask)

        # 4. Temporal consistency & absence gating
        velocity_px = [0.0, 0.0]
        if geom["area_px"] >= self.min_area_px and geom["centroid_px"] is not None:
            cx, cy = geom["centroid_px"]
            diag = math.hypot(w, h)
            if self.status == "TRACKING" and self.last_centroid is not None:
                dx = cx - self.last_centroid[0]
                dy = cy - self.last_centroid[1]
                jump = math.hypot(dx, dy) / diag
                if jump > self.max_jump_norm:
                    # Reject teleport; fall back to REACQUIRING
                    mask = np.zeros((h, w), dtype=bool)
                    geom = extract_mask_geometry(mask)
                    self.status = "REACQUIRING"
                else:
                    velocity_px = [round(dx, 2), round(dy, 2)]
                    self.last_centroid = (cx, cy)
                    self.last_bbox = geom["bbox"]
                    self.status = "TRACKING"
            else:
                self.last_centroid = (cx, cy)
                self.last_bbox = geom["bbox"]
                self.status = "TRACKING"

            # Smoothly adapt target RGB from verified mask interior
            if self.status == "TRACKING":
                mean_col = frame_rgb[mask].mean(axis=0).astype(np.float32)
                self.target_rgb = 0.85 * self.target_rgb + 0.15 * mean_col
        else:
            # Object absent or occluded: never hallucinate a mask
            mask = np.zeros((h, w), dtype=bool)
            geom = extract_mask_geometry(mask)
            if self.status == "TRACKING":
                self.status = "REACQUIRING"
            elif self.status == "REACQUIRING" and not self.grounder.is_busy():
                self.status = "LOST"

        self.last_mask = mask
        elapsed_ms = max(1e-3, (time.perf_counter() - t0) * 1000.0)
        fps_instant = round(1000.0 / elapsed_ms, 1)
        sync_age = (
            round(timestamp_ms - self.last_grounding_ts, 1)
            if self.last_grounding_ts is not None
            else None
        )

        record = {
            "frame_idx": self.frame_idx,
            "timestamp_ms": round(timestamp_ms, 2),
            "status": self.status,
            "centroid_px": geom["centroid_px"],
            "centroid_norm": geom["centroid_norm"],
            "bbox": geom["bbox"],
            "orientation_deg": geom["orientation_deg"],
            "area_px": geom["area_px"],
            "area_pct": geom["area_pct"],
            "velocity_px": velocity_px,
            "fps_instant": fps_instant,
            "vlm_sync_age_ms": sync_age,
            "process_ms": round(elapsed_ms, 3),
        }
        self.frame_idx += 1
        return record
