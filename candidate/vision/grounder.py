"""
Pluggable Asynchronous Plain-English VLM/LLM Grounding Adapter.

Reads `VISION_API_URL`, `VISION_API_KEY`, and `VISION_MODEL` from environment
variables (or an optional `.env` file). Never blocks the caller's frame loop:
grounding requests run in a background worker thread. Includes an offline/mock
mode for zero-key development and benchmarking.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests
from PIL import Image


COLOR_KEYWORDS: Dict[str, Tuple[int, int, int]] = {
    "red": (215, 45, 45),
    "crimson": (200, 35, 50),
    "blue": (45, 95, 220),
    "navy": (30, 60, 170),
    "green": (45, 190, 75),
    "lime": (90, 220, 60),
    "yellow": (235, 215, 45),
    "orange": (235, 130, 35),
    "purple": (160, 60, 200),
    "cyan": (45, 205, 220),
    "white": (240, 240, 240),
    "silver": (190, 195, 205),
}


@dataclass
class GroundingResult:
    found: bool
    bbox_norm: Optional[List[float]]  # [x1, y1, x2, y2] in [0, 1]
    color_hint: Optional[List[int]]   # [R, G, B]
    confidence: float
    timestamp_ms: float
    latency_ms: float
    source: str  # "api" | "mock"


def _load_dotenv_if_present() -> None:
    env_path = Path(__file__).resolve().parent / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _encode_jpeg_base64(frame_rgb: np.ndarray, max_dim: int = 512) -> str:
    img = Image.fromarray(frame_rgb.astype(np.uint8))
    w, h = img.size
    if max(w, h) > max_dim:
        scale = max_dim / float(max(w, h))
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_json_block(text: str) -> Dict[str, Any]:
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        raise ValueError(f"No JSON object found in VLM response: {text[:200]}")
    return json.loads(match.group(0))


class VisionGrounder:
    """Non-blocking VLM/LLM grounding adapter with live API + offline mock mode."""

    def __init__(self, mode: str = "auto") -> None:
        _load_dotenv_if_present()
        self.api_url = os.environ.get("VISION_API_URL", "").strip()
        self.api_key = os.environ.get("VISION_API_KEY", "").strip()
        self.model = os.environ.get("VISION_MODEL", "gpt-4o-mini").strip()

        if mode == "auto":
            has_creds = bool(self.api_url and self.api_key and self.api_key != "your-api-key-here")
            self.mode = "live" if has_creds else "mock"
        else:
            self.mode = mode

        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vlm-grounder")
        self._lock = threading.Lock()
        self._pending: Optional[Future] = None
        self._latest: Optional[GroundingResult] = None

    def is_busy(self) -> bool:
        with self._lock:
            return self._pending is not None and not self._pending.done()

    def request_grounding_async(self, frame_rgb: np.ndarray, prompt: str, timestamp_ms: float) -> bool:
        """Submit a background grounding job if one is not already running."""
        with self._lock:
            if self._pending is not None and not self._pending.done():
                return False
            frame_copy = frame_rgb.copy()
            self._pending = self._executor.submit(self._run_grounding, frame_copy, prompt, timestamp_ms)
            return True

    def poll_result(self) -> Optional[GroundingResult]:
        """Return the latest completed GroundingResult if a new one just finished, else None."""
        with self._lock:
            if self._pending is not None and self._pending.done():
                fut = self._pending
                self._pending = None
                try:
                    self._latest = fut.result()
                    return self._latest
                except Exception:
                    return None
        return None

    def get_latest(self) -> Optional[GroundingResult]:
        with self._lock:
            return self._latest

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False)

    def _run_grounding(self, frame_rgb: np.ndarray, prompt: str, timestamp_ms: float) -> GroundingResult:
        t0 = time.perf_counter()
        if self.mode == "live":
            res = self._call_live_api(frame_rgb, prompt, timestamp_ms)
        else:
            res = self._call_mock_grounder(frame_rgb, prompt, timestamp_ms)
        res.latency_ms = (time.perf_counter() - t0) * 1000.0
        return res

    def _call_live_api(self, frame_rgb: np.ndarray, prompt: str, timestamp_ms: float) -> GroundingResult:
        b64 = _encode_jpeg_base64(frame_rgb)
        system_prompt = (
            "Locate the target object described by the user in the image. "
            "Respond ONLY with a JSON object: "
            '{"found": true|false, "bbox_norm": [x1, y1, x2, y2], "color_hint": [R, G, B], "confidence": 0.0-1.0}. '
            "Coordinates must be normalized [0, 1] with x1<x2, y1<y2."
        )

        # Support both Gemini REST (:generateContent) and OpenAI-compatible (/chat/completions)
        if "generativelanguage.googleapis.com" in self.api_url or ":generateContent" in self.api_url:
            url = self.api_url
            if "key=" not in url and self.api_key:
                sep = "&" if "?" in url else "?"
                url = f"{url}{sep}key={self.api_key}"
            payload = {
                "contents": [
                    {
                        "parts": [
                            {"text": f"{system_prompt}\nTarget description: {prompt}"},
                            {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
                        ]
                    }
                ]
            }
            resp = requests.post(url, json=payload, timeout=15)
            resp.raise_for_status()
            data = resp.json()
            text = data["candidates"][0]["content"]["parts"][0]["text"]
        else:
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            }
            payload = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": f"Target description: {prompt}"},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        ],
                    },
                ],
                "temperature": 0.0,
                "max_tokens": 180,
            }
            resp = requests.post(self.api_url, headers=headers, json=payload, timeout=15)
            resp.raise_for_status()
            data = resp.json()
            text = data["choices"][0]["message"]["content"]

        parsed = _extract_json_block(text)
        found = bool(parsed.get("found", False))
        bbox = parsed.get("bbox_norm") if found else None
        color = parsed.get("color_hint") if found else None
        conf = float(parsed.get("confidence", 0.8 if found else 0.0))
        return GroundingResult(
            found=found,
            bbox_norm=bbox,
            color_hint=color,
            confidence=conf,
            timestamp_ms=timestamp_ms,
            latency_ms=0.0,
            source="api",
        )

    def _call_mock_grounder(self, frame_rgb: np.ndarray, prompt: str, timestamp_ms: float) -> GroundingResult:
        """Offline semantic grounder using prompt color/spatial cues on the frame."""
        # Simulate realistic non-blocking background latency (~5 ms) without blocking frame loop
        time.sleep(0.005)
        lower = prompt.lower()
        target_rgb = None
        for kw, rgb in COLOR_KEYWORDS.items():
            if kw in lower:
                target_rgb = np.array(rgb, dtype=np.float32)
                break
        if target_rgb is None:
            target_rgb = np.array([215, 45, 45], dtype=np.float32)

        h, w, _ = frame_rgb.shape
        # Downsample 4x for fast mock semantic saliency lookup
        small = frame_rgb[::4, ::4].astype(np.float32)
        dist = np.linalg.norm(small - target_rgb, axis=2)
        mask = dist < 95.0

        # Apply optional left/right spatial hint if multiple objects exist
        if "left" in lower:
            mask[:, mask.shape[1] // 2 :] &= False
        elif "right" in lower:
            mask[:, : mask.shape[1] // 2] &= False

        ys, xs = np.where(mask)
        if len(xs) < 6:
            return GroundingResult(
                found=False,
                bbox_norm=None,
                color_hint=None,
                confidence=0.0,
                timestamp_ms=timestamp_ms,
                latency_ms=0.0,
                source="mock",
            )

        sh, sw = mask.shape
        x1 = max(0.0, float(xs.min()) / sw - 0.02)
        y1 = max(0.0, float(ys.min()) / sh - 0.02)
        x2 = min(1.0, float(xs.max() + 1) / sw + 0.02)
        y2 = min(1.0, float(ys.max() + 1) / sh + 0.02)
        mean_rgb = small[ys, xs].mean(axis=0).astype(int).tolist()

        return GroundingResult(
            found=True,
            bbox_norm=[round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)],
            color_hint=mean_rgb,
            confidence=0.92,
            timestamp_ms=timestamp_ms,
            latency_ms=0.0,
            source="mock",
        )
