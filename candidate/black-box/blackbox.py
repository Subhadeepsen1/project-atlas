"""Lightweight CLI to inspect or query the persistent Black Box handover."""

from __future__ import annotations

import json
import sys
from pathlib import Path

HANDOVER_PATH = Path(__file__).resolve().parent / "handover.json"


def load_handover() -> dict:
    return json.loads(HANDOVER_PATH.read_text(encoding="utf-8"))


def query_handover(keyword: str = "") -> dict:
    data = load_handover()
    if not keyword:
        return data
    kw = keyword.lower()
    return {
        "workcell": data["workcell"],
        "verifiedFacts": [f for f in data["verifiedFacts"] if kw in json.dumps(f).lower()],
        "outdatedOrFalseClaims": [c for c in data["outdatedOrFalseClaims"] if kw in json.dumps(c).lower()],
        "nextActions": data["nextActions"],
    }


if __name__ == "__main__":
    term = sys.argv[1] if len(sys.argv) > 1 else ""
    print(json.dumps(query_handover(term), indent=2))
