"""Reference ticks for the ladder demo, read from the finished 2026-11-27 campaign reports."""
import json
import statistics
from pathlib import Path

RATE = "0.0067"
LABELS = {"overlap": "whole", "tiles512-1": "tiled-1-t512", "tiles512-4": "tiled-4-t512",
          "tiles256-4": "tiled-4-t256"}


def photo_ticks(dataset, path, results_root) -> dict:
    per = {}  # rung id -> per-process medians
    for d in sorted(Path(results_root).glob(f"tiled-{dataset}-20261127-*")):
        if not (d / "report.json").is_file() or (d / "aborted.json").exists():
            continue
        rows = json.loads((d / "report.json").read_text()).get("photos", {}).get(RATE, [])
        for row in rows:
            if row.get("image") != str(path):
                continue
            med = row.get("timing", {}).get("median_ms", {})
            for rung, label in LABELS.items():
                if label in med:
                    per.setdefault(rung, []).append(med[label])
    return {r: {"median_ms": statistics.median(v), "min_ms": min(v), "max_ms": max(v), "processes": len(v)}
            for r, v in per.items()}


def kodak_ticks(aggregate) -> dict:
    if not aggregate:
        return {}
    variants = aggregate.get("splits", {}).get("reporting", {}).get("variants", {})
    return {str(n): variants[f"threads-{n}"]["speedup_vs_serial"] for n in (2, 3, 4)
            if "speedup_vs_serial" in variants.get(f"threads-{n}", {})}
