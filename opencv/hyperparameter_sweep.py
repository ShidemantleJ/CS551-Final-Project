"""Run one-at-a-time hyperparameter experiments for video_processor.py.

Each experiment gets an independent processor invocation (and therefore a
fresh tracker), a per-run pedestrian-count CSV, and a row in the summary.
The ROI must already exist so every run uses the same crosswalk polygon.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


PROCESSOR = Path(__file__).with_name("video_processor.py")
DEFAULTS: dict[str, Any] = {
    "model": "yolo11n.pt",
    "confidence": 0.25,
    "iou": 0.7,
    "processing_fps": None,  # None means source video FPS, as in the processor.
    "scale": 1.0,
}

# Every candidate below differs from the baseline in exactly one setting.
VARIANTS: dict[str, list[Any]] = {
    "model": ["yolo11s.pt"],
    "confidence": [0.10, 0.40, 0.60],
    "iou": [0.50, 0.80, 0.90],
    "processing_fps": [5.0, 10.0, 15.0],
    "scale": [0.50, 0.75],
}


def read_total(csv_path: Path) -> int | None:
    with csv_path.open(newline="", encoding="utf-8") as stream:
        for row in csv.reader(stream):
            if len(row) >= 2 and row[0] == "total_pedestrian_crossings":
                return int(row[1])
    return None


def run_trial(video: Path, roi: Path, output_dir: Path, name: str,
              settings: dict[str, Any]) -> dict[str, Any]:
    counts_path = output_dir / f"{name}_pedestrian_counts.csv"
    # A completed counts file is the checkpoint for this specific setting.
    # Reuse it on resume rather than paying for inference again.
    if counts_path.is_file():
        try:
            total = read_total(counts_path)
        except (OSError, csv.Error, ValueError):
            total = None
        if total is not None:
            return {
                "run": name,
                **settings,
                "pedestrian_crossings": total,
                "runtime_seconds": "",
                "status": "skipped (saved result)",
                "counts_csv": str(counts_path),
                "return_code": 0,
                "error": "",
                "stdout": "",
            }

    command = [sys.executable, str(PROCESSOR), str(video), "--output", str(counts_path),
               "--roi", str(roi), "--model", str(settings["model"]),
               "--confidence", str(settings["confidence"]), "--iou", str(settings["iou"]),
               "--scale", str(settings["scale"])]
    if settings["processing_fps"] is not None:
        command.extend(["--processing-fps", str(settings["processing_fps"])])

    start = time.perf_counter()
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    runtime = time.perf_counter() - start
    total = read_total(counts_path) if completed.returncode == 0 and counts_path.exists() else None
    return {
        "run": name,
        **settings,
        "pedestrian_crossings": total,
        "runtime_seconds": round(runtime, 6),
        "status": "success" if completed.returncode == 0 and total is not None else "failed",
        "counts_csv": str(counts_path),
        "return_code": completed.returncode,
        "error": completed.stderr.strip() if completed.returncode != 0 else "",
        "stdout": completed.stdout.strip(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="Input intersection video")
    parser.add_argument("--roi", type=Path, required=True,
                        help="Existing crosswalk ROI JSON shared by all runs")
    parser.add_argument("--output-dir", type=Path, default=Path("hyperparameter_results"),
                        help="Directory for per-run CSVs and the experiment summary")
    args = parser.parse_args()

    video, roi = args.video.resolve(), args.roi.resolve()
    if not video.is_file():
        parser.error(f"video does not exist: {video}")
    if not roi.is_file():
        parser.error(f"ROI file does not exist: {roi}; select the crosswalk once with video_processor.py first")

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    trials: list[tuple[str, dict[str, Any]]] = [("baseline", DEFAULTS.copy())]
    for parameter, values in VARIANTS.items():
        for value in values:
            settings = DEFAULTS.copy()
            settings[parameter] = value
            value_label = str(value).replace(".", "p")
            trials.append((f"{parameter}_{value_label}", settings))

    results = []
    total_trials = len(trials)
    for index, (name, settings) in enumerate(trials, start=1):
        print(f"[{index}/{total_trials}] Running {name}: {settings}", flush=True)
        result = run_trial(video, roi, output_dir, name, settings)
        results.append(result)
        runtime = result["runtime_seconds"]
        runtime_text = f"{runtime}s" if runtime != "" else "from saved result"
        print(f"[{index}/{total_trials}] {result['status']}; "
              f"count={result['pedestrian_crossings']}; runtime={runtime_text}", flush=True)
        if result["error"]:
            print(result["error"], file=sys.stderr)

    summary_csv = output_dir / "summary.csv"
    fields = ["run", "model", "confidence", "iou", "processing_fps", "scale",
              "pedestrian_crossings", "runtime_seconds", "status", "counts_csv", "return_code", "error"]
    with summary_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: result[field] for field in fields} for result in results)
    summary_json = output_dir / "summary.json"
    summary_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Summary: {summary_csv}\nDetails: {summary_json}")
    return int(any(result["status"] not in ("success", "skipped (saved result)")
                   for result in results))


if __name__ == "__main__":
    raise SystemExit(main())
