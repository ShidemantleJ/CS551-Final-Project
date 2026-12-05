"""Score automated pedestrian counts against human labels, minute by minute.

Example (from the repository root):

    python evaluation/score_runs.py swiss-intersection \
        --labels human-verification/results/traffic-junction_JS_counts.csv \
        --tune-minutes 1-22

    python evaluation/score_runs.py rainy_day_test \
        --labels human-verification/results/rain_day_JS_counts.csv \
                 human-verification/results/rain_day_IF_counts.csv

When several label files are given, the ground truth for each minute is the
average of the labelers. Only minutes every labeler marked as reviewed are
scored. Results are printed and written to <run_dir>/scores.csv.
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path


def read_counts(path: Path) -> tuple[dict[int, int], set[int]]:
    """Per-minute counts and the set of reviewed minutes from a counts CSV."""
    counts: dict[int, int] = {}
    reviewed: set[int] = set()
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.reader(stream))
    header = rows[0]
    has_reviewed = "reviewed" in header
    for row in rows[1:]:
        if not row or not row[0].isdigit():
            continue
        minute = int(row[0])
        counts[minute] = int(row[3])
        if not has_reviewed or row[4].strip().lower() == "yes":
            reviewed.add(minute)
    return counts, reviewed


def ground_truth(label_paths: list[Path]) -> dict[int, float]:
    per_labeler = [read_counts(p) for p in label_paths]
    minutes = set.intersection(*(reviewed for _counts, reviewed in per_labeler))
    return {m: sum(counts[m] for counts, _ in per_labeler) / len(per_labeler) for m in sorted(minutes)}


def mae(pred: dict[int, int], truth: dict[int, float], minutes: list[int]) -> float:
    return sum(abs(pred.get(m, 0) - truth[m]) for m in minutes) / len(minutes)


def bootstrap_ci(pred: dict[int, int], truth: dict[int, float], minutes: list[int],
                 samples: int, rng: random.Random) -> tuple[float, float]:
    values = sorted(
        mae(pred, truth, [rng.choice(minutes) for _ in minutes]) for _ in range(samples))
    return values[int(0.025 * samples)], values[int(0.975 * samples) - 1]


def parse_range(text: str) -> list[int]:
    first, last = (int(part) for part in text.split("-"))
    return list(range(first, last + 1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="Folder of *_pedestrian_counts.csv files from the sweep")
    parser.add_argument("--labels", type=Path, nargs="+", required=True, help="Human counts CSV(s)")
    parser.add_argument("--tune-minutes", help="Minutes used to pick a setting, e.g. 1-22; the rest are held out")
    parser.add_argument("--bootstrap", type=int, default=5000, help="Bootstrap resamples for the MAE 95%% CI")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--compare", nargs=2, metavar=("RUN_A", "RUN_B"),
                        help="Also print a paired bootstrap 95%% CI for MAE(RUN_A) - MAE(RUN_B)")
    args = parser.parse_args()

    truth = ground_truth(args.labels)
    minutes = list(truth)
    human_total = sum(truth.values())
    tune = [m for m in parse_range(args.tune_minutes) if m in truth] if args.tune_minutes else []
    held_out = [m for m in minutes if m not in tune] if tune else []

    summary_path = args.run_dir / "summary.csv"
    runtimes: dict[str, str] = {}
    if summary_path.exists():
        with summary_path.open(newline="", encoding="utf-8") as stream:
            runtimes = {row["run"]: row.get("runtime_seconds", "") for row in csv.DictReader(stream)}

    rows = []
    for path in sorted(args.run_dir.glob("*_pedestrian_counts.csv")):
        run = path.name.removesuffix("_pedestrian_counts.csv")
        pred, _ = read_counts(path)
        total = sum(pred.get(m, 0) for m in minutes)
        diffs = [pred.get(m, 0) - truth[m] for m in minutes]
        low, high = bootstrap_ci(pred, truth, minutes, args.bootstrap, random.Random(args.seed))
        rows.append({
            "run": run,
            "total": total,
            "total_error_pct": round(100 * (total - human_total) / human_total, 1) if human_total else "",
            "mae_per_minute": round(mae(pred, truth, minutes), 2),
            "mae_ci_low": round(low, 2),
            "mae_ci_high": round(high, 2),
            "pct_minutes_within_1": round(100 * sum(abs(d) <= 1 for d in diffs) / len(diffs)),
            "mae_tune": round(mae(pred, truth, tune), 2) if tune else "",
            "mae_held_out": round(mae(pred, truth, held_out), 2) if held_out else "",
            "runtime_seconds": runtimes.get(run, ""),
        })

    rows.sort(key=lambda r: (r["mae_tune"] if tune else r["mae_per_minute"]))
    out = args.run_dir / "scores.csv"
    with out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Human total: {human_total:g} crossings over {len(minutes)} minutes "
          f"({len(args.labels)} labeler(s))")
    for row in rows:
        print(f"{row['run']:22} total {row['total']:>4} ({row['total_error_pct']:>+6}%)  "
              f"MAE {row['mae_per_minute']:.2f} [{row['mae_ci_low']:.2f}-{row['mae_ci_high']:.2f}]"
              + (f"  tune {row['mae_tune']:.2f}  held-out {row['mae_held_out']:.2f}" if tune else ""))
    if tune:
        print(f"Best on tuning minutes: {rows[0]['run']}")
    if args.compare:
        run_a, run_b = args.compare
        pred_a, _ = read_counts(args.run_dir / f"{run_a}_pedestrian_counts.csv")
        pred_b, _ = read_counts(args.run_dir / f"{run_b}_pedestrian_counts.csv")
        rng = random.Random(args.seed)
        diffs = []
        for _ in range(args.bootstrap):
            sample = [rng.choice(minutes) for _ in minutes]
            diffs.append(mae(pred_a, truth, sample) - mae(pred_b, truth, sample))
        diffs.sort()
        print(f"MAE({run_a}) - MAE({run_b}) = {mae(pred_a, truth, minutes) - mae(pred_b, truth, minutes):.2f}, "
              f"95% CI [{diffs[int(0.025 * args.bootstrap)]:.2f}, {diffs[int(0.975 * args.bootstrap) - 1]:.2f}]")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
