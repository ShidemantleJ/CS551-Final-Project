"""Count pedestrians that pass through a selected crosswalk region.

OpenCV reads the video and lets the user mark the visible crosswalk as a
polygon. YOLO detects people and ByteTrack assigns IDs across sampled frames.
A track is counted once after its estimated foot point has entered the polygon
and it later leaves the polygon or reaches a video-frame edge. This edge rule
handles crosswalks that continue beyond the camera view.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any
import time

import cv2
import numpy as np


WINDOW_NAME = "Select crosswalk"


def select_crosswalk(frame: np.ndarray) -> np.ndarray:
    """Collect at least three clicked corners to define the crosswalk polygon."""
    points: list[tuple[int, int]] = []
    preview = frame.copy()

    def redraw() -> None:
        nonlocal preview
        preview = frame.copy()
        if points:
            for point in points:
                cv2.circle(preview, point, 5, (0, 255, 255), -1)
            if len(points) > 1:
                cv2.polylines(preview, [np.asarray(points, np.int32)], False, (0, 255, 255), 2)
        cv2.putText(preview, "Click crosswalk corners | Enter: finish | u: undo | Esc: cancel",
                    (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: Any) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))
            redraw()

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW_NAME, on_mouse)
    redraw()
    while True:
        cv2.imshow(WINDOW_NAME, preview)
        key = cv2.waitKey(20) & 0xFF
        if key in (10, 13) and len(points) >= 3:
            break
        if key in (ord("u"), 8) and points:
            points.pop()
            redraw()
        if key == 27:
            cv2.destroyWindow(WINDOW_NAME)
            raise RuntimeError("Crosswalk selection cancelled")
    cv2.destroyWindow(WINDOW_NAME)
    return np.asarray(points, dtype=np.int32)


def load_or_select_polygon(frame: np.ndarray, roi_path: Path | None) -> np.ndarray:
    # Reuse saved source-frame coordinates for the same camera view; otherwise
    # draw a new region and persist it so later runs do not need another setup.
    if roi_path and roi_path.exists():
        data = json.loads(roi_path.read_text(encoding="utf-8"))
        polygon = np.asarray(data["points"], dtype=np.int32)
        if polygon.ndim != 2 or polygon.shape[0] < 3 or polygon.shape[1] != 2:
            raise ValueError(f"Invalid crosswalk polygon in {roi_path}")
        return polygon
    polygon = select_crosswalk(frame)
    if roi_path:
        roi_path.parent.mkdir(parents=True, exist_ok=True)
        roi_path.write_text(json.dumps({"points": polygon.tolist()}, indent=2) + "\n", encoding="utf-8")
    return polygon


def write_csv(output: Path, counts: dict[int, int], observed_minutes: int,
              total_crossings: int, fps: float) -> None:
    # Include empty minutes so the spreadsheet represents the entire video,
    # including intervals in which no completed crossings were detected.
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["minute", "start_time_seconds", "end_time_seconds", "pedestrian_crossings"])
        for minute in range(observed_minutes):
            writer.writerow([minute + 1, minute * 60, (minute + 1) * 60, counts.get(minute, 0)])
        writer.writerow([])
        writer.writerow(["total_pedestrian_crossings", total_crossings])
        writer.writerow(["video_fps", round(fps, 3)])


def process_video(args: argparse.Namespace) -> None:
    if not 0 < args.scale <= 1:
        raise ValueError("--scale must be greater than 0 and at most 1")
    # Import here so the ROI helper can be used without the Ultralytics package.
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Ultralytics is required. Install with: pip install -r opencv/requirements.txt") from exc

    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {args.video}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    ok, first_frame = capture.read()
    if not ok:
        capture.release()
        raise RuntimeError("The video contains no readable frames")
    source_height, source_width = first_frame.shape[:2]
    polygon = load_or_select_polygon(first_frame, args.roi)
    # Sampling rate controls how often detection/tracking runs. Input frames
    # are still decoded in order, and source timestamps remain the time base.
    requested_processing_fps = args.processing_fps if args.processing_fps is not None else fps
    if not np.isfinite(requested_processing_fps) or requested_processing_fps <= 0:
        raise ValueError("--processing-fps must be greater than zero")
    processing_fps = min(requested_processing_fps, fps)
    output_width = max(1, int(round(source_width * args.scale)))
    output_height = max(1, int(round(source_height * args.scale)))
    # The ROI was drawn at source resolution, so scale its points together
    # with each resized frame before testing whether a person is inside it.
    processed_polygon = np.rint(polygon * args.scale).astype(np.int32)

    model = YOLO(args.model)
    minute_counts: dict[int, int] = defaultdict(int)
    # `entered` remembers tracks that have ever reached the crosswalk. A track
    # ID is counted only once, even if later detections leave and re-enter.
    entered: set[int] = set()
    counted: set[int] = set()
    source_frame_index = 0
    processed_frames = 0
    next_sample_time = 0.0
    writer = None
    if args.annotated:
        args.annotated.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(args.annotated), cv2.VideoWriter_fourcc(*"mp4v"),
                                 processing_fps, (output_width, output_height))

    try:
        while ok:
            # Compare each source-frame timestamp to the next desired sample
            # time. This supports non-integer rate ratios (for example, 29.97
            # FPS source video sampled at 10 FPS) without changing minute bins.
            timestamp = source_frame_index / fps
            if timestamp + 0.5 / fps >= next_sample_time:
                frame = first_frame
                if args.scale != 1.0:
                    frame = cv2.resize(frame, (output_width, output_height), interpolation=cv2.INTER_AREA)
                result = model.track(
                    frame, persist=True, tracker="bytetrack.yaml", classes=[0],
                    conf=args.confidence, iou=args.iou, verbose=False,
                )[0]
                canvas = frame.copy()
                cv2.polylines(canvas, [processed_polygon], True, (0, 255, 255), 2)
                frame_height, frame_width = frame.shape[:2]
                if result.boxes is not None and result.boxes.id is not None:
                    boxes = result.boxes.xyxy.cpu().numpy()
                    ids = result.boxes.id.int().cpu().tolist()
                    for box, track_id in zip(boxes, ids):
                        x1, y1, x2, y2 = box.astype(int)
                        # The box's bottom-center is a simple estimate of the
                        # pedestrian's feet. It is more representative of the
                        # ground location than the center of the full body box.
                        foot_point = (int((x1 + x2) / 2), int(y2))
                        # Draw the exact point used by the crossing rule.
                        cv2.circle(canvas, foot_point, 9, (0, 0, 255), -1)
                        inside = cv2.pointPolygonTest(processed_polygon, foot_point, False) >= 0
                        # A box touching any image boundary indicates the
                        # pedestrian may have continued along a crosswalk
                        # hidden beyond the camera's field of view.
                        exits_frame = x1 <= 0 or y1 <= 0 or x2 >= frame_width - 1 or y2 >= frame_height - 1
                        # Save this before updating `entered`: a new track first
                        # seen at the frame edge should not count immediately.
                        had_entered = track_id in entered
                        if inside:
                            entered.add(track_id)
                        # Count on leaving the marked region, or on reaching a
                        # frame edge after entering. The track ID guard avoids
                        # duplicate counts. The event belongs to this source
                        # timestamp's minute (minute 1 spans seconds 0–59.999).
                        if had_entered and track_id not in counted and (not inside or exits_frame):
                            counted.add(track_id)
                            minute_counts[int(timestamp // 60)] += 1
                        color = (0, 220, 0) if inside else (255, 120, 0)
                        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(canvas, f"ID {track_id}", (x1, max(20, y1 - 6)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
                cv2.putText(canvas, f"{len(counted)} completed crossings", (15, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                if writer:
                    writer.write(canvas)
                if args.preview:
                    cv2.imshow("Pedestrian crossing counter", canvas)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                processed_frames += 1
                next_sample_time += 1.0 / processing_fps
            # Advance source time on every decoded frame, including frames
            # skipped for inference, so event timing and duration stay correct.
            source_frame_index += 1
            ok, first_frame = capture.read()
    finally:
        capture.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()

    duration = source_frame_index / fps
    if frame_count > 0 and source_frame_index >= frame_count:
        duration = frame_count / fps
    observed_minutes = max(1, int(np.ceil(duration / 60)))
    write_csv(args.output, minute_counts, observed_minutes, len(counted), fps)
    print(f"Counted {len(counted)} completed crossings across {processed_frames} frames. CSV: {args.output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Track pedestrians and count completed crosswalk crossings.")
    parser.add_argument("video", type=Path, help="Input intersection video")
    parser.add_argument("-o", "--output", type=Path, default=Path("pedestrian_counts.csv"), help="Output CSV path")
    parser.add_argument("--model", default="yolo11n.pt", help="Ultralytics YOLO model or weights path")
    parser.add_argument("--roi", type=Path, default=Path("crosswalk_roi.json"), help="Polygon JSON; created on first run")
    parser.add_argument("--annotated", type=Path, help="Optional path for an annotated MP4 output")
    parser.add_argument("--confidence", type=float, default=0.25, help="Detection confidence threshold")
    parser.add_argument("--iou", type=float, default=0.7, help="NMS IoU threshold")
    parser.add_argument("--processing-fps", type=float, help="Maximum inference/tracking rate (default: source video FPS)")
    parser.add_argument("--scale", type=float, default=1.0,
                        help="Resize factor before inference, from greater than 0 to 1 (e.g. 0.5 halves each dimension)")
    parser.add_argument("--preview", action="store_true", help="Display annotated video while processing; press q to stop")
    return parser.parse_args()


if __name__ == "__main__":
    try:
        start = time.perf_counter()
        process_video(parse_args())
        end = time.perf_counter()
        print(f"Total runtime: {end - start:.6f}s")
    except (RuntimeError, ValueError, OSError, json.JSONDecodeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
