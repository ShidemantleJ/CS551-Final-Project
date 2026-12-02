"""Data model for manual pedestrian-crossing counts (no GUI code).

A labeler records one event per completed crossing at the video frame where
the pedestrian leaves the crosswalk. Events are grouped into video minutes
with the same rule as ``opencv/video_processor.py`` so the two CSVs can be
compared row by row.

The session also tracks which frames the labeler actually played through.
A minute counts as "reviewed" only when nearly all of its frames were
watched, so minutes skipped by seeking are not reported as zero crossings.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

# Share of a minute's frames that must have been played before the minute
# is treated as reviewed. Slightly below 1.0 to tolerate single-frame gaps
# around seeks.
REVIEWED_THRESHOLD = 0.99
SESSION_VERSION = 1


class CountingSession:
    def __init__(self, video_path: Path | str, fps: float, total_frames: int, labeler: str) -> None:
        if total_frames <= 0:
            raise ValueError("Video must contain at least one frame")
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Frame rate must be positive")
        self.video_path = Path(video_path)
        self.fps = float(fps)
        self.total_frames = int(total_frames)
        self.labeler = labeler
        # Same expression as the OpenCV counter: frame_index // int(fps * 60).
        self.frames_per_minute = max(1, int(self.fps * 60))
        # Event frames in the order they were recorded (used for undo).
        self.events: list[int] = []
        self.watched = np.zeros(self.total_frames, dtype=bool)

    # ----- minutes -------------------------------------------------------
    @property
    def num_minutes(self) -> int:
        duration = self.total_frames / self.fps
        return max(1, math.ceil(duration / 60))

    def minute_of(self, frame: int) -> int:
        """Zero-based minute index for a frame."""
        return min(frame // self.frames_per_minute, self.num_minutes - 1)

    def minute_bounds(self, minute: int) -> tuple[int, int]:
        """First frame and one-past-last frame for a zero-based minute."""
        start = minute * self.frames_per_minute
        end = self.total_frames if minute == self.num_minutes - 1 else min(
            self.total_frames, start + self.frames_per_minute)
        return start, end

    def minute_counts(self) -> list[int]:
        counts = [0] * self.num_minutes
        for frame in self.events:
            counts[self.minute_of(frame)] += 1
        return counts

    def minute_reviewed(self, minute: int) -> bool:
        start, end = self.minute_bounds(minute)
        if end <= start:
            return False
        return float(self.watched[start:end].mean()) >= REVIEWED_THRESHOLD

    def reviewed_minutes(self) -> list[bool]:
        return [self.minute_reviewed(m) for m in range(self.num_minutes)]

    # ----- events ---------------------------------------------------------
    def add_event(self, frame: int) -> None:
        if not 0 <= frame < self.total_frames:
            raise ValueError(f"Frame {frame} is outside the video")
        self.events.append(int(frame))

    def undo_last(self) -> int | None:
        return self.events.pop() if self.events else None

    def remove_event(self, frame: int) -> bool:
        """Remove the most recently recorded event at ``frame``."""
        for index in range(len(self.events) - 1, -1, -1):
            if self.events[index] == frame:
                del self.events[index]
                return True
        return False

    @property
    def total(self) -> int:
        return len(self.events)

    def truncate(self, total_frames: int) -> None:
        """Shorten the video when fewer frames are readable than the file reported."""
        if 0 < total_frames < self.total_frames:
            self.total_frames = total_frames
            self.watched = self.watched[:total_frames].copy()
            self.events = [frame for frame in self.events if frame < total_frames]

    # ----- coverage -------------------------------------------------------
    def mark_watched(self, start: int, end: int) -> None:
        """Mark frames start..end (inclusive) as played."""
        start = max(0, start)
        end = min(self.total_frames - 1, end)
        if end >= start:
            self.watched[start:end + 1] = True

    def first_unwatched_frame(self) -> int:
        unwatched = np.flatnonzero(~self.watched)
        return int(unwatched[0]) if unwatched.size else self.total_frames - 1

    def _watched_intervals(self) -> list[list[int]]:
        padded = np.concatenate(([False], self.watched, [False])).astype(np.int8)
        changes = np.flatnonzero(np.diff(padded))
        return [[int(s), int(e) - 1] for s, e in zip(changes[::2], changes[1::2])]

    # ----- persistence ----------------------------------------------------
    def to_json(self) -> dict:
        return {
            "version": SESSION_VERSION,
            "video": self.video_path.name,
            "fps": self.fps,
            "total_frames": self.total_frames,
            "labeler": self.labeler,
            "events": self.events,
            "watched_intervals": self._watched_intervals(),
        }

    def save_session(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_json(), indent=1) + "\n", encoding="utf-8")
        tmp.replace(path)  # atomic, so a crash never leaves a half-written file

    @classmethod
    def load_session(cls, path: Path, video_path: Path, fps: float, total_frames: int) -> "CountingSession":
        data = json.loads(path.read_text(encoding="utf-8"))
        saved_total = int(data.get("total_frames", -1))
        # A saved total slightly below the reported one means the video was truncated
        # (see ``truncate``); anything else suggests a different video.
        if not 0.95 * total_frames <= saved_total <= total_frames:
            raise ValueError(
                f"Saved session has {saved_total} frames but the video has {total_frames}; "
                "it was probably made for a different video")
        session = cls(video_path, fps, saved_total, str(data["labeler"]))
        for frame in data.get("events", []):
            session.add_event(int(frame))
        for start, end in data.get("watched_intervals", []):
            session.mark_watched(int(start), int(end))
        return session

    def write_counts_csv(self, path: Path) -> None:
        """Per-minute counts in the OpenCV counter's format plus a reviewed column."""
        path.parent.mkdir(parents=True, exist_ok=True)
        counts = self.minute_counts()
        reviewed = self.reviewed_minutes()
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["minute", "start_time_seconds", "end_time_seconds",
                             "pedestrian_crossings", "reviewed"])
            for minute in range(self.num_minutes):
                writer.writerow([minute + 1, minute * 60, (minute + 1) * 60, counts[minute],
                                 "yes" if reviewed[minute] else "no"])
            writer.writerow([])
            writer.writerow(["total_pedestrian_crossings", self.total])
            writer.writerow(["video_fps", round(self.fps, 3)])
            writer.writerow(["labeler", self.labeler])
            writer.writerow(["video", self.video_path.name])
            writer.writerow(["reviewed_minutes", f"{sum(reviewed)}/{self.num_minutes}"])

    def write_events_csv(self, path: Path) -> None:
        """One row per counted crossing, sorted by time, for auditing."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["event", "frame", "time_seconds", "minute"])
            for number, frame in enumerate(sorted(self.events), start=1):
                writer.writerow([number, frame, round(frame / self.fps, 3), self.minute_of(frame) + 1])


def format_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    minutes, secs = divmod(seconds, 60)
    return f"{int(minutes):02d}:{secs:05.2f}"
