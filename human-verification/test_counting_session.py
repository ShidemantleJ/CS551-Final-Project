"""Tests for counting_session. Run from the repository root:

    python -m unittest discover human-verification
"""

import csv
import tempfile
import unittest
from pathlib import Path

from counting_session import CountingSession

FPS = 25.0
# 2.5 minutes at 25 fps, the frame rate of the idiap traffic-junction video.
TOTAL = int(150 * FPS)


def read_rows(path: Path) -> list[list[str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.reader(stream))


class CountingSessionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.session = CountingSession(Path("junction.avi"), FPS, TOTAL, "IF")

    def test_minutes_match_opencv_rule(self) -> None:
        s = self.session
        self.assertEqual(s.num_minutes, 3)
        self.assertEqual(s.minute_of(0), 0)
        self.assertEqual(s.minute_of(1499), 0)
        self.assertEqual(s.minute_of(1500), 1)
        self.assertEqual(s.minute_of(TOTAL - 1), 2)
        self.assertEqual(s.minute_bounds(2), (3000, TOTAL))

    def test_counts_undo_and_remove(self) -> None:
        s = self.session
        for frame in (10, 1499, 1500, 1600, 3200):
            s.add_event(frame)
        self.assertEqual(s.minute_counts(), [2, 2, 1])
        self.assertEqual(s.undo_last(), 3200)
        self.assertTrue(s.remove_event(1500))
        self.assertFalse(s.remove_event(1500))
        self.assertEqual(s.minute_counts(), [2, 1, 0])
        self.assertEqual(s.total, 3)
        with self.assertRaises(ValueError):
            s.add_event(TOTAL)

    def test_reviewed_requires_watching_the_minute(self) -> None:
        s = self.session
        s.mark_watched(0, 1499)
        s.mark_watched(3000, 3100)  # seeked into minute 3 and watched only a little
        self.assertEqual(s.reviewed_minutes(), [True, False, False])
        self.assertEqual(s.first_unwatched_frame(), 1500)

    def test_session_round_trip(self) -> None:
        s = self.session
        s.add_event(42)
        s.add_event(2000)
        s.mark_watched(0, 2100)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "session.json"
            s.save_session(path)
            loaded = CountingSession.load_session(path, Path("junction.avi"), FPS, TOTAL)
            self.assertEqual(loaded.events, [42, 2000])
            self.assertEqual(loaded.labeler, "IF")
            self.assertTrue(loaded.watched[:2101].all())
            self.assertFalse(loaded.watched[2101:].any())
            with self.assertRaises(ValueError):
                CountingSession.load_session(path, Path("other.avi"), FPS, TOTAL * 2)

    def test_truncate_drops_missing_frames(self) -> None:
        s = self.session
        s.add_event(100)
        s.add_event(3700)
        s.truncate(3600)
        self.assertEqual(s.total_frames, 3600)
        self.assertEqual(s.events, [100])
        self.assertEqual(s.num_minutes, 3)

    def test_csv_outputs(self) -> None:
        s = self.session
        for frame in (2000, 10, 3500):
            s.add_event(frame)
        s.mark_watched(0, 2999)
        with tempfile.TemporaryDirectory() as tmp:
            counts = Path(tmp) / "counts.csv"
            events = Path(tmp) / "events.csv"
            s.write_counts_csv(counts)
            s.write_events_csv(events)
            rows = read_rows(counts)
            self.assertEqual(rows[0], ["minute", "start_time_seconds", "end_time_seconds",
                                       "pedestrian_crossings", "reviewed"])
            self.assertEqual(rows[1:4], [["1", "0", "60", "1", "yes"],
                                         ["2", "60", "120", "1", "yes"],
                                         ["3", "120", "180", "1", "no"]])
            self.assertIn(["total_pedestrian_crossings", "3"], rows)
            self.assertIn(["reviewed_minutes", "2/3"], rows)
            event_rows = read_rows(events)
            self.assertEqual(event_rows[1], ["1", "10", "0.4", "1"])
            self.assertEqual([row[1] for row in event_rows[1:]], ["10", "2000", "3500"])


if __name__ == "__main__":
    unittest.main()
