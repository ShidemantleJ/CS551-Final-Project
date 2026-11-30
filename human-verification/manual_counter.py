"""Desktop tool for manually counting pedestrian crossings per video minute.

Play the intersection video, press C each time a pedestrian finishes crossing,
and export a per-minute CSV in the same format as the OpenCV counter. See
human-verification/README.md for the labeling rules and keyboard controls.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from counting_session import CountingSession, format_time

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "results"
SPEEDS = [0.25, 0.5, 1.0, 2.0, 4.0]
SEEK_SECONDS = 5
FLASH_MS = 350
KEY_TAG = "CounterKeys"

HELP_TEXT = (
    "Space  play / pause\n"
    "C or Enter  count a crossing\n"
    "Z or Backspace  undo last count\n"
    "Delete  remove selected count\n"
    "Left / Right  back / forward 5 s\n"
    ", / .  previous / next frame\n"
    "Up / Down  faster / slower\n"
    "M  toggle pause at end of minute\n"
    "Ctrl+S  save results"
)


def safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", text.strip()).strip("_")


class ManualCounterApp:
    def __init__(self, root: tk.Tk, args: argparse.Namespace) -> None:
        self.root = root
        self.output_dir: Path = args.output_dir
        self.scale_arg: float | None = args.scale
        self.labeler: str | None = safe_name(args.labeler) if args.labeler else None

        self.capture: cv2.VideoCapture | None = None
        self.session: CountingSession | None = None
        self.frame: np.ndarray | None = None
        self.pos = 0
        self.playing = False
        self.speed_index = SPEEDS.index(1.0)
        self.after_id: str | None = None
        self.flash_until = 0.0
        self.polygon: np.ndarray | None = None
        self.unsaved = False
        self.scale = 2.0
        self.photo: ImageTk.PhotoImage | None = None

        self.pause_at_minute = tk.BooleanVar(value=True)
        self._build_ui()
        self._bind_keys()
        root.protocol("WM_DELETE_WINDOW", self.on_close)

        if args.roi:
            self.load_roi(args.roi)
        if args.video:
            self.root.after(50, lambda: self.open_video(args.video))

    # ----- layout -----------------------------------------------------------
    def _build_ui(self) -> None:
        self.root.title("Manual pedestrian crossing counter")
        main = ttk.Frame(self.root, padding=8)
        main.grid(sticky="nsew")
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)

        left = ttk.Frame(main)
        left.grid(row=0, column=0, sticky="nsew")
        self.video_label = tk.Label(left, bg="black", text="Open a video to begin  (File ▸ Open video)",
                                    fg="white", width=90, height=30)
        self.video_label.grid(row=0, column=0, columnspan=6, sticky="nsew")

        self.slider_var = tk.DoubleVar(value=0)
        self.slider = ttk.Scale(left, from_=0, to=1, variable=self.slider_var, orient="horizontal")
        self.slider.grid(row=1, column=0, columnspan=6, sticky="ew", pady=(6, 2))
        self.slider.bind("<ButtonPress-1>", lambda _e: self.pause())
        self.slider.bind("<ButtonRelease-1>", lambda _e: self.seek(int(self.slider_var.get())))

        self.play_button = ttk.Button(left, text="▶ Play", command=self.toggle_play, width=9)
        self.play_button.grid(row=2, column=0, sticky="w")
        ttk.Button(left, text="Count crossing (C)", command=self.count_crossing).grid(row=2, column=1, padx=4)
        ttk.Button(left, text="Undo (Z)", command=self.undo).grid(row=2, column=2, padx=4)
        self.speed_label = ttk.Label(left, text="Speed 1x")
        self.speed_label.grid(row=2, column=3, padx=8)
        ttk.Checkbutton(left, text="Pause at end of each minute (M)",
                        variable=self.pause_at_minute).grid(row=2, column=4, padx=4)
        self.time_label = ttk.Label(left, text="00:00.00 / 00:00.00", font=("TkFixedFont", 11))
        self.time_label.grid(row=2, column=5, sticky="e")
        left.columnconfigure(5, weight=1)

        self.message_label = ttk.Label(left, text="", foreground="#b35c00", font=("TkDefaultFont", 11, "bold"))
        self.message_label.grid(row=3, column=0, columnspan=6, sticky="w", pady=(4, 0))

        right = ttk.Frame(main, padding=(10, 0, 0, 0))
        right.grid(row=0, column=1, sticky="ns")
        self.labeler_label = ttk.Label(right, text="Labeler: —")
        self.labeler_label.grid(row=0, column=0, sticky="w")
        self.minute_label = ttk.Label(right, text="Minute — of —", font=("TkDefaultFont", 12, "bold"))
        self.minute_label.grid(row=1, column=0, sticky="w", pady=(6, 0))
        self.minute_count_label = ttk.Label(right, text="This minute: 0", font=("TkDefaultFont", 20, "bold"))
        self.minute_count_label.grid(row=2, column=0, sticky="w")
        self.total_label = ttk.Label(right, text="Total crossings: 0")
        self.total_label.grid(row=3, column=0, sticky="w")

        ttk.Label(right, text="Per-minute counts (click to jump)").grid(row=4, column=0, sticky="w", pady=(10, 0))
        self.minute_tree = ttk.Treeview(right, columns=("minute", "count", "reviewed"), show="headings",
                                        height=9, selectmode="browse")
        for column, title, width in (("minute", "Minute", 60), ("count", "Crossings", 75), ("reviewed", "Reviewed", 75)):
            self.minute_tree.heading(column, text=title)
            self.minute_tree.column(column, width=width, anchor="center")
        self.minute_tree.grid(row=5, column=0, sticky="ew")
        self.minute_tree.bind("<ButtonRelease-1>", self._on_minute_click)

        ttk.Label(right, text="Counted crossings (double-click to review)").grid(row=6, column=0, sticky="w", pady=(10, 0))
        self.event_tree = ttk.Treeview(right, columns=("n", "time", "minute"), show="headings",
                                       height=8, selectmode="browse")
        for column, title, width in (("n", "#", 40), ("time", "Time", 95), ("minute", "Minute", 75)):
            self.event_tree.heading(column, text=title)
            self.event_tree.column(column, width=width, anchor="center")
        self.event_tree.grid(row=7, column=0, sticky="ew")
        self.event_tree.bind("<Double-1>", self._on_event_double_click)

        ttk.Label(right, text=HELP_TEXT, justify="left", foreground="#555").grid(row=8, column=0, sticky="w", pady=(10, 0))
        ttk.Button(right, text="Save results (Ctrl+S)", command=self.save_results).grid(row=9, column=0, sticky="ew", pady=(10, 0))

        menu = tk.Menu(self.root)
        file_menu = tk.Menu(menu, tearoff=False)
        file_menu.add_command(label="Open video…", command=self.choose_video)
        file_menu.add_command(label="Load crosswalk outline (ROI JSON)…", command=self.choose_roi)
        file_menu.add_command(label="Save results", command=self.save_results)
        file_menu.add_separator()
        file_menu.add_command(label="Quit", command=self.on_close)
        menu.add_cascade(label="File", menu=file_menu)
        self.root.config(menu=menu)

    def _bind_keys(self) -> None:
        bindings = {
            "<space>": lambda e: self.toggle_play(),
            "<KeyPress-c>": lambda e: self.count_crossing(),
            "<KeyPress-C>": lambda e: self.count_crossing(),
            "<Return>": lambda e: self.count_crossing(),
            "<KeyPress-z>": lambda e: self.undo(),
            "<KeyPress-Z>": lambda e: self.undo(),
            "<BackSpace>": lambda e: self.undo(),
            "<Delete>": lambda e: self.delete_selected_event(),
            "<Left>": lambda e: self.seek_relative(-SEEK_SECONDS),
            "<Right>": lambda e: self.seek_relative(SEEK_SECONDS),
            "<comma>": lambda e: self.step_frame(-1),
            "<period>": lambda e: self.step_frame(1),
            "<Up>": lambda e: self.change_speed(1),
            "<Down>": lambda e: self.change_speed(-1),
            "<KeyPress-m>": lambda e: self.pause_at_minute.set(not self.pause_at_minute.get()),
            "<Control-s>": lambda e: self.save_results(),
        }
        for sequence, handler in bindings.items():
            # Returning "break" stops the widget's own handling, so Space does not also
            # press a focused button and arrow keys do not move a table selection.
            self.root.bind_class(KEY_TAG, sequence, lambda e, h=handler: (h(e), "break")[1])
        self._add_key_tag(self.root)

    def _add_key_tag(self, widget: tk.Misc) -> None:
        tags = widget.bindtags()
        if KEY_TAG not in tags:
            widget.bindtags((KEY_TAG,) + tags)
        for child in widget.winfo_children():
            self._add_key_tag(child)

    # ----- opening files ----------------------------------------------------
    def choose_video(self) -> None:
        path = filedialog.askopenfilename(
            title="Open intersection video",
            filetypes=[("Video files", "*.avi *.mp4 *.mov *.mkv *.ogv"), ("All files", "*.*")])
        if path:
            self.open_video(Path(path))

    def choose_roi(self) -> None:
        path = filedialog.askopenfilename(title="Crosswalk outline JSON",
                                          filetypes=[("JSON", "*.json"), ("All files", "*.*")])
        if path:
            self.load_roi(Path(path))
            self.render()

    def load_roi(self, path: Path) -> None:
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            polygon = np.asarray(data["points"], dtype=np.int32)
            if polygon.ndim != 2 or polygon.shape[0] < 3 or polygon.shape[1] != 2:
                raise ValueError("expected a list of at least three [x, y] points")
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
            messagebox.showerror("Crosswalk outline", f"Could not load {path}:\n{error}")
            return
        self.polygon = polygon

    def _ask_labeler(self) -> bool:
        while not self.labeler:
            answer = simpledialog.askstring(
                "Labeler", "Your name or initials (used in the output file names):", parent=self.root)
            if answer is None:
                return False
            self.labeler = safe_name(answer)
        self.labeler_label.config(text=f"Labeler: {self.labeler}")
        return True

    def open_video(self, path: Path) -> None:
        path = Path(path)
        if self.session and not self._confirm_discard():
            return
        if not self._ask_labeler():
            return
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            messagebox.showerror("Open video", f"Could not open {path}")
            return
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 0:
            fps = 25.0
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            messagebox.showerror("Open video", "Could not read the number of frames in this video.")
            capture.release()
            return

        self.pause()
        if self.capture:
            self.capture.release()
        self.capture = capture
        session_path = self._output_path(path, "session.json")
        session = None
        if session_path.exists() and messagebox.askyesno(
                "Resume", f"Found a saved session for {self.labeler} on this video.\nResume where you left off?"):
            try:
                session = CountingSession.load_session(session_path, path, fps, total)
            except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
                messagebox.showwarning("Resume", f"Could not load the saved session:\n{error}\nStarting fresh.")
        self.session = session or CountingSession(path, fps, total, self.labeler)
        self.unsaved = False

        ok, frame = capture.read()
        if not ok:
            messagebox.showerror("Open video", "The video contains no readable frames.")
            return
        self.frame, self.pos = frame, 0
        height, width = frame.shape[:2]
        self.scale = self.scale_arg or max(1.0, min(3.0, 900 / width, 650 / height))
        self.video_label.config(width=0, height=0, text="")
        self.slider.config(to=max(1, total - 1))
        self.root.title(f"Manual pedestrian crossing counter — {path.name}")
        if self.polygon is not None and (self.polygon[:, 0].max() >= width or self.polygon[:, 1].max() >= height):
            messagebox.showwarning("Crosswalk outline",
                                   "The crosswalk outline lies outside this video's frame; it was made for a different video.")
            self.polygon = None

        start = self.session.first_unwatched_frame() if session else 0
        if start > 0:
            self.seek(start)
        else:
            self.session.mark_watched(0, 0)
        self.refresh_tables()
        self.update_status()
        self.render()
        self.root.focus_set()

    # ----- playback ---------------------------------------------------------
    @property
    def speed(self) -> float:
        return SPEEDS[self.speed_index]

    def toggle_play(self) -> None:
        if not self.session:
            return
        if self.playing:
            self.pause()
        else:
            if self.pos >= self.session.total_frames - 1:
                return
            self.playing = True
            self.message_label.config(text="")
            self.play_button.config(text="⏸ Pause")
            self._tick()

    def pause(self) -> None:
        self.playing = False
        self.play_button.config(text="▶ Play")
        if self.after_id:
            self.root.after_cancel(self.after_id)
            self.after_id = None

    def change_speed(self, delta: int) -> None:
        self.speed_index = min(len(SPEEDS) - 1, max(0, self.speed_index + delta))
        self.speed_label.config(text=f"Speed {self.speed:g}x")

    def _tick(self) -> None:
        if not self.playing or not self.session:
            return
        started = time.perf_counter()
        step = max(1, round(self.speed)) if self.speed >= 1 else 1
        boundary_frame = None
        if self.pause_at_minute.get():
            minute = self.session.minute_of(self.pos)
            _start, end = self.session.minute_bounds(minute)
            last_frame_of_minute = end - 1
            if self.pos < last_frame_of_minute:
                step = min(step, last_frame_of_minute - self.pos)
                boundary_frame = last_frame_of_minute
        if not self._advance(step):
            self._on_video_end()
            return
        self.render()
        self.update_status()
        if boundary_frame is not None and self.pos == boundary_frame and self.pos < self.session.total_frames - 1:
            self._on_minute_end(self.session.minute_of(self.pos))
            return
        if self.pos >= self.session.total_frames - 1:
            self._on_video_end()
            return
        elapsed_ms = (time.perf_counter() - started) * 1000
        delay = int(step * 1000 / (self.session.fps * self.speed) - elapsed_ms)
        self.after_id = self.root.after(max(1, delay), self._tick)

    def _advance(self, frames: int) -> bool:
        """Read the next ``frames`` frames sequentially and mark them watched."""
        assert self.capture and self.session
        for _ in range(frames - 1):
            if not self.capture.grab():
                return self._truncate_at(self.pos)
        ok, frame = self.capture.read()
        if not ok:
            return self._truncate_at(self.pos)
        previous = self.pos
        self.pos = min(self.pos + frames, self.session.total_frames - 1)
        self.frame = frame
        self.session.mark_watched(previous + 1, self.pos)
        return True

    def _truncate_at(self, last_frame: int) -> bool:
        """Some files report more frames than they contain; end the video at the last readable one."""
        assert self.session and self.capture
        if last_frame < self.session.total_frames - 1:
            self.session.truncate(last_frame + 1)
            self.slider.config(to=max(1, last_frame))
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, last_frame + 1)
        return False

    def seek(self, frame: int) -> None:
        if not self.capture or not self.session:
            return
        frame = int(min(max(0, frame), self.session.total_frames - 1))
        self.capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, image = self.capture.read()
        if not ok:
            return
        self.frame, self.pos = image, frame
        self.render()
        self.update_status()

    def seek_relative(self, seconds: float) -> None:
        if self.session:
            self.seek(self.pos + int(round(seconds * self.session.fps)))

    def step_frame(self, delta: int) -> None:
        if not self.session:
            return
        self.pause()
        if delta > 0 and self.pos < self.session.total_frames - 1:
            if self._advance(1):
                self.render()
                self.update_status()
        elif delta < 0:
            self.seek(self.pos - 1)

    def _on_minute_end(self, minute: int) -> None:
        self.pause()
        count = self.session.minute_counts()[minute]
        self.message_label.config(
            text=f"End of minute {minute + 1}: {count} crossing(s) recorded. "
                 "Check the count, then press Space to continue.")
        self.refresh_tables()
        self.autosave()

    def _on_video_end(self) -> None:
        self.pause()
        self.refresh_tables()
        self.update_status()
        self.autosave()
        reviewed = sum(self.session.reviewed_minutes())
        self.message_label.config(text=f"End of video. {reviewed}/{self.session.num_minutes} minutes reviewed.")
        if messagebox.askyesno("End of video", "The video has finished. Save the results now?"):
            self.save_results()

    # ----- counting ---------------------------------------------------------
    def count_crossing(self) -> None:
        if not self.session:
            return
        self.session.add_event(self.pos)
        self.unsaved = True
        self.flash_until = time.perf_counter() + FLASH_MS / 1000
        self.root.after(FLASH_MS + 10, self.render)
        self.after_count_change()

    def undo(self) -> None:
        if self.session and self.session.undo_last() is not None:
            self.unsaved = True
            self.after_count_change()

    def delete_selected_event(self) -> None:
        if not self.session:
            return
        selection = self.event_tree.selection()
        if not selection:
            return
        frame = int(selection[0].split("-")[0])
        if self.session.remove_event(frame):
            self.unsaved = True
            self.after_count_change()

    def after_count_change(self) -> None:
        self.refresh_tables()
        self.update_status()
        self.render()
        self.autosave()

    # ----- display ----------------------------------------------------------
    def render(self) -> None:
        if self.frame is None:
            return
        image = cv2.resize(self.frame, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_LINEAR)
        if self.polygon is not None:
            points = np.round(self.polygon * self.scale).astype(np.int32)
            cv2.polylines(image, [points], True, (0, 255, 255), 2)
        if time.perf_counter() < self.flash_until:
            cv2.rectangle(image, (0, 0), (image.shape[1] - 1, image.shape[0] - 1), (0, 200, 0), 10)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        self.photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.video_label.config(image=self.photo)

    def update_status(self) -> None:
        if not self.session:
            return
        s = self.session
        minute = s.minute_of(self.pos)
        self.time_label.config(text=f"{format_time(self.pos / s.fps)} / {format_time(s.total_frames / s.fps)}")
        self.minute_label.config(text=f"Minute {minute + 1} of {s.num_minutes}")
        self.minute_count_label.config(text=f"This minute: {s.minute_counts()[minute]}")
        self.total_label.config(text=f"Total crossings: {s.total}")
        self.slider_var.set(self.pos)
        row = str(minute)
        if self.minute_tree.exists(row) and self.minute_tree.selection() != (row,):
            self.minute_tree.selection_set(row)
            self.minute_tree.see(row)

    def refresh_tables(self) -> None:
        if not self.session:
            return
        counts = self.session.minute_counts()
        reviewed = self.session.reviewed_minutes()
        self.minute_tree.delete(*self.minute_tree.get_children())
        for minute, (count, done) in enumerate(zip(counts, reviewed)):
            self.minute_tree.insert("", "end", iid=str(minute), values=(minute + 1, count, "✓" if done else ""))
        self.event_tree.delete(*self.event_tree.get_children())
        for number, frame in enumerate(sorted(self.session.events), start=1):
            self.event_tree.insert("", "end", iid=f"{frame}-{number}",
                                   values=(number, format_time(frame / self.session.fps),
                                           self.session.minute_of(frame) + 1))
        children = self.event_tree.get_children()
        if children:
            self.event_tree.see(children[-1])

    def _on_minute_click(self, event: tk.Event) -> None:
        row = self.minute_tree.identify_row(event.y)
        if row and self.session:
            minute = int(row)
            if self.session.minute_of(self.pos) != minute:
                self.pause()
                self.seek(self.session.minute_bounds(minute)[0])

    def _on_event_double_click(self, _event: tk.Event) -> None:
        selection = self.event_tree.selection()
        if selection and self.session:
            frame = int(selection[0].split("-")[0])
            self.pause()
            # Jump a little before the event so the crossing can be re-watched.
            self.seek(frame - int(2 * self.session.fps))

    # ----- saving -----------------------------------------------------------
    def _output_path(self, video: Path, suffix: str) -> Path:
        return self.output_dir / f"{video.stem}_{self.labeler}_{suffix}"

    def autosave(self) -> None:
        if self.session:
            try:
                self.session.save_session(self._output_path(self.session.video_path, "session.json"))
            except OSError as error:
                self.message_label.config(text=f"Autosave failed: {error}")

    def save_results(self) -> None:
        if not self.session:
            return
        self.autosave()
        counts_path = self._output_path(self.session.video_path, "counts.csv")
        events_path = self._output_path(self.session.video_path, "events.csv")
        try:
            self.session.write_counts_csv(counts_path)
            self.session.write_events_csv(events_path)
        except OSError as error:
            messagebox.showerror("Save results", f"Could not save results:\n{error}")
            return
        self.unsaved = False
        reviewed = sum(self.session.reviewed_minutes())
        note = "" if reviewed == self.session.num_minutes else (
            f"\n\nOnly {reviewed} of {self.session.num_minutes} minutes are fully reviewed; "
            "the others are marked reviewed=no in the CSV.")
        messagebox.showinfo("Results saved", f"Saved:\n{counts_path}\n{events_path}{note}")

    def _confirm_discard(self) -> bool:
        if not self.unsaved:
            return True
        answer = messagebox.askyesnocancel(
            "Unsaved results", "Export the results CSV before continuing?\n(Your counts are autosaved either way.)")
        if answer is None:
            return False
        if answer:
            self.save_results()
        return True

    def on_close(self) -> None:
        if self.session:
            self.autosave()
            if not self._confirm_discard():
                return
        self.pause()
        if self.capture:
            self.capture.release()
        self.root.destroy()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Manually count pedestrian crossings per video minute.")
    parser.add_argument("video", type=Path, nargs="?", help="Intersection video (or choose one in the app)")
    parser.add_argument("--labeler", help="Your name or initials; used in output file names")
    parser.add_argument("--roi", type=Path, help="Crosswalk outline JSON from the OpenCV tool, drawn as a guide")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help=f"Folder for results (default: {DEFAULT_OUTPUT_DIR})")
    parser.add_argument("--scale", type=float, help="Display zoom factor (default: fit to about 900 px wide)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.video and not args.video.exists():
        print(f"Error: video not found: {args.video}", file=sys.stderr)
        sys.exit(1)
    root = tk.Tk()
    ManualCounterApp(root, args)
    root.mainloop()


if __name__ == "__main__":
    main()
