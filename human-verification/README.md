# Manual pedestrian crossing counter (human verification)

This desktop app lets a person watch an intersection video and press a key each time a pedestrian finishes crossing. It writes a per-minute CSV in the same format as `opencv/video_processor.py`, so the automated counts can be scored against human labels minute by minute.

## Setup

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r human-verification/requirements.txt
```

The app uses Tkinter, which ships with Python on Windows and macOS. On Ubuntu/Debian, install it with `sudo apt install python3-tk`.

Download the video from the [idiap Traffic Junction page](https://www.idiap.ch/~odobez/RESSOURCES/DataRelease-TrafficJunction.php). The full video (`traffic-junction.avi`) is 44.13 minutes long, 25 fps, 360×288. It is git-ignored, so keep it in the repository root.

## Run

```bash
python human-verification/manual_counter.py traffic-junction.avi --labeler IF --roi crosswalk_roi.json
```

- `--labeler` is your name or initials. It goes into the output file names so two labelers never overwrite each other. If you leave it out, the app asks.
- `--roi` is optional. It draws the crosswalk outline saved by the OpenCV tool on the video. **Recommended:** it makes humans and the model count against the same crosswalk.
- Without a video argument, use **File ▸ Open video**.

## Keyboard controls

| Key | Action |
| --- | --- |
| Space | Play / pause |
| C or Enter | Count a crossing at the current moment |
| Z or Backspace | Undo the last count |
| Delete | Remove the count selected in the list |
| Left / Right | Back / forward 5 seconds |
| `,` / `.` | Previous / next frame (pauses) |
| Up / Down | Faster / slower (0.25x – 4x) |
| M | Toggle "pause at end of each minute" |
| Ctrl+S | Save results |

Other ways to navigate:
- Click a row in **Per-minute counts** to jump to the start of that minute.
- Double-click a counted crossing to jump 2 seconds before it and re-watch it.

By default, playback pauses on the last frame of every minute so you can check that minute's count before going on. Press Space to continue.

## Labeling rules

Agree on these with your co-labeler **before** labeling. Write down any changes so your labels stay consistent.

1. **What counts:** one count per person who walks across the road on the marked crosswalk (the yellow zebra crossing).
2. **When to press C:** the moment the person steps off the crosswalk on the far side. This matches the OpenCV rule, which counts a track when it leaves the crosswalk polygon, so both methods put a crossing in the same minute.
3. **Groups:** count each person separately. Pause or slow down for groups.
4. **Do not count:** cyclists, people who step onto the crosswalk and turn back, people walking along the curb, or people crossing away from the crosswalk. Note jaywalkers separately if you want them.
5. **Unsure?** Rewind with Left, or slow down with Down, before deciding. If you counted by mistake, use Z, or select the count and press Delete.

## Output files

Results are written to `human-verification/results/`. Change this with `--output-dir`.

| File | Contents |
| --- | --- |
| `<video>_<labeler>_counts.csv` | One row per video minute: `minute, start_time_seconds, end_time_seconds, pedestrian_crossings, reviewed`. A footer gives the total, frame rate, labeler, video and reviewed-minute count. |
| `<video>_<labeler>_events.csv` | One row per counted crossing: `event, frame, time_seconds, minute`. Use it to audit individual counts. |
| `<video>_<labeler>_session.json` | Autosave written after every count. Reopen the same video with the same labeler name to resume where you left off. |

**How the CSV matches the OpenCV output:**
- The first four columns use the same names.
- Minutes are assigned the same way: `frame // int(fps * 60)`.
- The extra `reviewed` column is `yes` only when at least 99% of that minute's frames were played. A minute you skipped by seeking is marked `no`, so it is not mistaken for a true zero. Exclude `reviewed = no` minutes when comparing.

## Tests

```bash
python -m unittest discover human-verification
```

The tests cover minute assignment, undo/remove, reviewed-minute tracking, session save and resume, and the CSV formats.
