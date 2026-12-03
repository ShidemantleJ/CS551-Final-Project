# Intersection pedestrian counter

This application uses OpenCV for video handling and crosswalk selection, Ultralytics YOLO for pedestrian detection, and ByteTrack for maintaining pedestrian identities. It counts a tracked pedestrian once when they enter and then leave the selected crosswalk polygon. The CSV reports completed crossings by video minute, matching the human verification task described in the repository README.

## Setup

From the repository root, create and activate a Python environment, then install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r opencv/requirements.txt
```

YOLO weights are downloaded by Ultralytics on first use if they are not present locally. OpenCV's GUI support is required for drawing the crosswalk.

## Run

```bash
python opencv/video_processor.py path/to/intersection.mp4 \
  --output results/pedestrian_counts.csv \
  --roi results/crosswalk_roi.json \
  --processing-fps 10 \
  --scale 0.5 \
  --annotated results/annotated.mp4 \
  --preview
```

`--processing-fps` sets the maximum rate at which frames are sent to YOLO and ByteTrack; it defaults to the video's source FPS. For example, `--processing-fps 10` processes at most 10 frames per second. `--scale` resizes frames before inference and preview: `0.5` halves width and height (one quarter the pixels), while `1.0` keeps the original dimensions. The crosswalk is selected and saved in source-frame coordinates, then scaled automatically for inference. Minute buckets continue to use source-video timestamps. The annotated MP4 is written at the selected processing rate and resized dimensions.

Lower processing rates and smaller frames can reduce runtime, but may miss brief crossings or make distant pedestrians harder to detect. Compare the resulting counts with human labels before choosing settings.

On first run, click at least three crosswalk boundary points in the first frame and press Enter. Press `u` to undo a point or Escape to cancel. The polygon is saved to the ROI JSON and reused on later runs. Delete that file or pass a new `--roi` path to draw another polygon. The ROI coordinates are tied to the video's frame dimensions and camera view.

The preview is optional; `q` stops processing early. The output CSV includes one row for each observed video minute (including zero counts), a total, and the source frame rate. Counts are attributed to the minute in which the track exits the crosswalk.

## Hyperparameter experiments

Create or select the ROI once, then run the sweep with that saved polygon:

```bash
python opencv/hyperparameter_sweep.py path/to/intersection.mp4 \
  --roi path/to/crosswalk_roi.json \
  --output-dir results/hyperparameter_sweep
```

The script runs the defaults as a baseline, followed by one-at-a-time variants
for model, confidence threshold, IoU threshold, processing FPS, and scale. It
writes an individual pedestrian-count CSV for every run, plus `summary.csv` and
`summary.json` with the settings, total crossing count, status, and wall-clock
runtime. The numbered progress output shows the completed run count. Re-running
the command skips any run with a readable saved count CSV, so interrupted sweeps
resume automatically. Delete a run's CSV to force it to run again. Runtime
includes starting Python, loading the model, and processing the video, so it
reflects the cost of a complete run. The configured candidate values are at the
top of `opencv/hyperparameter_sweep.py` and can be edited for the experiment.
Every trial uses the same ROI and starts a fresh tracker.

## Counting behavior and limits

- Only COCO's person class is tracked.
- A crossing is counted after the estimated foot point (the bottom-center of the person's detection box) enters the polygon and then leaves it, or the tracked box reaches the edge of the video frame. The frame-edge rule covers crosswalks that continue out of view. Someone who remains inside the polygon and frame at the end of the video is not counted.
- ByteTrack IDs can fragment during occlusion or merge nearby people. The total is therefore an estimate and should be compared with human labels.
- The default model is `yolo11n.pt`; pass `--model` with another Ultralytics model or local weights as needed.

```text
python opencv/video_processor.py --help
```
