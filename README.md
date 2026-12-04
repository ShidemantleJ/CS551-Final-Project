# CS551 Final Project
This project solves a problem for PROACT, a research project involving transportation safety conducted (in part) by graduate students at The University of Alabama. The issue is that researchers currently do not have access to pedestrian information (e.g. the count of pedestrians per minute at any given intersection) when building traffic simulations.

The purpose of our project is to create and test a solution which:
- Takes surveillance camera footage from an intersection as input
- Uses Computer Vision to count the number of pedestrians crossing the intersection over every minute of the video
- Outputs a spreadsheet with this information, along with other relevant statistics

To create and verify our approach, we separate the project into 2 parts:
- /human-verification - contains a desktop application used to take a traffic video as input, allow human labelers to manually count pedestrians every minute, and store the count at the end of each minute. Once the video is over, store the results in a .csv file.
- /opencv - contains an OpenCV-powered desktop application which automates the pedestrian-counting task in the /human-verification folder

We will be using the traffic junction video sample from idiap.ch for our human verification and initial testing:
https://www.idiap.ch/~odobez/RESSOURCES/DataRelease-TrafficJunction.php

# Usage Instructions for PROACT Researchers
## Dependency Installation
To use our automatic pedestrian counter, you must run:

python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r opencv/requirements.txt

To install the dependencies.

## Required and Optional Arguments
To run the prototype, you must run:

python opencv/video_processor.py PATH_TO_INTERSECTION.mp4 \
  --output PEDESTRIAN_COUNT_CSV_PATH \
  --roi ROI_PATH \
  --processing-fps FPS \
  --scale SCALE \
  --iou IOU \
  --annotated ANNOTATED_MP4_PATH \
  --preview

It should be noted that, except for PATH_TO_INTERSECTION.mp4, all arguments are optional.

## Normal Operation
If you are dealing with a new camera angle, we recommend that you first run:

python opencv/video_processor.py PATH_TO_INTERSECTION.mp4 \
  --preview

This will allow you to select a polygon for the crosswalk you would like to track pedestrian traffic across.
After you finish selecting the crosswalk, you can press enter and watch as the program tracks pedestrians and counts crossing events.

## Advanced settings
After running the program once using default settings, you can test different hyperparameters with the following optional command-line arguments (WARNING: hyperparameter changes could have wildly different results based on the resolution and condition of the source video. Be sure to verify the output of our prototype on a sample of video before applying it to much longer footage):

--processing-fps - You can specify a processing-fps of any FPS less than the source, which will force the prototype to skip frames. Using a lower processing FPS will increase the speed of the program; however, it may decrease accuracy, especially in cases where pedestrians move very quickly across the crosswalk.
--scale - The input for this argument ranges from 0.01-1, and allows for downscaling the video (e.g. a 1920x1080 video run with --scale 0.5 will be downscaled to 960x540 before being processed)
--iou - This specifies the minimum "Intersection Over Union" required for ByteTrack to identify a pedestrian in frame X as being the same pedestrian as in frame X - 1. For more information about IOU, see medium.com/analytics-vidhya/iou-intersection-over-union-705a39e7acef