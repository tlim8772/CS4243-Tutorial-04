# Trackers will only work with the following version of python
# Run the following in your shell first
# pip install opencv-contrib-python==3.4.13.47

# import libraries
import os
import time
import cv2
from scipy.ndimage.filters import convolve as filter2
from pathlib import Path
import imageio
import numpy as np
from typing import Tuple
from matplotlib.pyplot import figure, draw, pause, gca
from imutils.video import FPS
import matplotlib.pyplot as plt

# get image files
def getimgfiles(stem):
    stem = Path(stem).expanduser()
    path = stem.parent
    name = stem.name
    exts = ['.ppm','.bmp','.png','.jpg']
    for ext in exts:
        pat = name+ '*' + ext
        print(f'searching {path}/{pat}')
        flist = sorted(path.glob(pat))
        if flist:
            break

    if not flist:
        raise FileNotFoundError(f'no files found under {stem} with {exts}')

    print(f'analyzing {len(flist)} files {stem}.*{ext}')
    return flist, ext
#### !!Download the data from: https://drive.google.com/drive/folders/1HK92VvnlyETMkYdBGg791lSwbvHt5P-T?usp=share_link
# we load the images in colour for visualization, but compute flow in black and white
path = 'tracking_inputs/frame_'
flist, ext = getimgfiles(path)

# create MOSSE tracker and track any person from the loaded sequence of frames
# [refer]: https://www.pyimagesearch.com/2018/07/30/opencv-object-tracking/

# Try out both the MOSSE and CSRT trackers and observe the difference in accuracy and speed
## use pip install opencv-contrib-python if connot find the Tracker{tracker type}_create() API
# YOUR CODE
tracker = cv2.legacy.TrackerCSRT_create()

# initialize the FPS throughput estimator, this is for
fps = None

# initialize the bounding box (template) you want to track on the first frame
frame = imageio.imread(flist[0])
initBB = cv2.selectROI("Frame", frame, fromCenter=False, showCrosshair=True)
tracker.init(frame, initBB)

for i in range(len(flist)):
	frame = imageio.imread(flist[i])
	(H, W) = frame.shape[:2]
	fps = FPS().start()
 
	if initBB is not None:
		# YOUR CODE: grab the new bounding box coordinates of the object
		(success, box) = tracker.update(frame)
		# check to see if the tracking was a success
		if success:
            # YOUR CODE: get position of the bouding box
			(x, y, w, h) = [int(v) for v in box]
            # plot the bounding box
			cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
		
		# update the FPS counter
        ## YOUR CODE
		fps.update()
		fps.stop()
		
		# initialize the set of information we'll be displaying on
		# the frame
		info = [
			("Tracker", 'MOSSE'),
			("Success", "Yes" if success else "No"),
			("FPS", "{:.2f}".format(fps.fps())),
		]

		# loop over the info tuples and draw them on our frame
		for (i, (k, v)) in enumerate(info):
			text = "{}: {}".format(k, v)
			cv2.putText(frame, text, (10, H - ((i * 20) + 20)),
				cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
		
	# show the output frame
	cv2.imshow("Frame", frame)
	key = cv2.waitKey(1) & 0xFF
	