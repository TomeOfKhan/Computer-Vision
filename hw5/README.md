# Homework 5 - zk2335

## Submission

hw5_zk2335.zip contains programming.py and results/, exactly as requested. HW5 has no written assignment. The archive has not been uploaded to CourseWorks or GitHub.

## Implementation

Only programming.py was edited from the starter. All eleven original functions, signatures, return annotations, docstrings, assertions, and original comments were retained. No new functions or added comments were introduced. The code uses only the imports provided by the skeleton (NumPy, scipy.signal, and utils); it does not call OpenCV or Scikit-image directly. runHW.py and utils.py are unchanged.

The implementation includes normalized projection DLT, the normalized rank-2 eight-point algorithm, RANSAC with sampling without replacement, the specified right-point-to-epiline distance, the exact K.T @ F @ K essential matrix, vectorized normalized cross-correlation, dense matching with every eighth left pixel and full-resolution right epiline search, normalized bilateral filtering, and windowed Lucas-Kanade optical flow.

## Run

From this directory, in the course Python environment:

    python runHW.py --run_all

The actual supplied parser accepts --run_all and --run_fn, which differ from the PDF's printed syntax. The starter needs NumPy, SciPy, OpenCV, Matplotlib, Scikit-image, imageio, and Pillow. These libraries are used by the provided runner/helpers; programming.py obeys the stricter assignment restrictions.

In interactive mode, close plot windows after viewing them to continue. Challenge 1B lets you click the left image to check its corresponding right epiline. All stages were also run in a noninteractive test harness with Matplotlib show replaced by closing the figures; no starter source file was modified. The supplied banner helper prints harmless missing-stty messages on Windows.

## Results and checks

- Camera calibration RMS reprojection error: 0.5181 pixels (below the required 1 pixel).
- Fundamental matrix: rank 2, unit Frobenius norm, 152 inliers on the supplied image pair; mean inlier epiline distance about 0.35 pixels.
- Stereo depth map and point cloud visibly recover the lion face. Expected occasional matching errors remain, especially near boundaries and low-texture areas.
- Bilateral depth MAE: 0.001014 m, versus 0.005614 m before filtering (about 82% reduction).
- Known synthetic flow (x, y) = (0.30, -0.20) pixels: recovered median (0.2993, -0.1994).
- Traffic optical flow GIF: 19 output frames from 20 input frames.

The full nine-stage runner passed. All eleven generated files are in results/. The depth plots, point clouds, bilateral comparisons, Rubik flow field, and multiple traffic GIF frames were visually checked. Synthetic checks additionally cover outlier rejection, return shapes, coordinate ordering, skipped-point behavior, NCC, edge preservation, and stable zero flow on flat or stationary images. validation.json records the numerical checks.
