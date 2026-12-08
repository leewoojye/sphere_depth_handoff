# Stereo depth estimation for a moving sphere with the dVRK Si endoscope

This repository reproduces a depth map from 1,331 stereo frame pairs in the 100 mm moving-sphere recording. The pipeline runs on a CPU using OpenCV StereoSGBM. It uses the saved sphere contours to locate the sphere in each frame, so it requires no detector weights.

To preview the result, open [the depth video](examples/sphere_middle_depth_h264.mp4). The [three-panel video](examples/sphere_box_and_roi_3panel_h264.mp4) shows the same frames with the rectified left image, the depth map, and the patch used to measure depth.

## Run the example

Run the following commands from the repository root on Linux. The tested environment used Python 3.12.9, OpenCV 4.11.0, and FFmpeg 6.1.1. The system FFmpeg installation needs the `libx264` encoder.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==1.26.4 pandas==2.2.3 opencv-python==4.11.0.86
ffmpeg -hide_banner -encoders 2>/dev/null | grep libx264
python -B render_sphere.py
```

The renderer writes three files to `outputs/`. Both videos contain 1,331 frames at 30 FPS (44.37 seconds).

| Output | Contents |
|---|---|
| `sphere_middle_depth_h264.mp4` | Depth panel with a millimeter color scale, 960 × 620 |
| `sphere_box_and_roi_3panel_h264.mp4` | Rectified left view, depth panel, and measurement location, 2880 × 620 |
| `sphere_3panel_samples.png` | Four representative frames from the three-panel video |

For a second run, use `python -B render_sphere.py --output outputs_run2` to preserve the first set of outputs.

## How to read the depth map

1. The pipeline rectifies each stereo pair at 960 × 540 pixels and fits a bounding box around the saved sphere contour in the left image.
2. It aligns brightness and contrast between the views and applies a 3 × 3 Gaussian blur. StereoSGBM then runs on a crop extending 208 pixels to the left of the box and 24 pixels on the other three sides, clipped to the image boundaries. The larger left margin gives the matcher room for its 192-pixel disparity search.
3. For each valid disparity `d_px`, depth in millimeters is `Z_mm = 871.465703 × 5.804 / d_px`, where 871.465703 pixels is the rectified focal length and 5.804 mm is the stereo baseline. The middle panel displays depth inside the bounding box on a fixed 80–160 mm color scale. Black outside the box is the display mask. Black inside the box indicates missing disparity.
4. The right panel marks the local depth measurement. The white circle is the measured patch (3-pixel radius), centered 10 pixels inward from the lower-left silhouette boundary. The larger magenta ring helps you locate it. For numerical analysis, use the disparity array returned by `box_depth()`; the MP4 contains rendered colors.

## Repository layout

Keep the directory structure intact when copying the example. The renderer resolves these paths relative to the repository.

```text
sphere_depth_handoff/
├── README.md
├── depth_test_woo.md                     # Module summary in Korean
├── render_sphere.py                      # Entry point for rendering the sphere sequence
├── examples/                             # Ready-to-view depth and three-panel videos
├── inputs/drive_followup/sphere/100-mm/
│   ├── left_0000.mp4                     # Original left video
│   └── right_0000.mp4                    # Original right video, same frame order
└── results/
    ├── instrument00_depth_b5p804/
    │   └── calibration_b5p804.json       # Stereo calibration, rectification, and baseline
    ├── 261201_triangulation_vs_fs/
    │   ├── geometry.py                   # Calibration checks and rectified coordinates
    │   ├── contours.py                   # Reconstructs masks from rectified contours
    │   └── task2_dynamic/100-mm/
    │       └── contours.npz              # Contour points (xy) and per-frame offsets (starts)
    ├── 261202_realtime_local_depth/
    │   ├── realtime_depth.py             # Rectification, brightness alignment, blur, and SGBM
    │   └── survey.py                     # Reads stereo frames, contours, and calibration
    ├── 261202_tool_sphere_joint_eval/
    │   ├── architectures.py              # Depth extraction methods and patch rule loading
    │   ├── quadrants.py                  # Locates the lower-left boundary and measurement patch
    │   └── selected.json                 # Selected patch placement rule
    ├── 261202_patch_bias_and_margin/
    │   └── margin_benchmark.py           # Crop-margin routines imported by the renderer
    └── 261202_meeting_visuals/
        └── make_visuals.py               # box_depth(), depth colors, and video panel assembly
```

The contour cache is specific to the bundled recording. Reuse it to compare matching settings on the same frames. For another recording, supply its stereo calibration and frame-aligned contours in rectified coordinates. If only bounding boxes are available, they can be passed to `box_depth()`; the lower-left boundary measurement also needs the silhouette.
