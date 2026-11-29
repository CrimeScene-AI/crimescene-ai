# CrimeScene AI

CrimeScene AI is a university project for AI for Forensic Science. Its current
image-processing engine compares two photographs and highlights **potential
visual changes**. It does not perform object recognition or prove that evidence
has been altered.

## Current capabilities (Phases 1, 2, and 2.1)

- Validates readable PNG, JPG/JPEG, BMP, TIFF images and refuses unequal dimensions.
- Computes grayscale SSIM, thresholds the difference image, uses morphology to
  reduce small noise, and finds contour bounding boxes.
- Produces annotated before/after images, a cleaned difference mask, a colour
  heatmap, and a side-by-side comparison.
- Keeps originals read-only: generated material is written only to `outputs/`.
- Optionally aligns the after image into the before-image coordinate system with
  grid-balanced ORB or SIFT features, reciprocal ratio-tested matching, RANSAC,
  and similarity, affine, or homography model selection.
- Rejects unsuitable alignment instead of silently comparing an unreliable
  warp. Checks include feature/match counts, inlier ratio, reprojection error,
  convex-hull coverage, occupied grid cells, regional residuals, transformation
  realism, and valid image overlap.
- Excludes invalid warped borders from SSIM, heatmaps, masks, and contours.
- Provides optional conservative illumination normalisation, Gaussian smoothing,
  multi-scale SSIM, Otsu thresholding, and connected-component filtering.

## Project layout

```
backend/app/services/change_detection.py  # reusable image-processing service
backend/app/services/image_alignment.py   # validated Phase 2 registration service
backend/app/services/object_detection.py  # reusable Phase 3 YOLO service
backend/tests/                            # built-in unittest test suite
scripts/generate_test_images.py           # synthetic demonstration inputs
scripts/run_change_detection.py           # command-line analysis
samples/before, samples/after              # local synthetic inputs
outputs/                                   # generated visual analysis only
models/                                    # local YOLO weights (ignored by Git)
```

## Setup and execution (PowerShell)

From the project root, use the existing virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
python -m unittest discover -s backend\tests -v
python scripts\generate_test_images.py
python scripts\run_change_detection.py
```

## Phase 3: YOLO object-detection backend

Phase 3 adds a reusable `ObjectDetectionService` around the Ultralytics Python
API. It uses pretrained `yolo11n.pt` on CPU by default, loads weights lazily,
and reuses the loaded model for later predictions made through the same service
instance. It does not use the Windows-blocked YOLO executable.

Install CPU PyTorch before the remaining project requirements when preparing a
new environment:

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r backend\requirements.txt
```

The service first reuses an existing `yolo11n.pt` in the project root, then
checks `models\yolo11n.pt`. Local weights, Ultralytics `runs\`, samples, and
derived output folders are Git-ignored. It will not download a replacement
model automatically.

Run one image through the Python API:

```powershell
python scripts\run_object_detection.py --image samples\before\real_before.jpeg --output-dir outputs\object_detection\before --model yolo11n.pt --confidence 0.25 --imgsz 640 --device cpu
python scripts\run_object_detection.py --image samples\after\real_after.jpeg --output-dir outputs\object_detection\after --device cpu
```

Each requested output directory receives only derived files:

- `annotated_image.png` - class-coloured boxes with label and confidence
- `detections.json` - serialised detections and analysis metadata

The JSON contains image dimensions, model name, inference time, analysis
status, count, and for each detection: an ID, COCO class ID/name, confidence,
original-image-pixel `x_min/y_min/x_max/y_max`, centre, width, and height. A
`no_detections` status is valid and does **not** mean an object was removed.
Outputs cannot be written into an original image directory or one of its child
folders.

The final command writes these generated files to `outputs/`:

- `annotated_before.png` and `annotated_after.png`
- `difference_mask.png`
- `difference_heatmap.png`
- `side_by_side.png`

## Optional automatic alignment (Phases 2 and 2.1)

Alignment is opt-in to retain Phase 1 behaviour. It transforms the after image
into the coordinate system of the before image; consequently, every reported
bounding box is `(x, y, width, height)` in **before-image pixel coordinates**.
The aligned after image is a derived analysis artefact, never original evidence.

```powershell
python scripts\run_change_detection.py --before samples\before\real_before.jpeg --after samples\after\real_after.jpeg --output-dir outputs\real_optimized_test --align --gaussian-blur 3 --normalize-illumination --multiscale-ssim --threshold-method otsu
```

Optional parameters keep the existing arguments backward compatible:

```powershell
python scripts\run_change_detection.py --before .\before.jpg --after .\after.jpg --output-dir .\outputs\case_001 --align --feature-detector sift --alignment-model auto --grid-rows 4 --grid-columns 4 --features-per-cell 180 --minimum-overlap 0.60 --gaussian-blur 3 --multiscale-ssim --threshold 30 --minimum-area 150
```

When `--align` succeeds, the output directory additionally contains:

- `aligned_after.png` - labelled derived aligned image
- `feature_matches.png` - reciprocal RANSAC inlier matches (`after` on the left, `before` on the right)
- `feature_distribution.png` - grid, ratio-filtered matches, and inlier distribution
- `alignment_overlay.png` - blend in before-image coordinates
- `valid_overlap_mask.png` - pixels valid after warping; black borders are excluded
- `heatmap_overlay.png` - derived SSIM heatmap over before-image coordinates

The JSON result includes the detector, selected model, keypoint/good-match
counts, RANSAC inlier count/ratio, mean reprojection error, convex-hull and grid
occupancy coverage, regional residual consistency, and valid-overlap ratio.
When a region consumes a scene-scale part of the valid overlap, the result is
explicitly marked `inconclusive`; its regions are retained for review rather
than silently hidden.

To analyse another pair (without ever modifying it), provide explicit paths:

```powershell
python scripts\run_change_detection.py --before "C:\evidence\before.png" --after "C:\evidence\after.png" --output-dir .\outputs\case_001
```

The detector can be tuned when noise or the expected change size differs:

```powershell
python scripts\run_change_detection.py --threshold 30 --minimum-area 150
```

## Limitations and forensic interpretation

Alignment reduces some false positives caused by modest camera movement but it
cannot solve parallax from three-dimensional scenes, large viewpoint changes,
occlusion, motion blur, shadows, lighting/exposure changes, or compression
artefacts. A single affine or homography transform is a scene-wide approximation
and may align one plane better than another. It does not identify semantic
objects or infer whether something was added, removed, or relocated.

For the supplied local real pair, Phase 2.1 distributes ORB inliers across 11
of 16 grid cells (up from the Phase 2 low-coverage cluster) and increases valid
overlap to `97.82%`. Its preprocessed multi-scale SSIM is `0.3846` and changed
pixels occupy `59.63%` of valid overlap, compared with Phase 2's `0.1772` and
`85.61%`. These values are useful diagnostics, not proof of success: the run
still has a dominant `1214 x 1993` region and is explicitly **inconclusive**.
It did not successfully localise the intended mug removal.

Alignment cannot solve parallax from three-dimensional scenes, large viewpoint
changes, occlusion, motion blur, shadows, lighting/exposure changes, or
compression artefacts. A global transform may align one plane better than
another. Bounding boxes therefore always describe potential visual differences
for human review, never definitive evidence tampering. YOLO, FastAPI, SQLite,
PDF reports, and the React frontend are intentionally outside these phases.

Pretrained YOLO11 COCO classes do not cover every forensic object, can miss
visible items, or can assign an incorrect label. Confidence is a model score,
not proof of an object's presence, absence, identity, or evidentiary meaning.
Phase 3 intentionally does not match objects across photographs or classify
objects as added, removed, or relocated.
