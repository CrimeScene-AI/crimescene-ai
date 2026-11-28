# CrimeScene AI

CrimeScene AI is a university project for AI for Forensic Science. Phase 1 is a
Python image-processing engine that compares two photographs of an already
aligned scene and highlights **potential visual changes**. It does not perform
object recognition or prove that evidence has been altered.

## Phase 1 capabilities

- Validates readable PNG, JPG/JPEG, BMP, TIFF images and refuses unequal dimensions.
- Computes grayscale SSIM, thresholds the difference image, uses morphology to
  reduce small noise, and finds contour bounding boxes.
- Produces annotated before/after images, a cleaned difference mask, a colour
  heatmap, and a side-by-side comparison.
- Keeps originals read-only: generated material is written only to `outputs/`.

## Project layout

```
backend/app/services/change_detection.py  # reusable image-processing service
backend/tests/                            # built-in unittest test suite
scripts/generate_test_images.py           # synthetic demonstration inputs
scripts/run_change_detection.py           # command-line analysis
samples/before, samples/after              # local synthetic inputs
outputs/                                   # generated visual analysis only
```

## Setup and execution (PowerShell)

From the project root, use the existing virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
python -m unittest discover -s backend\tests -v
python scripts\generate_test_images.py
python scripts\run_change_detection.py
```

The final command writes these generated files to `outputs/`:

- `annotated_before.png` and `annotated_after.png`
- `difference_mask.png`
- `difference_heatmap.png`
- `side_by_side.png`

To analyse another pair (without ever modifying it), provide explicit paths:

```powershell
python scripts\run_change_detection.py --before "C:\evidence\before.png" --after "C:\evidence\after.png" --output-dir .\outputs\case_001
```

The detector can be tuned when noise or the expected change size differs:

```powershell
python scripts\run_change_detection.py --threshold 30 --minimum-area 150
```

## Limitations and forensic interpretation

Phase 1 assumes identical camera positions, matching image dimensions, and
similar lighting. It does not align images, identify semantic objects, infer
whether something was added/removed/relocated, or distinguish a real scene
change from shadows, exposure changes, blur, compression artefacts, or camera
movement. Bounding boxes therefore describe potential visual differences for
human review, never definitive evidence tampering. Image alignment, YOLO,
FastAPI, SQLite, PDF reports, and the React frontend are intentionally outside
this phase.
