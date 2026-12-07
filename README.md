# Eye-Contact Detection from Point-of-View Video

Final year project: detects eye contact in webcam or smart-glasses (point-of-view) video, works out
behavioural metrics (% eye contact, bouts per minute, bout length, gaze spread), checks them against
hand labels with Cohen's κ, explains the learned models with Grad-CAM, and puts it all in a Streamlit
dashboard. Built as a decision-support tool for autism screening research; it is not a clinical tool.

## Results

11 adult volunteers wore smart glasses (1600×1200, ~25 fps) while answering questions; 2,497 frames were hand-labelled.
For each person, a rule picks the method from a short calibration clip only (never the labels):
if the NITEC model calls ≥70% of the "look at my eyes" step eye contact, use NITEC, otherwise use calibrated MediaPipe.

| Over all labelled frames | Accuracy | Sensitivity | Specificity | κ |
|---|---|---|---|---|
| Method picked by the rule | 85.7% | 86.1% | 85.2% | 0.71 |

The rule was designed on 4 people and tested on 7 new ones; it picked the better method for 10 of 11.
Full tables, per person and per method: [`results/final/final_results.md`](results/final/final_results.md).

## Methods

| `4_inference.py --mode` | What it is |
|---|---|
| `geometric` (+ `--calibrate`) | Iris position from MediaPipe face landmarks; with a 5-dot + head-movement calibration of the filmed person |
| `nitec` | NITEC ResNet-18 eye-contact classifier (Hempel et al., WACV 2024); `--nitec-finetune` for the version fine-tuned on own webcam captures |
| `columbia` | Own ResNet-18 classifier trained on the Columbia Gaze dataset, both eye crops averaged |
| `trained` | EfficientNet-B0 gaze regressor trained on ~10k synthetic UnityEyes images (kept as a baseline: it does not transfer to real faces) |

## Install

Python 3.12 or 3.13. Git must be installed (one package, `face_detection`, comes from GitHub).

```
pip install -r requirements.txt        # CPU, works on any machine
pip install -r requirements-gpu.txt    # or this, with an NVIDIA GPU (CUDA 12.6): much faster
```

On a Mac, delete the `+cpu` suffixes in `requirements.txt` first. The project was built on Windows with an RTX 4050.

The online demo (Streamlit Community Cloud) runs the same dashboard with only the saved sessions and short
uploaded clips, because the server has no webcam and no screen for the live and calibration windows.

## Run

```
streamlit run 7_dashboard.py          # the dashboard (or double-click start_dashboard.bat); opens http://localhost:8501
```

Command line:

```
python 4_inference.py --source 0 --mode nitec --nitec-finetune --calibrate   # live webcam, best live model
python 4_inference.py --source 0 --calibrate                                  # live webcam, calibrated geometric
python 4_inference.py --source my_video.mp4 --mode nitec --no-window          # a recorded video -> results/session_<time>.csv
python label_frames.py my_video.mp4 --n 300                                   # hand-label frames (C/A/S/B/Q keys)
python 5_metrics.py results/session_<time>.csv --labels results/labels_my_video.csv   # metrics, accuracy, Cohen's κ
python 6_gradcam.py my_video.mp4 --n 6                                        # Grad-CAM for every learned model
python final_results.py                                                       # rebuild the final tables
python tests.py                                                               # automatic checks; exit code = failures
```

## Pipeline

| # | Script | Purpose |
|---|---|---|
| 1 | `1_generate_images.py` | Render synthetic eye images with UnityEyes (not included) |
| 2 | `2_dataset.py` | PyTorch dataset: UnityEyes look vectors → (pitch, yaw) |
| 3 | `3_train.py` | Train the EfficientNet-B0 gaze regressor |
| 4 | `4_inference.py` | Per-frame eye contact on webcam or video, 5 modes |
| 5 | `5_metrics.py` | Frequency, % contact, bout length; accuracy and κ against hand labels |
| 6 | `6_gradcam.py` | Grad-CAM for each learned model on the same frames |
| 7 | `7_dashboard.py` | Streamlit dashboard: analyse a participant, a video or a live webcam session |

Other scripts: `run_participant.py` (one glasses participant end to end), `compare_backbones.py` and
`score_backbones_glasses.py` (VGG16, ResNet-18/50, MobileNetV2, EfficientNet-B0 compared), `columbia_*.py`
(the Columbia classifier), `finetune_nitec.py`, `geopref_*.py` (a geometric-preference split-screen test, demo only).
Scripts load each other by file name, so keep the file names as they are.

## What is not in this repository

- **Participant videos and any picture of a face**: kept private. The per-frame results and hand labels in `results/`
  are anonymised numbers (frame, angles, yes/no), so the tables, tests and dashboard reports still work.
- **Training datasets** (Columbia Gaze, MPIIGaze, UnityEyes): their licences do not allow re-sharing. Get them from their authors to retrain.

## Credits

- NITEC weights `models/nitec_rs18_e20.pth`: Thorsten Hempel et al., [github.com/thohemp/nitec](https://github.com/thohemp/nitec) (MIT).
- `models/face_landmarker.task`: Google MediaPipe (Apache 2.0).
- Columbia Gaze dataset: Smith et al. (2013). UnityEyes: Wood et al. (2016).

## Licence

MIT for this project's own code: see [LICENSE](LICENSE). Third-party models and datasets keep their own licences.
