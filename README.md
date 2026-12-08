# Real-Time Autism Screening Support Tool

**Eye-contact detection from point-of-view video, with reports for clinicians.**

![Python 3.12 | 3.13](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.8-ee4c2c)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-ff4b4b)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A camera worn by the clinician (smart glasses) or a webcam films the person they are talking to. The system decides,
frame by frame, whether that person is making eye contact, turns it into measurements, and shows them in a dashboard
the clinician can read after the session.

![Dashboard: one participant's session report](docs/dashboard.png)

## Why eye contact

Eye contact is one of the first ways a baby connects with other people: in the first weeks of life, babies already
look at faces and especially at the eyes, long before they can speak. Reduced or unusual eye contact is one of the
early signs clinicians look for when they assess a child for autism spectrum disorder (ASD). Studies that tracked
infants' gaze found that babies later diagnosed with autism looked less and less at people's eyes from about 2 to 6
months of age (Jones and Klin, 2013).

Today, a clinician judges eye contact by watching the child during the assessment. That is subjective, hard to put
into numbers, and easy to miss while also running the session. This project measures it instead:

1. **Record** – the clinician wears point-of-view glasses, so the camera sees what the clinician sees; a webcam also works.
2. **Detect** – each video frame is classified as *eye contact* or *looking away*, using a deep-learning model or
   iris tracking calibrated to the person (see [How it works](#how-it-works)).
3. **Measure** – the frames become behavioural metrics: how often eye contact happens (bouts per minute), the share of
   time spent in eye contact, how long each bout lasts, and how spread out or concentrated the gaze is.
4. **Report** – a Streamlit dashboard shows the metrics, a timeline of the session, gaze charts, how well the system
   agrees with a human's hand labels, and Grad-CAM pictures of what each model looked at.

The aim is **decision support**: objective numbers a clinician can look at alongside their own observation.
The system does not diagnose autism. So far it has been tested on **adult volunteers only**, because the project had
no ethics approval to record children. Testing with children under clinical supervision is the next step.

## Results

11 adult volunteers wore the smart glasses (1600×1200, ~25 fps) while answering questions, and 2,497 frames were
labelled by hand. For each person, a rule chooses the method from a short calibration clip only, never from the labels.
If the NITEC model calls at least 70% of the "look at my eyes" step eye contact, NITEC is used. Otherwise calibrated
MediaPipe is used.

| Over all 2,497 labelled frames | Accuracy | Sensitivity | Specificity | Cohen's κ |
|---|---|---|---|---|
| Method picked by the rule | 85.7% | 86.1% | 85.2% | 0.71 |

The rule was designed on 4 people and then tested on 7 new ones; it picked the better method for 10 of the 11.
The target was κ 0.8; 3 people reached it. Full tables, per person and per method:
[`results/final/final_results.md`](results/final/final_results.md).

**What the models look at (Grad-CAM).** Red shows the part of the picture each model used for its decision. These are
two frames from participant P10. Top: hand-labelled eye contact. Bottom: looking away. NITEC, fine-tuned NITEC and the
Columbia classifier get both frames right, and their attention is on the eyes and face. The synthetic-data model
calls both frames eye contact, and its red spots fall away from the eyes, which is why it fails on real faces.

![Grad-CAM for participant P10](docs/gradcam_example.png)

## Quick start

You need Python 3.12 or 3.13 and Git (one package is installed from GitHub).

```bash
git clone https://github.com/awsafh4-hub/Real-Time-predictive-Autism-Spectrum-Disorder-Screening-Tool.git
cd Real-Time-predictive-Autism-Spectrum-Disorder-Screening-Tool
pip install -r requirements.txt
streamlit run 7_dashboard.py
```

The dashboard opens at http://localhost:8501. On Windows you can double-click `start_dashboard.bat`.
Open **Open a saved session** to look at any of the 11 participants. The model files are included, so no download is needed.

- **NVIDIA GPU:** install `requirements-gpu.txt` instead (CUDA 12.6). It is much faster.
- **Mac:** delete the `+cpu` suffixes in `requirements.txt` first.

## Usage

Everything below can also be done from the dashboard. Each script lists all its options with `--help`.

### Live webcam

Shows the webcam with the decision drawn on each frame. Press Q in the window to stop. `--calibrate` first asks you to
look at the camera and then away, which sets the cut-off for your face and lighting.

```bash
python 4_inference.py --source 0 --mode nitec --nitec-finetune --calibrate
```

### Analyse a recorded video

Runs the model on every frame and saves one row per frame to `results/session_<time>.csv`.

```bash
python 4_inference.py --source my_video.mp4 --mode nitec --nitec-finetune --no-window
```

### Check accuracy against hand labels

Label random frames yourself (C = contact, A = away, S = skip, B = back, Q = quit), then compare them with the system.
The second command prints the metrics, accuracy and Cohen's κ.

```bash
python label_frames.py my_video.mp4 --n 300
python 5_metrics.py results/session_<time>.csv --labels results/labels_my_video.csv
```

### See what the models look at

Makes a Grad-CAM picture for every learned model on the same frames of a video, in `results/gradcam/`.

```bash
python 6_gradcam.py my_video.mp4 --n 6
```

### Reproduce the results and run the tests

```bash
python final_results.py   # rebuilds results/final/ from the saved per-frame results
python tests.py           # 15 automatic checks; prints PASS/FAIL, exit code = number of failures
```

## How it works

| Method (`4_inference.py --mode`) | How it decides |
|---|---|
| `geometric --calibrate` | Iris position from MediaPipe's face landmarks, calibrated to the person (5 dots plus a head movement) |
| `nitec` | NITEC, a ResNet-18 eye-contact classifier (Hempel et al., 2024), with the authors' weights |
| `nitec --nitec-finetune` | NITEC fine-tuned on my own webcam captures |
| `columbia` | My own ResNet-18, trained on the Columbia Gaze dataset; both eye crops are averaged |
| `trained` | EfficientNet-B0 gaze regressor trained on ~10k synthetic UnityEyes images. Kept as a baseline: it does not transfer to real faces |

I also compared five backbones for the Columbia classifier (VGG16, ResNet-18, ResNet-50, MobileNetV2 and
EfficientNet-B0). They all scored 0.96–0.985 AUC on the Columbia test people but did poorly on the glasses video:
the change of camera mattered far more than the backbone. See `compare_backbones.py`, `score_backbones_glasses.py`
and [`results/backbone_comparison/`](results/backbone_comparison/).

### Pipeline

| # | Script | Purpose |
|---|---|---|
| 1 | `1_generate_images.py` | Render synthetic eye images with UnityEyes (not included) |
| 2 | `2_dataset.py` | PyTorch dataset: UnityEyes look vectors → (pitch, yaw) |
| 3 | `3_train.py` | Train the EfficientNet-B0 gaze regressor |
| 4 | `4_inference.py` | Eye contact on every frame of a webcam or video |
| 5 | `5_metrics.py` | Bouts per minute, % contact, bout length; accuracy and κ against hand labels |
| 6 | `6_gradcam.py` | Grad-CAM for each learned model on the same frames |
| 7 | `7_dashboard.py` | Streamlit dashboard: analyse a participant, a video or a live webcam session |

Other scripts:

- `run_participant.py`: one glasses participant, end to end.
- `columbia_*.py`: the Columbia classifier.
- `finetune_nitec.py`: fine-tunes NITEC.
- `geopref_*.py`: a geometric-preference split-screen test (Pierce et al., 2011), as a demonstration.

Scripts load each other by file name, so keep the file names as they are.

## Data and privacy

- **Not included:**
  - **Participant videos.** They stay private.
  - **Training datasets** (Columbia Gaze, MPIIGaze, UnityEyes). Their licences do not allow re-sharing.
- **Included:**
  - **Anonymised per-frame results and hand labels.** They are only numbers: frame, angles, yes/no. That is enough for
    the tables, tests and dashboard reports to work.
  - **The participants' Grad-CAM pictures.** They are shown with each participant's permission.

## References

- Hempel, T. et al. (2024) 'NITEC: Versatile hand-annotated eye contact dataset for ego-vision interaction', *WACV*.
- Jones, W. and Klin, A. (2013) 'Attention to eyes is present but in decline in 2–6-month-old infants later diagnosed with autism', *Nature*, 504, pp. 427–431.
- Pierce, K. et al. (2011) 'Preference for geometric patterns early in life as a risk factor for autism', *Archives of General Psychiatry*, 68(1), pp. 101–109.
- Smith, B.A. et al. (2013) 'Gaze locking: passive eye contact detection for human-object interaction', *UIST* (Columbia Gaze dataset).
- Wood, E. et al. (2016) 'Learning an appearance-based gaze estimator from one million synthesised images', *ETRA* (UnityEyes).

## Credits and licence

- NITEC weights (`models/nitec_rs18_e20.pth`): Thorsten Hempel et al., [github.com/thohemp/nitec](https://github.com/thohemp/nitec) (MIT).
- `models/face_landmarker.task`: Google MediaPipe (Apache 2.0).
- This project's own code: MIT, see [LICENSE](LICENSE). Third-party models and datasets keep their own licences.

Built by Awsaf Hasin as a final year project.
