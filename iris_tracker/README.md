# iris_tracker

The iris-tracking engine the dashboard runs: `demo.py` plus the face-mesh and iris-landmark models.
Based on [noorkhokhar99/MediaPipe-Iris](https://github.com/noorkhokhar99/MediaPipe-Iris), extended
here with per-eye tracking and gaze calibration.

Needs its own virtual environment (legacy MediaPipe API):

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

Run it on its own with `.venv\Scripts\python demo.py`; the dashboard calls it for you.

- Use Python 3.12 for this project. The face-mesh code uses MediaPipe's legacy
	`solutions` API, which is not available in newer MediaPipe releases.
- Create and activate a virtual environment.
```
py -3.12 -m venv .venv
.venv\Scripts\activate
```
- Upgrade pip with mentioned command below.
```
pip install --upgrade pip
```
- Install requirements with mentioned command below.
```
pip install -r requirements.txt
```
- Run the code with mentioned command below.

` python demo.py`

## Calibrated gaze test

Run the guided five-point calibration:

```
python demo.py --calibrate --gaze-test
```

Run calibration again after changing the camera position or posture. The new
code rejects a collapsed up/down signal instead of amplifying it, smooths the
ratio over recent frames, and uses eye width for both ratio axes. If vertical
tracking is still weak, eye contact can be tested horizontally while allowing
more vertical movement:

```
python demo.py --gaze-test --vertical-eye-contact-threshold 35
```

Look at each yellow target for four seconds: `CENTER`, `LEFT`, `RIGHT`, `UP`,
and `DOWN`. The calibration is saved to `gaze_calibration.json`, then the live
overlay starts automatically. To use the saved calibration later:

```
python demo.py --gaze-test
```

The displayed 15-degree result is an estimate based on the calibration targets;
it is not a measured camera angle unless the left/right/up/down targets are
placed at known 15-degree viewing angles.



## Example Results
![Example Results](https://github.com/noorkhokhar99/MediaPipe-Iris/blob/main/WhatsApp%20Image%202022-11-25%20at%2012.10.22%20PM.jpeg)



