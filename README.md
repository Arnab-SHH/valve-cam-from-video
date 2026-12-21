# Valve Cam from Video

A camera watches an engine valve cam turn, works out the cam's motion law (lift, velocity, acceleration, jerk), flags designs that hammer the valvetrain, and designs a smoother lobe you can send back to SolidWorks.

**Why:** valvetrain dynamics limit how fast an engine can rev. A lobe with an acceleration jump (infinite jerk) excites spring surge, valve float and wear. Old or undocumented cams can be checked from video instead of a coordinate measuring machine.

**Theory:** Norton, *Design of Machinery*, Ch. 8: SVAJ diagrams, the Fundamental Law of Cam Design, single-dwell cams (8.4), pressure angle and radius of curvature (8.6).

> Work in progress — 3-day build. Day 1: synthetic data, CAD test videos, keypoint model.

## The cam

Roller-lifter valve cam with small-block-Chevy-like dimensions: base circle R15 mm, roller R9.5 mm (0.750 in wheel), lobe lift 8 mm, open 70° + close 70° of cam rotation (280° crank), resting on the base circle for the other 220°. No lash ramps.

| Law | Max pressure angle | Peak accel at 1500 rpm cam (3000 engine) | Jerk |
|---|---|---|---|
| harmonic | 20.0° | 653 m/s² | **infinite** (accel jumps off the base circle) |
| cycloidal | 24.9° | 831 m/s² | finite, but wasteful (accel drops to 0 at the nose) |
| 3-4-5-6 polynomial | 21.6° | 793 m/s² | finite — textbook single-dwell choice |
| double harmonic | 24.9° | 1305 m/s² | finite |
| constant velocity | 15.0° | infinite at the corners | infinite; pointed lobe, roller can't even reach full lift (7.72 of 8 mm) |

Run `python cam_synth.py check --cam valve --rpm 1500` to reproduce.

## Pipeline

1. **Keypoint model** (YOLO pose, 3 points): cam center, a mark on the cam, lifter roller center.
2. **Mechanics:** cam angle from the mark, lifter lift from the roller → s(θ) → fit the lobe to a motion law → V, A, J.
3. **Redesign:** swap a bad law for a better one (e.g. harmonic → 3-4-5-6), check pressure angle and undercut, export a new profile.

## Files

| Path | What |
|---|---|
| `cam_synth.py` | Training images, test videos with ground truth, SolidWorks profiles, design check |
| `cad/valve_<law>.txt` | XYZ points (mm) for SolidWorks (Insert > Curve > Curve Through XYZ Points) |
| `cad/SOLIDWORKS_CHECKLIST.md` | How to build and film the CAD version |
| `videos/py_valve_<law>.mp4` | Python test videos; `_truth.csv` (per frame) and `_truth.json` (true law and angles) |
| `notebooks/day1_train_colab.ipynb` | Make data, train and check the model on Colab |

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python cam_synth.py --seed 0 dataset --n 5000 --out data/cam_pose
python cam_synth.py --seed 1 video --law harmonic --out videos/py_valve_harmonic.mp4
python cam_synth.py profile --law poly3456 --out cad/valve_poly3456.txt
```

## Results

_Coming on Day 2–3: true vs detected law, lift error, angle error, before/after jerk._

## Limits

2D plate-cam model, in-line roller follower, no lash ramps, rigid valvetrain (no spring or pushrod dynamics). Videos are slow-motion (10 rpm); accelerations are scaled to engine speed afterwards.
