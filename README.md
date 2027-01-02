# Valve Cam from Video

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Arnab-SHH/valve-cam-from-video/blob/main/notebooks/demo_colab.ipynb)

A camera watches an engine valve cam turn. This project tracks the cam, works out its motion law (lift, velocity, acceleration, jerk), flags designs that are hard on the valvetrain, and designs a smoother lobe that goes back to SolidWorks.

![Tracking a SolidWorks cam video and measuring its lift](docs/demo.gif)

**Results on 7 test videos:** 7/7 motion laws detected, lift within 0.03 mm of the true 8 mm, opening and closing angles within 0.25°.

**Try it:** click the Colab button, then **Runtime > Run all**. It is free and needs no setup. There is also a [40-second video](docs/demo.mp4).

## Why it matters

Valvetrain dynamics limit how fast an engine can rev. If the lobe makes the acceleration jump, the jerk is infinite in theory, and in a real engine that excites spring surge, valve float and wear. Checking a cam usually takes a cam profile gauge or a coordinate measuring machine. This project tests how far plain video can go.

## How it works

1. **Find the points.** A YOLO pose model finds the cam center, a mark on the cam and the roller center in every frame. It was trained on 5,000 synthetic images from `cam_synth.py`, with no hand labels.
2. **Refine them.** The model alone is off by 1 to 3 px. Template matching and a symmetry check (the roller and the shaft are round) bring the roller to sub-pixel accuracy.
3. **Measure the motion.** The roller distance gives the lift. The period of the lift gives the cam angle, and the mark sets the zero.
4. **Identify the law.** The lift is fitted to 5 motion laws and the best fit wins. V, A and J come from the fitted law, because differentiating noisy data three times would not work.
5. **Redesign.** A bad law is swapped for a 3-4-5-6 polynomial with the same lift and event angles. The script checks pressure angle and undercut, then exports a new profile for SolidWorks.

## Results

### Detecting the law

| Video | True law | Detected | Lift (mm) | Open / close (deg) | Margin* |
|---|---|---|---|---|---|
| SolidWorks | harmonic | harmonic | 7.98 | 70.0 / 69.9 | 4.2 |
| SolidWorks | 3-4-5-6 | 3-4-5-6 | 7.98 | 70.0 / 70.0 | 3.7 |
| Python | harmonic | harmonic | 7.99 | 70.0 / 70.1 | 2.8 |
| Python | 3-4-5-6 | 3-4-5-6 | 7.99 | 70.0 / 70.1 | 2.5 |
| Python | cycloidal | cycloidal | 7.99 | 70.0 / 70.0 | 12.5 |
| Python | double harmonic | double harmonic | 7.99 | 70.0 / 70.2 | 5.6 |
| Python | constant velocity | constant velocity | 7.97 | 69.9 / 70.2 | 6.5 |

*Margin = error of the second-best law / error of the best law. Below about 1.3 is too close to call. True values: 8 mm lift, 70° / 70°.

**The refinement step matters.** Harmonic and 3-4-5-6 lifts are very close: if the angles are free, they differ by only about 0.02 mm RMS. With the model's points alone, the score was 6/7, but the harmonic and 3-4-5-6 margins were about 1.0, which is a coin flip. With refinement they are 2.5 or higher.

### Fixing the harmonic lobe

At 3000 engine rpm (1500 rpm cam):

| | Before: harmonic | After: 3-4-5-6 |
|---|---|---|
| Peak jerk | **infinite** | 0.82 million m/s³ |
| Peak acceleration | 653 m/s² | 793 m/s² |
| Max pressure angle | 20.0° | 21.6° |
| Min pitch radius / roller radius | 1.89 | 1.72 |

![Before and after S V A J](results/redesign/before_after.png)

The trade-off: jerk becomes finite, but peak acceleration goes up 22%. The radius ratio of 1.72 means no undercut, but it is below the 2 to 3 that Norton suggests. Reaching 2 would need an 18.5 mm base circle instead of 15 mm.

The redesigned lobe was built in SolidWorks, filmed, and run through the same steps. It measured as 3-4-5-6 with 7.98 mm lift.

## The cam

A radial plate cam with a roller lifter and small-block-Chevy-like dimensions: base circle R15 mm, roller R9.5 mm (0.750 in wheel), lobe lift 8 mm, open 70° and close 70° of cam rotation (280° crank), then 220° on the base circle.

## Limits

- **No real camera footage yet.** The test videos are SolidWorks animations and Python drawings, with a clean background and a straight-on view.
- The scale comes from a known size (15 mm base circle + 9.5 mm roller).
- The cam must turn counter-clockwise at constant speed for about 2 turns.
- It picks from 5 textbook laws. Real cam profiles are often custom curves with lash ramps.
- The valvetrain is rigid: no spring or pushrod dynamics. The videos are slow (10 rpm), and V, A, J are scaled to engine speed by calculation.

## Run it yourself

Python 3.11:

```bash
git clone https://github.com/Arnab-SHH/valve-cam-from-video.git
cd valve-cam-from-video
pip install -r requirements.txt

python app.py          # web app at http://127.0.0.1:7860
```

Or step by step:

```bash
python track.py        # videos -> keypoints      (results/tracks)
python svaj.py         # keypoints -> motion law  (results/svaj, results/day2_results.csv)
python redesign.py     # new lobe                 (results/redesign, cad/redesign_poly3456.txt)
```

## Files

| Path | What |
|---|---|
| `app.py` | Web app: upload a video, get the law, plots and a new lobe |
| `track.py` | Keypoint model + sub-pixel refinement |
| `svaj.py` | Lift, cam angle, motion-law fit, S V A J plots |
| `redesign.py` | New lobe, geometry checks, before/after plot |
| `cam_synth.py` | Training images, test videos with ground truth, cam profiles |
| `models/best.pt` | Trained keypoint model |
| `cad/` | SolidWorks parts, assemblies and XYZ profiles |
| `notebooks/` | Colab demo and model training |

## Theory and license

Cam theory: R. L. Norton, *Design of Machinery*, Ch. 8 (S V A J diagrams, the Fundamental Law of Cam Design, single-dwell cams, pressure angle, radius of curvature).

License: AGPL-3.0, because the keypoint model is built with [Ultralytics YOLO](https://github.com/ultralytics/ultralytics).
