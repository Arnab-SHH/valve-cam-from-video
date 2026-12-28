"""track.py - run the trained keypoint model on every test video, save one CSV per video.

Usage:  python track.py --weights models/best.pt
Output: results/tracks/<video>.csv  (pixels; fx_raw, fy_raw = model only, fx, fy = refined)

Two stages for the roller center:
  1. the YOLO pose model finds it (good to 1-2 px)
  2. a small picture of the roller is matched around that point (good to ~0.05 px)
"""
import argparse, glob, os
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

R_REST, R_ROLLER = 24.5, 9.5     # mm: cam center to roller center at rest, roller radius


def peak(v, i):
    """Sub-pixel peak position: parabola through 3 points."""
    if i < 1 or i > len(v) - 2:
        return i
    d = v[i - 1] - 2 * v[i] + v[i + 1]
    return i + 0.5 * (v[i - 1] - v[i + 1]) / d if d else i


def refine_roller(gray, k, search=15):
    """gray: list of frames. k: (n, 3, 2) model keypoints. Returns refined roller centers."""
    c = np.nanmedian(k[:, 0], axis=0)
    dist = np.linalg.norm(k[:, 2] - c, axis=1)
    rest = np.nanpercentile(dist, 20)                      # roller on the base circle
    half = int(0.7 * R_ROLLER * rest / R_REST)             # patch stays inside the roller
    ref = int(np.nanargmin(np.abs(dist - rest)))
    x, y = np.round(k[ref, 2]).astype(int)
    patch = gray[ref][y - half:y + half + 1, x - half:x + half + 1]
    out = np.full((len(gray), 2), np.nan)
    for i, g in enumerate(gray):
        if np.isnan(k[i]).any():
            continue
        x, y = np.round(k[i, 2]).astype(int)
        x0, y0 = max(0, x - half - search), max(0, y - half - search)
        score = cv2.matchTemplate(g[y0:y + half + search + 1, x0:x + half + search + 1],
                                  patch, cv2.TM_CCOEFF_NORMED)
        _, _, _, (px, py) = cv2.minMaxLoc(score)
        out[i] = x0 + half + peak(score[py], px), y0 + half + peak(score[:, px], py)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="models/best.pt")
    ap.add_argument("--videos", default="videos/*.mp4")
    ap.add_argument("--out", default="results/tracks")
    args = ap.parse_args()

    files = sorted(glob.glob(args.videos))
    if not files:
        raise SystemExit(f"no videos match {args.videos}")
    os.makedirs(args.out, exist_ok=True)
    model = YOLO(args.weights)

    for path in files:
        cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS); cap.release()
        k, gray = [], []
        for r in model.predict(path, stream=True, verbose=False, conf=0.25):
            gray.append(cv2.cvtColor(r.orig_img, cv2.COLOR_BGR2GRAY))
            k.append(r.keypoints.xy.cpu().numpy()[0] if len(r.boxes) else np.full((3, 2), np.nan))
        k = np.array(k, dtype=float)
        f = refine_roller(gray, k)
        df = pd.DataFrame({"frame": np.arange(len(k)), "t_s": np.arange(len(k)) / fps,
                           "cx": k[:, 0, 0], "cy": k[:, 0, 1], "mx": k[:, 1, 0], "my": k[:, 1, 1],
                           "fx_raw": k[:, 2, 0], "fy_raw": k[:, 2, 1], "fx": f[:, 0], "fy": f[:, 1]})
        name = os.path.splitext(os.path.basename(path))[0]
        df.to_csv(f"{args.out}/{name}.csv", index=False, float_format="%.4f")
        moved = np.nanmedian(np.linalg.norm(f - k[:, 2], axis=1))
        print(f"{name}: {len(df)} frames, {df.cx.isna().sum()} missed, refinement moved the roller {moved:.1f} px")
