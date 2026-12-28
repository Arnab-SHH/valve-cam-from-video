"""track.py - run the trained keypoint model on every test video, save one CSV per video.

Usage:  python track.py --weights models/best.pt
Output: results/tracks/<video>.csv  (pixels; *_raw = model only, cx, cy, fx, fy = refined)

Three stages:
  1. the YOLO pose model finds the points (good to 1-3 px)
  2. a small picture of the roller is matched in every frame (motion good to ~0.05 px)
  3. the roller and the shaft are round, so their true centers are where the picture
     looks the same after a half turn (removes the model's constant offset)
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


def round_center(g, xy, half, search=12):
    """True center of a round feature near xy: match the picture with itself turned 180 deg.
    If the center is off by d, the best match is shifted by 2d."""
    x, y = np.round(xy).astype(int)
    turned = np.ascontiguousarray(g[y - half:y + half + 1, x - half:x + half + 1][::-1, ::-1])
    m = half + search
    score = cv2.matchTemplate(g[y - m:y + m + 1, x - m:x + m + 1], turned, cv2.TM_CCOEFF_NORMED)
    _, _, _, (px, py) = cv2.minMaxLoc(score)
    return np.array([x + (peak(score[py], px) - search) / 2, y + (peak(score[:, px], py) - search) / 2])


def refine_roller(gray, k, search=15):
    """gray: list of frames. k: (n, 3, 2) model keypoints. Returns refined roller centers and the cam center."""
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
    out += round_center(gray[ref], out[ref], half) - out[ref]          # same shift for all frames
    shaft = int(5 * rest / R_REST)                         # 5 mm patch: shaft inside, mark outside
    cam = np.median([round_center(g, c, shaft) for g in gray[::10]], axis=0)   # it does not move
    return out, cam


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
        f, cam = refine_roller(gray, k)
        df = pd.DataFrame({"frame": np.arange(len(k)), "t_s": np.arange(len(k)) / fps,
                           "cx_raw": k[:, 0, 0], "cy_raw": k[:, 0, 1], "cx": cam[0], "cy": cam[1], "mx": k[:, 1, 0], "my": k[:, 1, 1],
                           "fx_raw": k[:, 2, 0], "fy_raw": k[:, 2, 1], "fx": f[:, 0], "fy": f[:, 1]})
        name = os.path.splitext(os.path.basename(path))[0]
        df.to_csv(f"{args.out}/{name}.csv", index=False, float_format="%.4f")
        moved = np.nanmedian(np.linalg.norm(f - k[:, 2], axis=1))
        print(f"{name}: {len(df)} frames, {df.cx_raw.isna().sum()} missed, moved: roller {moved:.1f} px, "
              f"cam center {np.linalg.norm(cam - np.nanmedian(k[:, 0], axis=0)):.1f} px")
