"""svaj.py - from tracked keypoints to a cam motion law.

Usage:  python svaj.py                 (all tracks, table + plots)
        python svaj.py --raw           (skip the sub-pixel refinement, to see what it buys)
        python svaj.py --rpm 1500      (camshaft rpm used to scale V, A, J)

Steps: keypoints -> lift in mm -> period -> cam angle -> fit 5 motion laws
       -> best law -> S V A J and Fundamental Law check.
"""
import argparse, glob, os
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from cam_synth import law_frac, CAM_LAWS, PRESETS

LAWS = CAM_LAWS["valve"]
R_REST = PRESETS["valve"]["Rb"] + PRESETS["valve"]["Rr"]   # 24.5 mm, cam center to roller center at rest


# ---------- 1. keypoints -> lift ----------
def load_lift(csv, raw=False):
    """Time (s), lift (mm), mark angle (rad), px/mm."""
    d = pd.read_csv(csv).dropna()
    fx, fy = (d.fx_raw, d.fy_raw) if raw else (d.fx, d.fy)
    cx, cy = (d.cx_raw.median(), d.cy_raw.median()) if raw else (d.cx.median(), d.cy.median())              # the cam center does not move
    dist = np.hypot(fx - cx, fy - cy).to_numpy()   # roller center distance, px
    lo = dist < dist.min() + 0.15 * np.ptp(dist)       # frames resting on the base circle
    rest = np.median(dist[lo])
    px_mm = rest / R_REST                              # scale from the known 24.5 mm
    mark = np.arctan2(-(d.my - cy), d.mx - cx).to_numpy()   # image y points down
    return d.t_s.to_numpy(), (dist - rest) / px_mm, mark, px_mm


# ---------- 2. period ----------
def find_period(t, s):
    """Period from the lift signal: the time shift that best matches the signal to itself."""
    T = np.arange(0.3, 0.7, 0.0005) * (t[-1] - t[0])
    err = []
    for p in T:
        m = t + p <= t[-1]
        err.append(np.mean((np.interp(t[m] + p, t, s) - s[m]) ** 2))
    return T[int(np.argmin(err))]


# ---------- 3. motion-law fit ----------
def model(p, th, law):
    """Lift at cam angle th (deg). p = start, open angle, close angle, lift, rest offset."""
    t0, b1, b2, h, s0 = p
    x = np.mod(th - t0 + 90, 360) - 90                 # 0 at the start of the opening
    f = np.where(x < b1, law_frac(law, x / b1), law_frac(law, 1 - (x - b1) / b2))
    return s0 + h * f


def fit_law(th, s, law, guess):
    lo = [guess[0] - 40, 30, 30, 0.5 * guess[3], -1]
    hi = [guess[0] + 40, 130, 130, 1.5 * guess[3], 1]
    r = least_squares(lambda p: model(p, th, law) - s, guess, bounds=(lo, hi),
                      x_scale=[10, 10, 10, 1, 0.1], loss="soft_l1", f_scale=0.3)
    rms = np.sqrt(np.mean((model(r.x, th, law) - s) ** 2))
    return r.x, rms


def analyze(csv, raw=False):
    t, s, mark, px_mm = load_lift(csv, raw)
    T = find_period(t, s)
    wt = 360 * t / T                                   # cam angle from timing (deg)
    phase = np.degrees(np.angle(np.mean(np.exp(1j * (mark - np.radians(wt))))))   # mark sets the zero
    th = wt + phase
    # first guess from the lobe: middle of the raised part and its width
    up = s > 0.5 * s.max()
    mid = np.degrees(np.angle(np.mean(np.exp(1j * np.radians(th[up])))))
    width = 360 * up.mean()                            # width at half lift ~ half the event
    guess = [mid - width, width, width, s.max(), 0.0]
    fits = {L: fit_law(th, s, L, guess) for L in LAWS}
    best = min(fits, key=lambda L: fits[L][1])
    mark_err = np.degrees(np.angle(np.exp(1j * (mark - np.radians(th)))))
    return dict(t=t, s=s, th=th, T=T, px_mm=px_mm, fits=fits, best=best, mark_err=mark_err)


# ---------- 4. S V A J from the fitted law ----------
def exact_svaj(law, p, rpm, n=7200):
    """S (mm), V (m/s), A (m/s^2), J (m/s^3) of the fitted law at a camshaft rpm."""
    _, b1, b2, h, _ = p
    x = np.linspace(-40, b1 + b2 + 40, n)              # deg, 0 = start of opening
    s = model([0, b1, b2, h, 0], x, law)
    d = np.radians(x[1] - x[0])
    w = 2 * np.pi * rpm / 60
    v = np.gradient(s, d); a = np.gradient(v, d); j = np.gradient(a, d)
    return x, s, v * w / 1e3, a * w**2 / 1e3, j * w**3 / 1e3


def verdict(law):
    return {"harmonic": "BAD: accel jumps at the lobe ends -> infinite jerk",
            "constvel": "BAD: velocity jumps -> infinite accel and jerk",
            "cycloidal": "legal but wasteful: accel drops to 0 at the nose",
            "poly3456": "OK: finite jerk",
            "dblharm": "OK: finite jerk, but high peak accel"}[law]


def plot(name, r, rpm, out):
    law, p = r["best"], r["fits"][r["best"]][0]
    x, s, v, a, j = exact_svaj(law, p, rpm)
    x_meas = np.mod(r["th"] - p[0] + 90, 360) - 90
    fig, ax = plt.subplots(4, 1, figsize=(8, 9), sharex=True)
    ax[0].plot(x_meas, r["s"] - p[4], ".", ms=3, color="0.6", label="measured from video")
    for k, (y, lab) in enumerate([(s, "S (mm)"), (v, "V (m/s)"), (a, "A (m/s²)"), (j, "J (m/s³)")]):
        ax[k].plot(x, y, color="C0", lw=1.6, label=f"fitted {law}" if k == 0 else None)
        ax[k].set_ylabel(lab); ax[k].grid(alpha=0.3)
    if law == "harmonic":                              # jerk spikes are infinite in theory: clip the axis
        inside = (np.abs(x) > 2) & (np.abs(x - p[1] - p[2]) > 2)
        lim = 3 * np.abs(j[inside]).max()
        ax[3].set_ylim(-lim, lim)
        ax[3].set_title("spikes at the lobe ends are infinite in theory (clipped)", fontsize=9)
    if law == "constvel":
        ax[2].set_title("spikes are infinite in theory", fontsize=9)
    ax[0].legend(); ax[0].set_xlim(-40, p[1] + p[2] + 40)
    ax[0].set_title(f"{name}: {law}  |  {verdict(law)}", fontsize=10)
    ax[3].set_xlabel(f"cam angle from start of opening (deg), scaled to {rpm:g} rpm cam")
    fig.tight_layout(); fig.savefig(f"{out}/{name}.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", default="results/tracks/*.csv")
    ap.add_argument("--out", default="results/svaj")
    ap.add_argument("--raw", action="store_true", help="use the model's roller point without refinement")
    ap.add_argument("--rpm", type=float, default=1500, help="camshaft rpm (half of engine rpm)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rows = []
    for csv in sorted(glob.glob(args.tracks)):
        name = os.path.splitext(os.path.basename(csv))[0]
        true = name.split("_valve_")[1]                # sw_valve_harmonic -> harmonic
        r = analyze(csv, args.raw)
        p, rms = r["fits"][r["best"]]
        second = sorted(v[1] for v in r["fits"].values())[1]
        x = np.linspace(-20, 160, 2000)                # fitted curve vs the true cam, both starting at 0
        shape_err = np.abs(model([0, *p[1:4], 0], x, r["best"]) - model([0, 70, 70, 8, 0], x, true)).max()
        acc = np.inf if r["best"] == "constvel" else np.abs(exact_svaj(r["best"], p, args.rpm)[3]).max()
        rows.append(dict(video=name, true=true, detected=r["best"], ok=r["best"] == true,
                         rms_mm=rms, margin=second / rms, lift_mm=p[3], shape_err_mm=shape_err,
                         open_deg=p[1], close_deg=p[2], start_deg=p[0], period_s=r["T"],
                         mark_err_deg=np.median(np.abs(r["mark_err"])), peak_acc=acc))
        plot(name, r, args.rpm, args.out)
        print(name, " ".join(f"{L}={v[1]:.3f}" for L, v in r["fits"].items()))
    df = pd.DataFrame(rows)
    df.to_csv("results/day2_results_raw.csv" if args.raw else "results/day2_results.csv", index=False, float_format="%.3f")
    print(); print(df.round(3).to_string(index=False))
    print(f"\n{df.ok.sum()}/{len(df)} laws detected correctly"
          "   (margin = 2nd best fit error / best; below ~1.3 means too close to call)")
