"""redesign.py - take the cam measured from video and design a smoother lobe.

Usage:  python redesign.py
        python redesign.py --track results/tracks/sw_valve_harmonic.csv --law poly3456 --rpm 1500
Output: cad/redesign_<law>.txt, results/redesign/before_after.png, results/redesign/redesign.csv
"""
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from cam_synth import PRESETS, CAM_LAWS, design_check, export_profile
from svaj import analyze, exact_svaj

PA_MAX = 30.0        # deg, usual limit for a translating roller follower
RHO_RATIO = 1.5      # min pitch curve radius / roller radius: 1 = undercut (Norton suggests 2-3 for low stress)
INF_JERK = ("harmonic", "constvel")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", default="results/tracks/sw_valve_harmonic.csv")
    ap.add_argument("--law", default="poly3456", choices=CAM_LAWS["valve"])
    ap.add_argument("--rpm", type=float, default=1500, help="camshaft rpm (half of engine rpm)")
    args = ap.parse_args()

    # 1. what the camera saw
    r = analyze(args.track)
    old, p = r["best"], r["fits"][r["best"]][0]
    print(f"measured: {old}, lift {p[3]:.2f} mm, open {p[1]:.1f} deg, close {p[2]:.1f} deg")

    # 2. design values: round off the measuring noise, same lift and same total event
    h = round(p[3], 1)
    b = float(round((p[1] + p[2]) / 2))     # equal sides: no accel jump at the nose
    Rb, Rr = PRESETS["valve"]["Rb"], PRESETS["valve"]["Rr"]
    print(f"design:   {args.law}, lift {h} mm, open {b:g} deg, close {b:g} deg")

    # 3. geometry check; grow the base circle if the lobe is too steep or too sharp
    def geometry(law, Rb):
        return design_check(law, Rb, Rr, h, np.radians(b), 0.0, np.radians(b))

    Rb_new = Rb
    while Rb_new < 3 * Rb:
        pa, rho = geometry(args.law, Rb_new)
        if pa <= PA_MAX and rho >= RHO_RATIO * Rr:
            break
        Rb_new += 0.5
    else:
        raise SystemExit("no base circle up to 3x works, change the law or the event angles")
    print(f"base circle: {Rb} -> {Rb_new} mm")

    # 4. before / after numbers
    rows, curves = [], {}
    for tag, law, R in [("before", old, Rb), ("after", args.law, Rb_new)]:
        x, s, v, a, j = exact_svaj(law, [0, b, b, h, 0], args.rpm, n=72000)   # fine grid: peak jerk within 0.1%
        pa, rho = geometry(law, R)
        rows.append(dict(cam=tag, law=law, base_R_mm=R, press_angle_deg=pa, min_rho_mm=rho, rho_over_roller=rho / Rr,
                         peak_vel=np.abs(v).max(),
                         peak_acc=np.inf if law == "constvel" else np.abs(a).max(),
                         peak_jerk=np.inf if law in INF_JERK else np.abs(j).max()))
        curves[tag] = (law, x, s, v, a, j)
    df = pd.DataFrame(rows)
    os.makedirs("results/redesign", exist_ok=True)
    df.to_csv("results/redesign/redesign.csv", index=False, float_format="%.3f")
    print(); print(df.round(2).to_string(index=False))
    print("(m/s, m/s2, m/s3 at", f"{args.rpm:g} rpm cam = {2 * args.rpm:g} rpm engine)\n")

    # 5. new profile for SolidWorks
    out = f"cad/redesign_{args.law}.txt"
    export_profile(args.law, out, Rb_new, Rr, h, b, 0.0, b)
    ref = f"cad/valve_{args.law}.txt"
    if os.path.exists(ref):
        A, B = np.loadtxt(out), np.loadtxt(ref)
        if A.shape == B.shape:
            print(f"largest difference from {ref}: {np.abs(A - B).max():.4f} mm")

    # 6. before / after plot
    fig, ax = plt.subplots(4, 1, figsize=(8, 9), sharex=True)
    for tag, color in [("before", "C3"), ("after", "C0")]:
        law, x, *svaj = curves[tag]
        for k, y in enumerate(svaj):
            ax[k].plot(x, y, color=color, lw=1.6, label=f"{tag}: {law}")
    for k, lab in enumerate(["S (mm)", "V (m/s)", "A (m/s²)", "J (m/s³)"]):
        ax[k].set_ylabel(lab); ax[k].grid(alpha=0.3)
    if old in INF_JERK:
        lim = 1.6 * np.abs(curves["after"][5]).max()
        ax[3].set_ylim(-lim, lim)
        ax[3].set_title(f"{old} spikes are infinite in theory (clipped)", fontsize=9)
    if old == "constvel":
        lim = 1.6 * np.abs(curves["after"][4]).max()
        ax[2].set_ylim(-lim, lim)
    ax[0].legend(); ax[0].set_xlim(-40, 2 * b + 40)
    ax[0].set_title(f"Valve cam redesign at {2 * args.rpm:g} engine rpm: same lift, same event", fontsize=10)
    ax[3].set_xlabel("cam angle from start of opening (deg)")
    fig.tight_layout(); fig.savefig("results/redesign/before_after.png", dpi=150)
    print("saved results/redesign/before_after.png")
