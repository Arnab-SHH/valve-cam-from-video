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
Rb, Rr = PRESETS["valve"]["Rb"], PRESETS["valve"]["Rr"]


def design(r, law, rpm):
    """r: result of svaj.analyze. Returns the new cam (dict), the before/after table and the curves."""
    old, p = r["best"], r["fits"][r["best"]][0]
    h = round(p[3], 1)                      # round off the measuring noise, same lift and same total event
    b = float(round((p[1] + p[2]) / 2))     # equal sides: no accel jump at the nose

    def geometry(law, Rb):
        return design_check(law, Rb, Rr, h, np.radians(b), 0.0, np.radians(b))

    # grow the base circle if the lobe is too steep or too sharp
    Rb_new = Rb
    while Rb_new < 3 * Rb:
        pa, rho = geometry(law, Rb_new)
        if pa <= PA_MAX and rho >= RHO_RATIO * Rr:
            break
        Rb_new += 0.5
    else:
        raise ValueError("no base circle up to 3x works, change the law or the event angles")

    rows, curves = [], {}
    for tag, L, R in [("before", old, Rb), ("after", law, Rb_new)]:
        x, s, v, a, j = exact_svaj(L, [0, b, b, h, 0], rpm, n=72000)   # fine grid: peak jerk within 0.1%
        pa, rho = geometry(L, R)
        rows.append(dict(cam=tag, law=L, base_R_mm=R, press_angle_deg=pa, min_rho_mm=rho, rho_over_roller=rho / Rr,
                         peak_vel=np.abs(v).max(),
                         peak_acc=np.inf if L == "constvel" else np.abs(a).max(),
                         peak_jerk=np.inf if L in INF_JERK else np.abs(j).max()))
        curves[tag] = (L, x, s, v, a, j)
    cam = dict(Rb=Rb_new, Rr=Rr, h=h, b1=b, d1=0.0, b2=b)
    return cam, pd.DataFrame(rows), curves


def plot_compare(curves, cam, rpm, out):
    """Before / after S V A J plot."""
    old, b = curves["before"][0], cam["b1"]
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
    ax[0].set_title(f"Valve cam redesign at {2 * rpm:g} engine rpm: same lift, same event", fontsize=10)
    ax[3].set_xlabel("cam angle from start of opening (deg)")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", default="results/tracks/sw_valve_harmonic.csv")
    ap.add_argument("--law", default="poly3456", choices=CAM_LAWS["valve"])
    ap.add_argument("--rpm", type=float, default=1500, help="camshaft rpm (half of engine rpm)")
    args = ap.parse_args()

    r = analyze(args.track)
    p = r["fits"][r["best"]][0]
    print(f"measured: {r['best']}, lift {p[3]:.2f} mm, open {p[1]:.1f} deg, close {p[2]:.1f} deg")
    cam, df, curves = design(r, args.law, args.rpm)
    print(f"design:   {args.law}, lift {cam['h']} mm, open {cam['b1']:g} deg, close {cam['b2']:g} deg")
    print(f"base circle: {Rb} -> {cam['Rb']} mm")

    os.makedirs("results/redesign", exist_ok=True)
    df.to_csv("results/redesign/redesign.csv", index=False, float_format="%.3f")
    print(); print(df.round(2).to_string(index=False))
    print("(m/s, m/s2, m/s3 at", f"{args.rpm:g} rpm cam = {2 * args.rpm:g} rpm engine)\n")

    out = f"cad/redesign_{args.law}.txt"
    export_profile(args.law, out, **cam)
    ref = f"cad/valve_{args.law}.txt"
    if os.path.exists(ref):
        A, B = np.loadtxt(out), np.loadtxt(ref)
        if A.shape == B.shape:
            print(f"largest difference from {ref}: {np.abs(A - B).max():.4f} mm")

    plot_compare(curves, cam, args.rpm, "results/redesign/before_after.png")
    print("saved results/redesign/before_after.png")
