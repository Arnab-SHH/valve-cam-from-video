"""
cam_synth.py - helper for the "valve cam from video" project.

Main case: an engine VALVE CAM (single-dwell: open, close, rest on the base
circle) with a roller lifter. The old double-dwell "pusher" cam is kept as a
second preset.

Modes
  1. dataset : random cam-follower frames + YOLO-pose labels
               (3 keypoints: cam center, cam mark, follower tip = roller center).
               Mix: ~70% valve-type cams, ~30% double-dwell cams.
  2. video   : test video of one cam with a known motion law, plus
               _truth.csv (per frame) and _truth.json (true law, angles, lift).
               By default it uses the same geometry as the SolidWorks profile
               (mm), so Python and SolidWorks results can be compared directly.
  3. profile : cam profile as X Y Z points (mm) for SolidWorks
               (Insert > Curve > Curve Through XYZ Points).
  4. check   : pressure angle, radius of curvature and peak accel/jerk for
               every law of a preset.

Examples
  python cam_synth.py --seed 0 dataset --n 5000 --out data/cam_pose
  python cam_synth.py --seed 1 video --law harmonic --out videos/py_harmonic.mp4
  python cam_synth.py profile --law poly3456 --out cad/valve_poly3456.txt
  python cam_synth.py check --cam valve --rpm 1500

Cam setup: radial plate cam, in-line translating roller follower.
Rise over b1, top dwell d1 (0 for a valve cam), fall over b2, bottom dwell.
Theory: Norton, Design of Machinery, Ch. 8 (8.3 double-dwell, 8.4 single-dwell).
"""
import argparse, os, random, csv, json
import numpy as np
import cv2

# Valve preset: small-block-Chevy-like roller cam (0.750 in roller wheel,
# ~0.6 in base circle radius, ~0.32 in lobe lift). Lobe event 140 cam deg
# (= 280 crank deg, no lash ramps).
PRESETS = {
    "valve": dict(Rb=15.0, Rr=9.5, h=8.0, b1=70.0, d1=0.0, b2=70.0),
    "pusher": dict(Rb=40.0, Rr=8.0, h=20.0, b1=90.0, d1=60.0, b2=90.0),
}
CAM_LAWS = {
    # single-dwell: harmonic & constvel are bad (infinite jerk / accel),
    # cycloidal is legal but wasteful (accel drops to 0 at the nose),
    # poly3456 and dblharm are the textbook single-dwell choices.
    "valve": ["harmonic", "cycloidal", "poly3456", "dblharm", "constvel"],
    "pusher": ["harmonic", "cycloidal", "poly345", "constvel"],
}
ALL_LAWS = sorted(set(CAM_LAWS["valve"] + CAM_LAWS["pusher"]))


# ---------- motion laws: rise fraction, x = 0..1 through the rise ----------
def law_frac(law, x):
    x = np.clip(x, 0, 1)
    if law == "harmonic":
        return 0.5 * (1 - np.cos(np.pi * x))
    if law == "cycloidal":
        return x - np.sin(2 * np.pi * x) / (2 * np.pi)
    if law == "poly345":
        return 10 * x**3 - 15 * x**4 + 6 * x**5
    if law == "poly3456":  # first half of 64u^3-192u^4+192u^5-64u^6 over the whole rise-fall
        u = x / 2
        return 64 * u**3 - 192 * u**4 + 192 * u**5 - 64 * u**6
    if law == "dblharm":   # double harmonic (single-dwell)
        return 0.5 * ((1 - np.cos(np.pi * x)) - 0.25 * (1 - np.cos(2 * np.pi * x)))
    if law == "constvel":  # violates the Fundamental Law
        return x
    raise ValueError(law)


def lift(theta, law, h, b1, d1, b2):
    """Follower lift s(theta), theta in radians. Rise, top dwell, fall (time-reversed rise), bottom dwell."""
    t = np.mod(theta, 2 * np.pi)
    s = np.zeros_like(t, dtype=float)
    rise = t < b1
    s[rise] = h * law_frac(law, t[rise] / b1)
    top = (t >= b1) & (t < b1 + d1)
    s[top] = h
    fall = (t >= b1 + d1) & (t < b1 + d1 + b2)
    s[fall] = h * law_frac(law, 1 - (t[fall] - b1 - d1) / b2)
    return s


def svaj(law, h, b1, d1, b2, n=36000):
    """theta grid and s, v, a, j per radian (numerical, fine grid)."""
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    d = th[1] - th[0]
    s = lift(th, law, h, b1, d1, b2)
    v = np.gradient(s, d); a = np.gradient(v, d); j = np.gradient(a, d)
    return th, s, v, a, j


def design_check(law, Rb, Rr, h, b1, d1, b2):
    """Max pressure angle (deg) and min convex radius of curvature of the pitch curve."""
    th, s, v, a, _ = svaj(law, h, b1, d1, b2, n=7200)
    R = Rb + Rr + s
    pa = np.degrees(np.arctan(np.abs(v) / R)).max()
    rho = (R**2 + v**2) ** 1.5 / (R**2 + 2 * v**2 - R * a)
    rho_min = rho[rho > 0].min()
    return pa, rho_min


def cam_surface(law, Rb, Rr, h, b1, d1, b2, n=720):
    """Cam surface points in the cam frame (cam angle 0), same units as Rb.
    Follower sits on +y. Cam turns CCW, so the pitch point at cam-frame angle a
    touches the follower when the cam angle is phi = pi/2 - a.
    Exact roller envelope: along each ray from the cam center, the surface is
    where the ray first enters any roller circle placed on the pitch curve.
    Works for sharp-cornered laws (constvel) too, unlike a simple normal offset."""
    Rp = Rb + Rr
    a = np.linspace(0, 2 * np.pi, 4 * n, endpoint=False)           # pitch curve (roller centers)
    r = Rp + lift(np.pi / 2 - a, law, h, b1, d1, b2)
    q = np.stack([r * np.cos(a), r * np.sin(a)], 1)
    psi = np.linspace(0, 2 * np.pi, n, endpoint=False)             # output rays
    u = np.stack([np.cos(psi), np.sin(psi)], 1)
    proj = u @ q.T                                                 # (n, 4n)
    perp2 = (q**2).sum(1)[None, :] - proj**2
    hit = np.where((perp2 < Rr**2) & (proj > 0), proj - np.sqrt(np.clip(Rr**2 - perp2, 0, None)), np.inf)
    rs = hit.min(1)
    return rs[:, None] * u


def follower_lift(cfg, phi):
    """Real lift of the roller resting on the cam surface (not the ideal formula).
    Same as the formula for smooth laws; lower at sharp corners (constvel),
    because a round roller can't follow a sharp-cornered pitch curve."""
    x, y = rot(cfg["surface"], phi).T
    Rr = cfg["Rr"]
    m = np.abs(x) < Rr
    return (y[m] + np.sqrt(Rr**2 - x[m] ** 2)).max() - (cfg["Rb"] + Rr)


def rot(p, ang):
    c, s = np.cos(ang), np.sin(ang)
    return p @ np.array([[c, s], [-s, c]])


# ---------- drawing ----------
def rand_color(lo=0, hi=255):
    return tuple(int(v) for v in np.random.randint(lo, hi, 3))


def draw_frame(cfg, phi, W=640, H=640, style=None):
    """Draw one frame. Returns image, keypoints [(x,y)] in pixels (y down), lift."""
    st = style
    img = np.full((H, W, 3), st["bg"], np.uint8)
    if st["noise_bg"]:
        img = cv2.add(img, np.random.randint(0, 40, img.shape, dtype=np.uint8))

    px = st["scale"]
    cx, cy = st["center"]

    def to_px(p):
        return np.stack([cx + p[:, 0] * px, cy - p[:, 1] * px], 1)

    # draw with sub-pixel coordinates (1/16 px). Whole-pixel rounding moved the
    # roller by up to 1 px (~0.14 mm), enough to confuse harmonic with 3-4-5-6.
    SH = 4
    fx = lambda v: int(round(float(v) * 2**SH))

    def dot(p, r, color, thick=-1):
        cv2.circle(img, (fx(p[0]), fx(p[1])), fx(r), color, thick, cv2.LINE_AA, SH)

    surf = rot(cfg["surface"], phi)
    poly = np.round(to_px(surf) * 2**SH).astype(np.int32)
    cv2.fillPoly(img, [poly], st["cam"], cv2.LINE_AA, SH)
    cv2.polylines(img, [poly], True, st["edge"], 2, cv2.LINE_AA, SH)

    dot((cx, cy), max(3, 0.12 * cfg["Rb"] * px), st["shaft"])
    mark = rot(np.array([[0.8 * cfg["Rb"], 0.0]]), phi)
    mk = to_px(mark)[0]
    dot(mk, max(3, 0.1 * cfg["Rb"] * px), st["mark"])

    s = follower_lift(cfg, phi)
    yf = cfg["Rb"] + cfg["Rr"] + s
    tip = to_px(np.array([[0.0, yf]]))[0]
    stem_w = max(4, 1.6 * cfg["Rr"] * px)  # lifter body a bit narrower than the wheel
    cv2.rectangle(img, (fx(tip[0] - stem_w / 2), 0), (fx(tip[0] + stem_w / 2), fx(tip[1])),
                  st["follower"], -1, cv2.LINE_AA, SH)
    dot(tip, cfg["Rr"] * px, st["roller"])
    dot(tip, cfg["Rr"] * px, st["edge"], 1)
    dot(tip, max(2, 0.2 * cfg["Rr"] * px), st["edge"])  # axle

    kpts = np.array([[cx, cy], mk, tip], float)

    if st["roll"]:
        M = cv2.getRotationMatrix2D((W / 2, H / 2), st["roll"], 1.0)
        img = cv2.warpAffine(img, M, (W, H), borderMode=cv2.BORDER_REPLICATE)
        kpts = np.c_[kpts, np.ones(3)] @ M.T
    if st["blur"]:
        img = cv2.GaussianBlur(img, (st["blur"], st["blur"]), 0)
    if st["noise"]:
        n = np.random.normal(0, st["noise"], img.shape)
        img = np.clip(img.astype(float) + n, 0, 255).astype(np.uint8)
    return img, kpts, s


def make_cfg(cam, law, Rb, Rr, h, b1, d1, b2, n=720):
    """b1, d1, b2 in degrees."""
    cfg = dict(cam=cam, law=law, Rb=Rb, Rr=Rr, h=h,
               b1=np.radians(b1), d1=np.radians(d1), b2=np.radians(b2))
    cfg["surface"] = cam_surface(law, Rb, Rr, h, cfg["b1"], cfg["d1"], cfg["b2"], n)
    return cfg


def random_cam(law=None, cam=None):
    """Random cam in arbitrary units. Rejects shapes that would undercut or jam."""
    cam = cam or ("valve" if random.random() < 0.7 else "pusher")
    for _ in range(200):
        Rb = random.uniform(2.0, 3.5)
        if cam == "valve":
            Rr = Rb * random.uniform(0.45, 0.75)
            h = Rb * random.uniform(0.35, 0.65)
            b1 = random.uniform(55, 85); b2 = b1 * random.uniform(0.9, 1.1); d1 = 0.0
        else:
            Rr = random.uniform(0.3, 0.7)
            h = random.uniform(0.8, 2.0)
            b1 = random.uniform(70, 130); d1 = random.uniform(20, 70); b2 = random.uniform(70, 130)
        L = law or random.choice(CAM_LAWS[cam])
        pa, rho = design_check(L, Rb, Rr, h, np.radians(b1), np.radians(d1), np.radians(b2))
        if pa < 35 and (L == "constvel" or rho > 1.15 * Rr):
            return make_cfg(cam, L, Rb, Rr, h, b1, d1, b2)
    raise RuntimeError("no valid random cam found")


def random_style(cfg, W=640, H=640, plain=False):
    reach = cfg["Rb"] + cfg["Rr"] * 2 + cfg["h"]
    scale = (0.85 if plain else random.uniform(0.55, 0.85)) * (H / 2) / reach
    return dict(
        bg=(235, 235, 235) if plain else rand_color(),
        noise_bg=False if plain else random.random() < 0.3,
        cam=(120, 140, 160) if plain else rand_color(),
        edge=(40, 40, 40) if plain else rand_color(0, 120),
        shaft=(30, 30, 30) if plain else rand_color(),
        mark=(0, 0, 220) if plain else rand_color(),
        follower=(90, 90, 90) if plain else rand_color(),
        roller=(60, 60, 60) if plain else rand_color(),
        scale=scale,
        center=(W / 2 + (0 if plain else random.uniform(-60, 60)),
                H * 0.62 + (0 if plain else random.uniform(-40, 40))),
        roll=0 if plain else random.uniform(-8, 8),
        blur=0 if plain else random.choice([0, 0, 3, 5]),
        noise=0 if plain else random.choice([0, 0, 4, 8]),
    )


# ---------- modes ----------
def make_dataset(n, out, val_frac=0.15, W=640, H=640):
    for sub in ["images/train", "images/val", "labels/train", "labels/val"]:
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    for i in range(n):
        cfg = random_cam()
        st = random_style(cfg, W, H)
        phi = random.uniform(0, 2 * np.pi)
        img, k, _ = draw_frame(cfg, phi, W, H, st)
        split = "val" if random.random() < val_frac else "train"
        name = f"cam_{i:06d}"
        cv2.imwrite(os.path.join(out, "images", split, name + ".jpg"), img)
        surf_px = np.stack([st["center"][0] + rot(cfg["surface"], phi)[:, 0] * st["scale"],
                            st["center"][1] - rot(cfg["surface"], phi)[:, 1] * st["scale"]], 1)
        if st["roll"]:
            M = cv2.getRotationMatrix2D((W / 2, H / 2), st["roll"], 1.0)
            surf_px = np.c_[surf_px, np.ones(len(surf_px))] @ M.T
        ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)  # whole roller inside the box
        roller = k[2] + cfg["Rr"] * st["scale"] * np.stack([np.cos(ang), np.sin(ang)], 1)
        pts = np.vstack([surf_px, k, roller])
        x0, y0 = np.clip(pts.min(0) - 20, 0, [W, H])
        x1, y1 = np.clip(pts.max(0) + 20, 0, [W, H])
        line = [0, (x0 + x1) / 2 / W, (y0 + y1) / 2 / H, (x1 - x0) / W, (y1 - y0) / H]
        for x, y in k:
            vis = 2 if 0 <= x < W and 0 <= y < H else 0
            line += [x / W, y / H, vis]
        with open(os.path.join(out, "labels", split, name + ".txt"), "w") as f:
            f.write(" ".join(f"{v:.6f}" if j else "0" for j, v in enumerate(line)) + "\n")
        if (i + 1) % 500 == 0:
            print(f"{i + 1}/{n}")
    with open(os.path.join(out, "data.yaml"), "w") as f:
        f.write(f"path: {os.path.abspath(out)}\ntrain: images/train\nval: images/val\n"
                "kpt_shape: [3, 3]\nflip_idx: [0, 1, 2]\nnames:\n  0: cam\n"
                "kpt_names:\n  0: [cam_center, cam_mark, follower_tip]\n")
    print("done ->", out)


def make_video(law, out, cam="valve", random_geom=False, rpm=10, fps=30, revs=2, W=960, H=720):
    if random_geom:
        cfg = random_cam(law, cam)
    else:
        p = PRESETS[cam]
        cfg = make_cfg(cam, law, p["Rb"], p["Rr"], p["h"], p["b1"], p["d1"], p["b2"], n=2880)
    st = random_style(cfg, W, H, plain=True)
    frames = int(revs * 60 / rpm * fps)
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    rows = []
    for f in range(frames):
        phi = 2 * np.pi * rpm / 60 * f / fps
        img, k, s = draw_frame(cfg, phi, W, H, st)
        vw.write(img)
        rows.append([f, f / fps, np.degrees(phi) % 360, s, *k.ravel()])
    vw.release()
    units = "units" if random_geom else "mm"
    with open(os.path.splitext(out)[0] + "_truth.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "t_s", "cam_deg", f"lift_{units}", "cx", "cy", "mx", "my", "fx", "fy"])
        w.writerows(rows)
    meta = dict(cam=cam, law=law, units=units, Rb=cfg["Rb"], Rr=cfg["Rr"], h=cfg["h"],
                rise_deg=np.degrees(cfg["b1"]), dwell_top_deg=np.degrees(cfg["d1"]),
                fall_deg=np.degrees(cfg["b2"]),
                dwell_bottom_deg=360 - np.degrees(cfg["b1"] + cfg["d1"] + cfg["b2"]),
                peak_lift_real=max(r[3] for r in rows),  # < h only if the law has sharp corners
                px_per_unit=st["scale"], rpm=rpm, fps=fps, direction="CCW",
                start="mark on +X, follower on +Y at the start of the rise")
    with open(os.path.splitext(out)[0] + "_truth.json", "w") as fh:
        json.dump(meta, fh, indent=2)
    print(f"{out}: {cam}/{law}, Rb={cfg['Rb']:.2f}, Rr={cfg['Rr']:.2f}, h={cfg['h']:.2f} {units}, "
          f"rise {np.degrees(cfg['b1']):.0f} / top dwell {np.degrees(cfg['d1']):.0f} / "
          f"fall {np.degrees(cfg['b2']):.0f} deg, px/{units}={st['scale']:.1f}")


def export_profile(law, out, Rb, Rr, h, b1, d1, b2, n=1440):
    surf = cam_surface(law, Rb, Rr, h, np.radians(b1), np.radians(d1), np.radians(b2), n)
    surf = np.vstack([surf, surf[:1]])
    np.savetxt(out, np.c_[surf, np.zeros(len(surf))], fmt="%.4f", delimiter=" ")
    print(f"{out}: {law}, base circle R{Rb} mm, roller R{Rr} mm, lift {h} mm, "
          f"rise {b1} / top dwell {d1} / fall {b2} / bottom dwell {360 - b1 - d1 - b2} deg")


def check_preset(cam, rpm, p):
    """Table of design numbers per law at a given camshaft speed."""
    w = 2 * np.pi * rpm / 60
    print(f"{cam} cam: Rb {p['Rb']} mm, roller R{p['Rr']} mm, lift {p['h']} mm, "
          f"rise {p['b1']} / dwell {p['d1']} / fall {p['b2']} deg, camshaft {rpm:g} rpm")
    print(f"{'law':10s} {'max press. angle':>17s} {'min rho (pitch)':>16s} {'peak |accel|':>14s} {'peak |jerk|':>14s}")
    for L in CAM_LAWS[cam]:
        b1, d1, b2 = np.radians([p["b1"], p["d1"], p["b2"]])
        _, s, v, a, j = svaj(L, p["h"], b1, d1, b2)
        pa, rho = design_check(L, p["Rb"], p["Rr"], p["h"], b1, d1, b2)
        A = np.abs(a).max() * w**2 / 1000      # mm/rad^2 -> m/s^2
        J = np.abs(j).max() * w**3 / 1000      # m/s^3 (numerical: huge = infinite in theory)
        print(f"{L:10s} {pa:15.1f} deg {rho:13.1f} mm {A:10.0f} m/s2 {J:12.3g} m/s3")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None, help="put BEFORE the mode, e.g. --seed 1 video ...")
    sp = ap.add_subparsers(dest="mode", required=True)
    a = sp.add_parser("dataset"); a.add_argument("--n", type=int, default=5000); a.add_argument("--out", default="cam_pose")
    b = sp.add_parser("video"); b.add_argument("--law", choices=ALL_LAWS, required=True); b.add_argument("--out", required=True)
    b.add_argument("--cam", choices=list(PRESETS), default="valve")
    b.add_argument("--random-geom", action="store_true", help="random shape instead of the SolidWorks preset")
    b.add_argument("--rpm", type=float, default=10); b.add_argument("--fps", type=int, default=30)
    c = sp.add_parser("profile"); c.add_argument("--law", choices=ALL_LAWS, required=True); c.add_argument("--out", required=True)
    c.add_argument("--cam", choices=list(PRESETS), default="valve")
    for k in ["Rb", "Rr", "h", "b1", "d1", "b2"]:
        c.add_argument(f"--{k}", type=float, default=None, help="overrides the preset")
    d = sp.add_parser("check"); d.add_argument("--cam", choices=list(PRESETS), default="valve")
    d.add_argument("--rpm", type=float, default=1500, help="camshaft rpm (half of engine rpm)")
    args = ap.parse_args()
    if args.seed is not None:
        random.seed(args.seed); np.random.seed(args.seed)
    if args.mode == "dataset":
        make_dataset(args.n, args.out)
    elif args.mode == "video":
        if args.law not in CAM_LAWS[args.cam]:
            ap.error(f"law {args.law} is not used for a {args.cam} cam: {CAM_LAWS[args.cam]}")
        make_video(args.law, args.out, args.cam, args.random_geom, args.rpm, args.fps)
    elif args.mode == "profile":
        p = {k: (getattr(args, k) if getattr(args, k) is not None else v) for k, v in PRESETS[args.cam].items()}
        export_profile(args.law, args.out, **p)
    else:
        check_preset(args.cam, args.rpm, PRESETS[args.cam])
