"""app.py - web app: cam video in, motion law + warnings + redesigned lobe out.

Usage:  python app.py      then open http://127.0.0.1:7860
Needs:  models/best.pt (the trained keypoint model)
"""
import os, tempfile
import cv2
import numpy as np
import pandas as pd
import gradio as gr
from ultralytics import YOLO
from cam_synth import export_profile
from track import refine_roller
from svaj import analyze, plot, verdict
from redesign import design, plot_compare

NEW_LAW = "poly3456"
MAX_FRAMES = 900
NAMES = {"harmonic": "Simple harmonic", "cycloidal": "Cycloidal", "poly3456": "3-4-5-6 polynomial",
         "dblharm": "Double harmonic", "constvel": "Constant velocity"}
EXAMPLES = [f"videos/{v}.mp4" for v in ("sw_valve_harmonic", "sw_valve_poly3456")]   # H.264, so browsers can play them
model = YOLO("models/best.pt")


def track(video, csv, progress):
    """Same three stages as track.py, for one video."""
    cap = cv2.VideoCapture(video)
    fps, total = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if not fps or total < 30:
        raise gr.Error("Can't read this video, or it is too short.")
    if total > MAX_FRAMES:
        raise gr.Error(f"Video is too long ({total} frames). Trim it to about 2 cam turns, {MAX_FRAMES} frames at most.")
    k, gray = [], []
    for i, r in enumerate(model.predict(video, stream=True, verbose=False, conf=0.25)):
        gray.append(cv2.cvtColor(r.orig_img, cv2.COLOR_BGR2GRAY))
        k.append(r.keypoints.xy.cpu().numpy()[0] if len(r.boxes) else np.full((3, 2), np.nan))
        progress(0.9 * min(1, (i + 1) / total), desc=f"Tracking frame {i + 1}/{total}")
    k = np.array(k, dtype=float)
    missed = int(np.isnan(k[:, 0, 0]).sum())
    if missed > 0.2 * len(k):
        raise gr.Error(f"No cam found in {missed} of {len(k)} frames. Use a front view like the examples.")
    f, cam = refine_roller(gray, k)
    pd.DataFrame({"t_s": np.arange(len(k)) / fps, "cx": cam[0], "cy": cam[1], "mx": k[:, 1, 0], "my": k[:, 1, 1],
                  "fx": f[:, 0], "fy": f[:, 1]}).to_csv(csv, index=False)


def run(video, engine_rpm, progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video or click an example first.")
    if not engine_rpm or engine_rpm <= 0:
        raise gr.Error("Engine speed must be above 0.")
    rpm = engine_rpm / 2                                   # camshaft turns at half engine speed
    out = tempfile.mkdtemp()
    try:
        track(video, f"{out}/track.csv", progress)
        progress(0.92, desc="Fitting motion laws")
        r = analyze(f"{out}/track.csv")
    except gr.Error:
        raise
    except Exception as e:
        raise gr.Error(f"Couldn't measure this cam ({e}). The video needs about 2 full turns at constant speed.")

    law = r["best"]
    p, rms = r["fits"][law]
    margin = sorted(v[1] for v in r["fits"].values())[1] / rms
    lines = [f"## {NAMES[law]}", f"**{verdict(law)}**", "",
             f"Lift **{p[3]:.2f} mm**, opens over **{p[1]:.1f}°**, closes over **{p[2]:.1f}°** of cam rotation. "
             f"Fit error {rms:.3f} mm."]
    if margin < 1.3:
        lines += ["", "⚠️ Two laws fit almost equally well, so the detected law is not certain."]
    if rms > 0.1:
        lines += ["", "⚠️ No law fits well. This cam may use a different law, or the tracking failed."]
    plot("cam from video", r, rpm, out)
    svaj_png = f"{out}/cam from video.png"

    if law == NEW_LAW:
        lines += ["", "This lobe already uses the recommended law, so no redesign is needed."]
        return "\n".join(lines), svaj_png, None, None, None

    progress(0.96, desc="Designing the new lobe")
    try:
        cam, df, curves = design(r, NEW_LAW, rpm)
    except ValueError as e:
        lines += ["", f"⚠️ No redesign: {e}."]
        return "\n".join(lines), svaj_png, None, None, None
    plot_compare(curves, cam, rpm, f"{out}/before_after.png")
    txt = f"{out}/redesign_{NEW_LAW}.txt"
    export_profile(NEW_LAW, txt, **cam)
    num = lambda v, f: "infinite" if np.isinf(v) else format(v, f)
    a, b = df.iloc[0], df.iloc[1]
    table = [["Motion law", NAMES[a.law], NAMES[b.law].replace(" polynomial", "")],
             ["Peak jerk (m/s³)", num(a.peak_jerk, ",.0f"), num(b.peak_jerk, ",.0f")],
             ["Peak acceleration (m/s²)", num(a.peak_acc, ",.0f"), num(b.peak_acc, ",.0f")],
             ["Max pressure angle (°)", num(a.press_angle_deg, ".1f"), num(b.press_angle_deg, ".1f")],
             ["Min pitch radius / roller radius", num(a.rho_over_roller, ".2f"), num(b.rho_over_roller, ".2f")],
             ["Base circle radius (mm)", num(a.base_R_mm, ".1f"), num(b.base_R_mm, ".1f")]]
    return "\n".join(lines), svaj_png, table, f"{out}/before_after.png", txt


with gr.Blocks(title="Valve Cam from Video") as demo:
    gr.Markdown("# Valve Cam from Video\n"
                "Upload a video of a turning valve cam. The app tracks it, works out its motion law, "
                "flags designs that hammer the valvetrain, and designs a smoother lobe.")
    with gr.Row():
        with gr.Column():
            video = gr.Video(label="Cam video (front view, about 2 turns, constant speed)", sources=["upload"])
            rpm_in = gr.Number(3000, label="Engine speed for V, A, J (rpm)", minimum=1)
            btn = gr.Button("Analyze", variant="primary")
            gr.Examples([[v] for v in EXAMPLES if os.path.exists(v)], inputs=[video])
            gr.Markdown("**Limits:** simple 2D plate cam turning counter-clockwise, roller lifter straight above it. "
                        "Scale assumes a 15 mm base circle and a 9.5 mm roller radius.")
        with gr.Column():
            summary = gr.Markdown()
            svaj_img = gr.Image(label="Measured cam: S V A J", type="filepath")
    gr.Markdown("## Redesigned lobe")
    with gr.Row():
        with gr.Column():
            tbl = gr.Dataframe(headers=["", "Before", "After"], label="Before / after", interactive=False)
            file = gr.File(label="New profile for SolidWorks (Insert > Curve > Curve Through XYZ Points)")
        ba_img = gr.Image(label="Before / after", type="filepath")
    btn.click(run, [video, rpm_in], [summary, svaj_img, tbl, ba_img, file])

if __name__ == "__main__":
    demo.launch()
