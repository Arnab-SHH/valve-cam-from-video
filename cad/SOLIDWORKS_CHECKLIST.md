# SolidWorks checklist (Day 1, part C) — valve cam

All five profiles: base circle R15 mm, roller R9.5 mm (Ø19 mm, 0.750 in), lobe lift 8 mm, open 70° / close 70° / rest 220° on the base circle.
Checked in Python: all are clean closed curves (1440 points), and a R9.5 roller touches every one at every angle (gap 0.000 mm).
Exception: `valve_constvel.txt` has a pointed nose. The roller rides over it and only reaches 7.72 mm, not 8. That's real, so expect SolidWorks to show the same.

Build at least **harmonic** (the "bad" cam, infinite jerk) and **poly3456** (the fix). The rest are optional.

## Parts

1. **Cam lobe:** Front Plane sketch, origin = cam center. Insert > Curve > Curve Through XYZ Points > Browse to `cad/valve_<law>.txt` → Convert Entities → Extrude 10 mm. Shaft hole Ø6 mm at the origin. Red mark: a Ø3 mm dot (cut 0.5 mm deep, red appearance) at **12 mm** from center on **+X**. Keep it well away from the shaft hole: the model mixes them up when they're close.
2. **Lifter:** body Ø21 mm (0.842 in) with a slot at the bottom, and a roller Ø19 mm × 6 mm on a Ø4 mm axle (separate part, or one part if mates get messy).
3. **Frame:** plate with a shaft pin at the origin and a guide block with a Ø21 mm vertical bore above it, so the lifter axis is the vertical line through the cam center.

## Assembly

- Frame fixed. Cam concentric to the shaft pin + coincident faces.
- Lifter concentric to the guide bore. Roller concentric to the lifter axle.
- Mechanical Mates > **Cam mate**: roller's round face to the cam's outer face.

## Must-match conventions (so SolidWorks matches the Python truth)

1. **Start pose:** red mark on +X, lifter straight up, roller sitting on the base circle at the start of the opening flank.
2. Rotary motor on the cam, **counter-clockwise** seen from the Front view. If it runs clockwise, closing comes before opening and Day 2's angles come out mirrored.
3. **10 RPM** (60°/s, 6 s per rev), study length 12 s, 30 fps → 360 frames, same as the Python videos.
4. Light background, cam one color, lifter another, mark red. Front view, mechanism ~70% of frame, 1280×720.
5. Save as `videos/sw_valve_<law>.mp4`.

## Quick test that the mate is right

Measure the roller-center height above the cam center:
- t = 0 s → **24.5 mm** (15 + 9.5)
- t = 70/60 = **1.17 s** → **32.5 mm** (full 8 mm lift; constvel: 32.2 mm)
- t = 2.33 s and later, up to 6 s → back to 24.5 mm (resting on the base circle)

If the cam mate fights you, skip it for now: the Python videos are enough to finish Day 2.
