"""Stitch 4 per-stage Blender panels into one labeled 2x2 studio contact sheet."""

from __future__ import annotations

import argparse
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT_DIR = Path(__file__).resolve().parent.parent
V2_RENDER_DIR = ROOT_DIR / "docs" / "renders" / "v2"


def stitch_2x2(panel_paths: list[Path], labels: list[str], out_path: Path, header: str) -> None:
    imgs = [Image.open(p).convert("RGB") for p in panel_paths]
    pw, ph = imgs[0].size
    header_h = 54
    label_h = 34
    pad = 12

    canvas_w = pw * 2 + pad * 3
    canvas_h = header_h + (ph + label_h) * 2 + pad * 3
    canvas = Image.new("RGB", (canvas_w, canvas_h), (23, 36, 44))
    draw = ImageDraw.Draw(canvas)

    try:
        font_hdr = ImageFont.truetype("/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf", 22)
        font_lbl = ImageFont.truetype("/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf", 16)
    except Exception:
        font_hdr = ImageFont.load_default()
        font_lbl = ImageFont.load_default()

    draw.text((pad, 14), header, fill=(234, 241, 242), font=font_hdr)

    positions = [
        (pad, header_h + pad),
        (pad * 2 + pw, header_h + pad),
        (pad, header_h + pad * 2 + ph + label_h),
        (pad * 2 + pw, header_h + pad * 2 + ph + label_h),
    ]
    for img, lbl, (x, y) in zip(imgs, labels, positions):
        canvas.paste(img, (x, y + label_h))
        draw.rectangle([x, y, x + pw, y + label_h], fill=(38, 57, 67))
        draw.text((x + 12, y + 7), lbl, fill=(180, 250, 232), font=font_lbl)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(out_path))
    print(f"[STITCH] Saved {out_path} ({canvas_w}x{canvas_h})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=int, required=True)
    args = parser.parse_args()

    if args.stage == 1:
        pdir = V2_RENDER_DIR / "stage01_panels"
        stitch_2x2(
            [
                pdir / "p1_iso.png",
                pdir / "p2_front.png",
                pdir / "p3_top.png",
                pdir / "p4_underside.png",
            ],
            [
                "1. Hero 3/4 Isometric (Assembled)",
                "2. Front-Side Cooling Vents & Seam Detail",
                "3. Top-Down Octagonal Deck & Bearing Seat",
                "4. Underside Interior, Ribs & MG996R Cradle",
            ],
            V2_RENDER_DIR / "stage01_p01_base.png",
            "RK6-3F v2 · Asama 1: P01 Taban Govdesi + P01b Alt Kapak + J1 MG996R",
        )
    elif args.stage == 2:
        pdir = V2_RENDER_DIR / "stage02_panels"
        stitch_2x2(
            [
                pdir / "p1_iso.png",
                pdir / "p2_hub_closeup.png",
                pdir / "p3_stacked.png",
                pdir / "p4_underside.png",
            ],
            [
                "1. Hero 3/4 Isometric (P02 Turntable & A-Frame)",
                "2. Coaxial Shoulder Hub, Brass Bushings & Yoke Gap",
                "3. Stacked Fit Check (P01 Base + P02 @ Z=50 mm)",
                "4. Printability, Cable Slot & Underside Horn Recess",
            ],
            V2_RENDER_DIR / "stage02_p02_turntable_shoulder.png",
            "RK6-3F v2 · Asama 2: P02 Doner Tabla + Catal Omuz Govdesi + Koaksiyel Rulman Gobegi",
        )
    elif args.stage == 3:
        pdir = V2_RENDER_DIR / "stage03_panels"
        stitch_2x2(
            [
                pdir / "p1_iso.png",
                pdir / "p2_elbow_closeup.png",
                pdir / "p3_stacked_home.png",
                pdir / "p4_truss_detail.png",
            ],
            [
                "1. Hero 3/4 Isometric (P03 Warren Truss & Elbow Fork)",
                "2. Coaxial J3 Elbow Hub, Crest Ribs & Forearm Gap",
                "3. 3-Stage Stacked Fit (P01 + P02 + P03 @ HOME +28 deg)",
                "4. Printability, J2 Coupling Pocket & Bridge Wire Bore",
            ],
            V2_RENDER_DIR / "stage03_p03_upper_arm.png",
            "RK6-3F v2 · Asama 3: P03 Ust Kol Warren Kafes Kiris + Dirsek Catali + J3 Gobek",
        )
    elif args.stage == 4:
        pdir = V2_RENDER_DIR / "stage04_panels"
        stitch_2x2(
            [
                pdir / "p1_iso.png",
                pdir / "p2_sg90_closeup.png",
                pdir / "p3_stacked_home.png",
                pdir / "p4_printability.png",
            ],
            [
                "1. Hero 3/4 Isometric (P04 Forearm & S4_SG90)",
                "2. Vents, 3-Wire Ribbon & Inline Blue S4_SG90 Close-Up",
                "3. 4-Stage Stacked Fit (P01..P04 @ HOME +28 / +68 deg)",
                "4. Printability, 15.5 mm Elbow Bore & Open SG90 Rails",
            ],
            V2_RENDER_DIR / "stage04_p04_forearm.png",
            "RK6-3F v2 · Asama 4: P04 On Kol Muhafazasi + Gomulu Mavi SG90 + 3-Telli Kablo",
        )
    elif args.stage == 5:
        pdir = V2_RENDER_DIR / "stage05_panels"
        stitch_2x2(
            [
                pdir / "p1_iso.png",
                pdir / "p2_closeup.png",
                pdir / "p3_stacked_home.png",
                pdir / "p4_printability.png",
            ],
            [
                "1. Hero 3/4 Isometric (Wrist Pitch P05 + Roll P06)",
                "2. J5 Blue Cap Hub, Oval Window & Stepped J6 Flange",
                "3. 5-Stage Stacked Fit (P01..P06 @ HOME +28/+68/+84 deg)",
                "4. Printability: P05 Pocket, J4 Horn Recess & P06 Cradle",
            ],
            V2_RENDER_DIR / "stage05_p05_p06_wrist.png",
            "RK6-3F v2 · Asama 5: P05 Bilek Egim Catali + P06 Bilek Donus Tasiyicisi + S5/S6 SG90",
        )
    elif args.stage == 6:
        pdir = V2_RENDER_DIR / "stage06_panels"
        stitch_2x2(
            [
                pdir / "p1_iso_open.png",
                pdir / "p2_grasp_cube.png",
                pdir / "p3_full_arm_home.png",
                pdir / "p4_printability.png",
            ],
            [
                "1. Hero 3/4 Isometric (120 deg 3-Finger Gripper Open)",
                "2. Live 32 mm Cube Grasp & Serrated Pad Close-Up",
                "3. FULL 6-DOF + 3-FINGER ARM ASSEMBLY (@ HOME Pose)",
                "4. Printability: P07 Palm, P07b Cap, P08 Cam & P09 Jaw",
            ],
            V2_RENDER_DIR / "stage06_p07_p08_p09_gripper.png",
            "RK6-3F v2 · Asama 6: P07 Avuc + P08 3-Loplu Kam + P09 3-Parmakli Tutucu",
        )
    elif args.stage == 7:
        pdir = V2_RENDER_DIR / "stage07_panels"
        stitch_2x2(
            [
                pdir / "p1_home_pose.png",
                pdir / "p2_zero_upright.png",
                pdir / "p3_grasp_pose.png",
                pdir / "p4_printable_kit.png",
            ],
            [
                "1. Hero 3/4 Full Assembly (@ HOME Pose)",
                "2. Vertical Zero Upright Pose (~400 mm Stature)",
                "3. Live Full-Arm IK 32 mm Cube Grasp Pose",
                "4. Complete 13-Piece 3D-Printable PLA Kit",
            ],
            V2_RENDER_DIR / "stage07_full_assembly.png",
            "RK6-3F v2 · Asama 7: Tam Montaj, Coklu Poz & 3D Baskiya Hazir Parca Kiti",
        )
    elif args.stage == 23:
        pdir = V2_RENDER_DIR / "stage23_panels"
        stitch_2x2(
            [
                pdir / "p1_full_servo_side.png",
                pdir / "p2_full_bearing_side.png",
                pdir / "p3_j2_closeup.png",
                pdir / "p4_j3_closeup.png",
            ],
            [
                "1. Full Arm @ HOME (-Y Hero Servo Side: J2 + J3 MG996R)",
                "2. Full Arm @ HOME (+Y Counter-Bearing Side)",
                "3. J2 Shoulder Close-Up (Open-Frame S2_MG996R & 3-Wire Ribbon)",
                "4. J3 Elbow Close-Up (Vertical S3_MG996R & Warren Bays)",
            ],
            V2_RENDER_DIR / "stage02_03_joint_servos.png",
            "RK6-3F v2 · J2 Omuz & J3 Dirsek Acik-Cerceve MG996R Servolari",
        )
    else:
        raise ValueError(f"Unsupported stage: {args.stage}")


if __name__ == "__main__":
    main()
