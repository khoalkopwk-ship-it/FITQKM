"""FaceID-style Guided Human Silhouette & Live Conditional Capture Validator.

Combines FITQKM's agreed strict upright frontal pose checks (`validate_person_input`)
with spatial containment inside a minimalist standing-human silhouette cutout.
Pure geometry + COCO 17 keypoints (zero UI dependency, fully unit-testable offline).
"""
from dataclasses import dataclass, field
import cv2
import numpy as np

from core.human_analysis.body import validate_person_input

# Right-half normalized silhouette contour (u >= 0 from center axis, v in [0, 1] top-to-bottom).
# Minimalist upright frontal standing figure: head -> neck -> level shoulders -> straight hanging
# arms slightly separated from hips -> torso extending cleanly below the hip line.
_HALF_SILHOUETTE_UV = [
    (0.000, 0.000),
    (0.055, 0.006),
    (0.102, 0.028),
    (0.132, 0.068),
    (0.136, 0.116),
    (0.122, 0.162),
    (0.094, 0.196),
    (0.082, 0.222),  # neck right
    (0.088, 0.252),  # neck base
    (0.175, 0.268),  # trapezius slope
    (0.310, 0.290),  # shoulder top
    (0.378, 0.330),  # deltoid outer
    (0.408, 0.405),  # upper arm outer
    (0.428, 0.505),  # mid upper arm outer
    (0.448, 0.610),  # elbow outer
    (0.468, 0.735),  # forearm outer
    (0.482, 0.855),  # wrist / hand outer
    (0.468, 0.915),  # hand outer tip
    (0.422, 0.935),  # fingertips
    (0.372, 0.910),  # hand inner tip
    (0.354, 0.845),  # wrist inner
    (0.336, 0.730),  # forearm inner
    (0.318, 0.605),  # elbow inner
    (0.296, 0.495),  # upper arm inner
    (0.268, 0.442),  # armpit notch (clear arm-torso separation)
    (0.256, 0.545),  # ribcage side
    (0.252, 0.660),  # waist side
    (0.266, 0.785),  # hip side
    (0.276, 0.905),  # upper thigh side
    (0.276, 1.000),  # bottom right corner of upper-body cutout
]

# Outer containment envelope (smoothly bridges the narrow armpit gap so natural arm-thickness
# differences aren't falsely rejected, while arm-hip separation is enforced by `min_wrist_hip_gap`).
_HALF_ENVELOPE_UV = [
    (0.000, 0.000),
    (0.065, 0.006),
    (0.120, 0.032),
    (0.150, 0.078),
    (0.150, 0.140),
    (0.120, 0.200),
    (0.110, 0.248),
    (0.200, 0.262),
    (0.340, 0.282),
    (0.415, 0.328),
    (0.445, 0.420),
    (0.470, 0.560),
    (0.492, 0.730),
    (0.505, 0.875),
    (0.485, 0.955),
    (0.360, 0.960),
    (0.310, 1.000),
]


def _mirror_uv(half_uv: list[tuple[float, float]]) -> np.ndarray:
    """Mirror right-half (u >= 0) points into a closed clockwise polygon."""
    right = list(half_uv)
    left = [(-u, v) for u, v in reversed(half_uv) if abs(u) > 1e-6]
    return np.array(right + left, dtype=np.float32)


SILHOUETTE_UV = _mirror_uv(_HALF_SILHOUETTE_UV)
ENVELOPE_UV = _mirror_uv(_HALF_ENVELOPE_UV)


@dataclass
class SilhouetteGeometry:
    """Pixel-space silhouette guide geometry calibrated for any camera resolution."""
    frame_w: int
    frame_h: int
    cx: float
    top_y: float
    guide_w: float
    guide_h: float
    contour_px: np.ndarray   # (N, 2) float32 visual silhouette outline
    envelope_px: np.ndarray  # (M, 2) float32 outer containment polygon
    crop_box: tuple[int, int, int, int]  # (x0, y0, x1, y1) clean 3:4 portrait capture box


@dataclass
class CaptureEvaluation:
    """Real-time result combining silhouette containment + strict pose validation."""
    is_valid: bool           # True ONLY when completely inside guide AND pose == 'ok'
    status: str              # 'valid' (green) | 'invalid' (red)
    headline: str            # Large primary Vietnamese status banner
    guidance: str            # Clear actionable Vietnamese instruction for the model
    issues: list = field(default_factory=list)
    checks: dict = field(default_factory=dict)  # framing, frontal, upright, arms (each bool)
    offending_parts: set = field(default_factory=set)  # 'head', 'shoulders', 'torso', 'arms', 'hips'
    pose_validation: dict = field(default_factory=dict)
    alignment_score: float = 0.0  # 0..1 progress fraction of 4 checks


def build_silhouette_geometry(frame_shape: tuple[int, ...]) -> SilhouetteGeometry:
    """Compute centered standing-human silhouette polygon and 3:4 portrait crop box."""
    h, w = int(frame_shape[0]), int(frame_shape[1])
    cx = 0.5 * w
    guide_h = 0.88 * h
    guide_w = guide_h * 0.72
    if guide_w > 0.86 * w:
        guide_w = 0.86 * w
        guide_h = guide_w / 0.72
    top_y = max(0.04 * h, 0.5 * (h - guide_h))

    def to_px(uv: np.ndarray) -> np.ndarray:
        pts = np.empty_like(uv, dtype=np.float32)
        pts[:, 0] = cx + uv[:, 0] * guide_w
        pts[:, 1] = top_y + uv[:, 1] * guide_h
        return pts

    contour_px = to_px(SILHOUETTE_UV)
    envelope_px = to_px(ENVELOPE_UV)

    # Clean 3:4 portrait crop centered on silhouette (for landscape webcams like 16:9 / 4:3)
    target_crop_w = int(round(h * 0.75))
    if w > int(round(target_crop_w * 1.06)):
        half_cw = max(target_crop_w // 2, int(round(guide_w * 0.62)))
        half_cw = min(half_cw, w // 2)
        x0 = max(0, int(round(cx)) - half_cw)
        x1 = min(w, x0 + 2 * half_cw)
        crop_box = (x0, 0, x1, h)
    else:
        crop_box = (0, 0, w, h)

    return SilhouetteGeometry(
        frame_w=w,
        frame_h=h,
        cx=cx,
        top_y=top_y,
        guide_w=guide_w,
        guide_h=guide_h,
        contour_px=contour_px,
        envelope_px=envelope_px,
        crop_box=crop_box,
    )


def _point_inside_poly(poly: np.ndarray, x: float, y: float, margin_px: float = 0.0) -> bool:
    dist = cv2.pointPolygonTest(poly.reshape(-1, 1, 2), (float(x), float(y)), True)
    return float(dist) >= -margin_px


def evaluate_live_capture_pose(
    pose_info: dict,
    frame_shape: tuple[int, ...],
    geom: SilhouetteGeometry | None = None,
    strict_studio: bool = False,
) -> CaptureEvaluation:
    """Evaluate whether the live model fits completely inside the silhouette AND meets pose criteria."""
    h, w = int(frame_shape[0]), int(frame_shape[1])
    g = geom or build_silhouette_geometry((h, w))

    checks = {"framing": False, "frontal": False, "upright": False, "arms": False}
    offending: set[str] = set()
    issues: list[str] = []

    people = int(pose_info.get("people", 0))
    if people == 0:
        return CaptureEvaluation(
            is_valid=False,
            status="invalid",
            headline="KHÔNG HỢP LỆ — Chưa thấy người mẫu",
            guidance="Hãy bước vào trước camera và đứng lọt hoàn toàn vào khung phác họa.",
            issues=["Chưa phát hiện người mẫu trong khung hình."],
            checks=checks,
            offending_parts={"head", "shoulders", "torso", "arms"},
            pose_validation={"is_valid": False, "severity": "rejected", "issues": ["Phát hiện 0 người."]},
            alignment_score=0.0,
        )
    if people > 1:
        return CaptureEvaluation(
            is_valid=False,
            status="invalid",
            headline=f"KHÔNG HỢP LỆ — Phát hiện {people} người",
            guidance="Chỉ để đúng 1 người mẫu đứng chính diện trong khung phác họa.",
            issues=[f"Phát hiện {people} người; yêu cầu chỉ đúng 1 người mẫu."],
            checks=checks,
            offending_parts={"head", "shoulders", "torso", "arms"},
            pose_validation={"is_valid": False, "severity": "rejected", "issues": [f"Phát hiện {people} người."]},
            alignment_score=0.0,
        )

    # 1. Run FITQKM's official pose validator first (100% consistent with TryOnController!)
    pose_val = validate_person_input(pose_info, (h, w, 3))
    kps = pose_info.get("keypoints", {})

    req_all = [
        ("nose", "mặt/đầu", "head"),
        ("left_shoulder", "vai trái", "shoulders"),
        ("right_shoulder", "vai phải", "shoulders"),
        ("left_elbow", "khuỷu tay trái", "arms"),
        ("right_elbow", "khuỷu tay phải", "arms"),
        ("left_wrist", "cổ tay trái", "arms"),
        ("right_wrist", "cổ tay phải", "arms"),
        ("left_hip", "hông trái", "hips"),
        ("right_hip", "hông phải", "hips"),
    ]
    missing_vi = []
    for kname, vi_lbl, part in req_all:
        if kps.get(kname, {}).get("conf", 0.0) < 0.35:
            missing_vi.append(vi_lbl)
            offending.add(part)

    if missing_vi:
        msg = f"Không nhìn rõ {', '.join(missing_vi[:3])} — hãy lùi lại để lộ toàn bộ thân trên vào khung."
        return CaptureEvaluation(
            is_valid=False,
            status="invalid",
            headline="KHÔNG HỢP LỆ — Chưa đủ bộ phận trong khung",
            guidance=msg,
            issues=[msg],
            checks=checks,
            offending_parts=offending,
            pose_validation=pose_val.to_dict(),
            alignment_score=0.0,
        )

    ls, rs = kps["left_shoulder"], kps["right_shoulder"]
    le, re = kps["left_elbow"], kps["right_elbow"]
    lw, rw = kps["left_wrist"], kps["right_wrist"]
    lh, rh = kps["left_hip"], kps["right_hip"]
    nose = kps["nose"]

    sh_w = float(np.hypot(ls["x"] - rs["x"], ls["y"] - rs["y"]))
    sh_mid_x = 0.5 * (ls["x"] + rs["x"])
    sh_mid_y = 0.5 * (ls["y"] + rs["y"])
    hp_mid_y = 0.5 * (lh["y"] + rh["y"])

    # 2. Spatial Silhouette Containment & Framing Checks ("lọt hoàn toàn vào khung hình")
    framing_issues: list[str] = []
    margin_px = max(6.0, 0.03 * g.guide_w)

    if sh_w < 0.34 * g.guide_w:
        framing_issues.append("Đứng hơi xa — hãy tiến lại gần camera hơn để lọt vừa khung phác họa.")
        offending.update({"shoulders", "torso"})
    elif sh_w > 0.74 * g.guide_w:
        framing_issues.append("Đứng quá gần — hãy lùi ra xa camera để lọt hoàn toàn vào khung phác họa.")
        offending.update({"shoulders", "torso"})

    x_offset = sh_mid_x - g.cx
    if x_offset < -0.11 * g.guide_w:
        framing_issues.append("Đang lệch trái — hãy dịch người sang phải vào giữa khung phác họa.")
        offending.add("torso")
    elif x_offset > 0.11 * g.guide_w:
        framing_issues.append("Đang lệch phải — hãy dịch người sang trái vào giữa khung phác họa.")
        offending.add("torso")

    # Crown of head sits ~0.35 * shoulder_width above nose (matches body.py face ellipse ry=0.32*sh_w)
    head_top_est = nose["y"] - 0.35 * sh_w
    if head_top_est < max(2.0, g.top_y - 0.05 * g.guide_h) or nose["y"] < g.top_y + 0.04 * g.guide_h:
        framing_issues.append("Đỉnh đầu sát hoặc vượt mép trên — hãy lùi lại hoặc chỉnh camera cao hơn.")
        offending.add("head")
    elif nose["y"] > g.top_y + 0.25 * g.guide_h:
        framing_issues.append("Đầu thấp hơn khung phác họa — hãy đứng thẳng hoặc hạ nhẹ góc camera.")
        offending.add("head")
    elif abs(nose["x"] - g.cx) > 0.15 * g.guide_w:
        framing_issues.append("Đưa đầu vào đúng vùng đầu của khung phác họa.")
        offending.add("head")

    if sh_mid_y < g.top_y + 0.20 * g.guide_h or sh_mid_y > g.top_y + 0.44 * g.guide_h:
        framing_issues.append("Căn hai vai khớp vào vùng vai của khung phác họa.")
        offending.add("shoulders")
    if max(lh["y"], rh["y"]) > min(h - 4.0, g.top_y + 0.96 * g.guide_h) or hp_mid_y < g.top_y + 0.54 * g.guide_h:
        framing_issues.append("Căn phần hông lọt gọn bên trong khung phác họa (không bị cắt mép dưới).")
        offending.add("hips")

    out_parts = []
    for kname, part in [
        ("nose", "head"),
        ("left_shoulder", "shoulders"),
        ("right_shoulder", "shoulders"),
        ("left_elbow", "arms"),
        ("right_elbow", "arms"),
        ("left_wrist", "arms"),
        ("right_wrist", "arms"),
        ("left_hip", "hips"),
        ("right_hip", "hips"),
    ]:
        pt = kps[kname]
        if not _point_inside_poly(g.envelope_px, pt["x"], pt["y"], margin_px=margin_px):
            out_parts.append(part)
            offending.add(part)
    if out_parts:
        if "arms" in out_parts:
            framing_issues.append("Hai cánh tay vượt ra ngoài khung — hãy thu tay gọn vào trong khung phác họa.")
        else:
            framing_issues.append("Cơ thể chưa lọt hoàn toàn vào trong khung phác họa.")

    checks["framing"] = (len(framing_issues) == 0)

    # 3. Pose Condition Checks (synced with `validate_person_input` + optional studio-strict mode)
    m = pose_val.metrics
    sh_tilt = float(m.get("shoulder_tilt_deg", 0.0))
    spine_lean = float(m.get("spine_lean_deg", 0.0))
    sh_torso = float(m.get("shoulder_torso_ratio", 1.0))
    nose_yaw = float(m.get("nose_yaw_frac", 0.0))
    face_sym = m.get("face_symmetry_err")
    min_elbow = float(m.get("min_elbow_deg", 180.0))
    min_wh_gap = float(m.get("min_wrist_hip_gap", 0.3))

    max_sh_tilt = 5.5 if strict_studio else 7.5
    max_spine = 5.0 if strict_studio else 6.5
    min_sh_torso = 0.50 if strict_studio else 0.44
    max_yaw = 0.11 if strict_studio else 0.14
    max_fsym = 0.18 if strict_studio else 0.24
    req_elbow = 158.0 if strict_studio else 145.0
    req_wh_gap = 0.20 if strict_studio else 0.12

    upright_issues: list[str] = []
    if sh_tilt > max_sh_tilt:
        upright_issues.append(f"Vai đang nghiêng ({sh_tilt:.1f}°) — hãy giữ hai vai ngang bằng (≤ {max_sh_tilt:.1f}°).")
        offending.add("shoulders")
    if spine_lean > max_spine:
        upright_issues.append(f"Thân người đang nghiêng ({spine_lean:.1f}°) — hãy đứng thẳng trục.")
        offending.add("torso")
    checks["upright"] = (len(upright_issues) == 0)

    frontal_issues: list[str] = []
    if ls["x"] <= rs["x"]:
        frontal_issues.append("Người mẫu đang quay lưng hoặc xoay ngang — hãy đứng quay mặt chính diện camera.")
        offending.update({"head", "shoulders", "torso"})
    elif sh_torso < min_sh_torso:
        frontal_issues.append("Thân đang xoay nghiêng — hãy xoay vai đối diện thẳng với camera.")
        offending.add("shoulders")
    if nose_yaw > max_yaw or (face_sym is not None and face_sym > max_fsym):
        frontal_issues.append("Khuôn mặt đang xoay lệch — hãy nhìn thẳng chính diện vào ống kính.")
        offending.add("head")
    checks["frontal"] = (len(frontal_issues) == 0)

    arm_issues: list[str] = []
    if (ls["x"] - rs["x"]) * (lw["x"] - rw["x"]) <= 0:
        arm_issues.append("Hai tay đang khoanh hoặc bắt chéo — hãy buông hai tay xuôi hai bên thân.")
        offending.add("arms")
    elif not (ls["y"] < le["y"] < lw["y"]) or not (rs["y"] < re["y"] < rw["y"]):
        arm_issues.append("Tay đang giơ lên hoặc gập ngược — hãy buông thẳng hai tay xuống dưới.")
        offending.add("arms")
    elif min_elbow < req_elbow:
        arm_issues.append(f"Khuỷu tay đang gập ({min_elbow:.0f}°) — hãy duỗi thẳng tự nhiên hai cánh tay.")
        offending.add("arms")
    if min_wh_gap < req_wh_gap:
        arm_issues.append("Tay áp sát hông hoặc đút túi — hãy tách nhẹ hai tay khỏi hông theo khung phác họa.")
        offending.add("arms")
    checks["arms"] = (len(arm_issues) == 0)

    issues.extend(framing_issues)
    issues.extend(frontal_issues)
    issues.extend(upright_issues)
    issues.extend(arm_issues)
    if not issues and pose_val.severity != "ok":
        issues.extend(pose_val.issues)

    passed_count = sum(1 for v in checks.values() if v)
    alignment_score = passed_count / 4.0

    is_valid = (len(issues) == 0) and pose_val.is_valid and (pose_val.severity == "ok")
    if is_valid:
        return CaptureEvaluation(
            is_valid=True,
            status="valid",
            headline="TƯ THẾ HỢP LỆ",
            guidance="Người mẫu đã lọt hoàn toàn vào khung và đạt đủ điều kiện tư thế.",
            issues=[],
            checks=checks,
            offending_parts=set(),
            pose_validation=pose_val.to_dict(),
            alignment_score=1.0,
        )

    return CaptureEvaluation(
        is_valid=False,
        status="invalid",
        headline="KHÔNG HỢP LỆ — Hãy điều chỉnh tư thế",
        guidance=issues[0] if issues else "Hãy đứng thẳng chính diện và lọt hoàn toàn vào khung phác họa.",
        issues=issues,
        checks=checks,
        offending_parts=offending,
        pose_validation=pose_val.to_dict(),
        alignment_score=round(alignment_score, 3),
    )


def crop_clean_capture(rgb_or_bgr: np.ndarray, geom: SilhouetteGeometry, crop_portrait: bool = True) -> np.ndarray:
    """Crop the clean captured frame to the centered 3:4 portrait box around the silhouette."""
    if not crop_portrait:
        return rgb_or_bgr.copy()
    x0, y0, x1, y1 = geom.crop_box
    return np.ascontiguousarray(rgb_or_bgr[y0:y1, x0:x1]).copy()

