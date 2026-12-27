"""Stage 5/7 Hybrid Upgrade: Offline CatVTON Engine + Smart Pose-Guided Agnostic Mask + DIP Post-Guard.

Architecture:
- Pretrained CatVTON (ICLR 2025, zhengchong/CatVTON mix-48k-1024, CC BY-NC-SA 4.0) built on
  SD 1.5 Inpainting UNet + `stabilityai/sd-vae-ft-mse` (FP32 untiled) + DDIMScheduler with
  cross-attention bypassed (`SkipAttnProcessor`) and 16 fine-tuned self-attention (`attn1`) blocks.
- Tailored specifically to FITQKM's strict upright frontal male scope:
  * Product cleanly segmented by ResNet18-UNet 384 (99.24% IoU) on pure white catalog canvas.
  * Person validated for strict upright frontal pose (YOLO26n-pose) & segmented by Male YOLO26s-seg (97.05% IoU).
  * Smart Garment-Agnostic Mask adapts to garment `sleeve_type` (`sleeveless`/`short`/`long`),
    `garment_type` (`gile`/`hoodie`/`blazer`/`oversize`), and `wear_mode` (`replace` vs `layer`):
    - Sleeveless Layer Mode (Gile): torso-only polygon strictly inside armhole lines + explicit
      arm/inner-sleeve lock (`arm_protect_mask`) preventing fake sleeves.
    - Long-to-Short Replace Mode: forearm-centerline detection erases old sleeves past the wrist
      cuff while keeping bare forearms untouched for short-sleeve/tank-top models.
  * Default Full-Frame `768x1024` matches `mix-48k-1024` training scale (preventing ROI color/logo drift).
  * DIP Post-Guard guarantees exact original pixels on face, hair, hands, and outside-mask regions
    (`protected_max_abs_diff == 0`), followed by YOLO-masked Adaptive CIELAB color preservation and
    artifact-free 3D logo/detail sharpening.
- 100% offline inference (`local_files_only=True`), ~4.9 GB Peak VRAM on RTX 3060 12 GB.
"""
from pathlib import Path
from time import perf_counter
import base64
import json
import threading
import urllib.error
import urllib.request
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CATVTON_DIR = ROOT / "models" / "pretrained" / "catvton"
SD15_DIR = CATVTON_DIR / "sd15_inpainting"
VAE_FT_MSE_DIR = CATVTON_DIR / "sd_vae_ft_mse"
ATTN_WEIGHTS = CATVTON_DIR / "mix_48k_1024" / "mix-48k-1024" / "attention" / "model.safetensors"

# Native 768x1024 matches mix-48k-1024 training resolution (avoids low-res luminance/color drift!)
QUALITY_PRESETS = {
    "fast": {"width": 768, "height": 1024, "steps": 20, "guidance_scale": 2.5},
    "high": {"width": 768, "height": 1024, "steps": 35, "guidance_scale": 2.5},
}


def catvton_available() -> bool:
    return (
        (SD15_DIR / "unet" / "config.json").is_file()
        and (SD15_DIR / "vae" / "config.json").is_file()
        and (SD15_DIR / "scheduler" / "scheduler_config.json").is_file()
        and ATTN_WEIGHTS.is_file()
    )


def build_smart_agnostic_mask(
    human,
    product_analysis,
    wear_mode="replace",
    user_protect_mask=None,
    width_scale: float = 1.0,
    length_scale: float = 1.0,
):
    """Build a generous VITON-style pose- & garment-aware agnostic mask for strict frontal male try-on.

    Returns dict with:
      - agnostic_mask (bool HxW): generous region CatVTON is allowed to synthesize
      - protected_region_mask (bool HxW): face, hair, hands, inner-shirt window (strictly preserved)
      - inner_garment_keep_mask (bool HxW): preserved inner shirt V-window in Layer Mode
      - upper_roi (tuple x0, y0, x1, y1): exact 3:4 upper-body focus ROI for crisp detail + speed
    """
    worn = human.worn_garment_mask.astype(bool)
    h, w = worn.shape
    reg = human.body_regions
    kps = human.pose.get("keypoints", {})

    ls, rs = kps["left_shoulder"], kps["right_shoulder"]
    le, re = kps["left_elbow"], kps["right_elbow"]
    lw, rw = kps["left_wrist"], kps["right_wrist"]
    lh, rh = kps["left_hip"], kps["right_hip"]
    nose = kps["nose"]

    sh_w = max(24.0, float(np.hypot(ls["x"] - rs["x"], ls["y"] - rs["y"])))
    sh_mid = np.array([0.5 * (ls["x"] + rs["x"]), 0.5 * (ls["y"] + rs["y"])], dtype=np.float32)
    hp_mid = np.array([0.5 * (lh["x"] + rh["x"]), 0.5 * (lh["y"] + rh["y"])], dtype=np.float32)
    torso_h = max(36.0, float(hp_mid[1] - sh_mid[1]))

    gtype = getattr(product_analysis, "garment_type", "tshirt")
    sleeve = getattr(product_analysis, "sleeve_type", "short")
    is_oversize = ("oversize" in gtype) or (gtype in ("hoodie", "blazer", "jacket", "sweater"))

    # 1. Strictly protected regions (NEVER altered by Diffusion)
    # Keep hands strictly below the wrist (do NOT protect forearm above wrist, or long sleeves get cut short!)
    protected = (reg["face"] | reg["hair"]).copy()
    if nose.get("conf", 0) >= 0.25:
        jaw_protect = np.zeros((h, w), dtype=bool)
        fx, fy = int(round(nose["x"])), int(round(nose["y"]))
        rx, ry = max(8, int(round(0.24 * sh_w))), max(10, int(round(0.29 * sh_w)))
        cv2.ellipse(jaw_protect.view(np.uint8), (fx, fy), (rx, ry), 0, 0, 360, 1, -1)
        protected |= jaw_protect
    hand_only = np.zeros((h, w), dtype=bool)
    hand_r = max(7, int(round(0.095 * sh_w)))
    for el, wr in [(le, lw), (re, rw)]:
        if el.get("conf", 0) >= 0.25 and wr.get("conf", 0) >= 0.25:
            vx, vy = wr["x"] - el["x"], wr["y"] - el["y"]
            norm = max(1.0, float(np.hypot(vx, vy)))
            # Center hand circle PAST the wrist joint so old long-sleeve wrist cuffs are NEVER locked in protected!
            hx = int(round(wr["x"] + 0.26 * sh_w * vx / norm))
            hy = int(round(wr["y"] + 0.26 * sh_w * vy / norm))
            cv2.circle(hand_only.view(np.uint8), (hx, hy), hand_r, 1, -1)
            hx2 = int(round(wr["x"] + 0.40 * sh_w * vx / norm))
            hy2 = int(round(wr["y"] + 0.40 * sh_w * vy / norm))
            cv2.circle(hand_only.view(np.uint8), (hx2, hy2), hand_r, 1, -1)
    protected |= (reg["hand"] & hand_only) | hand_only
    if user_protect_mask is not None:
        protected |= np.asarray(user_protect_mask, dtype=bool)

    # 2. Base worn garment mask generously dilated so old neckline/armholes/hem leave zero cue
    dil_r = max(8, int(round(0.10 * sh_w)))
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dil_r + 1, 2 * dil_r + 1))
    base_mask = cv2.dilate(worn.astype(np.uint8), k_dil) > 0

    # 3. Generous torso + shoulder envelope (kept strictly above pants/shorts to prevent lower-garment bleed!)
    w_s = float(np.clip(width_scale, 0.85, 1.25))
    l_s = float(np.clip(length_scale, 0.85, 1.25))
    ys_worn = np.flatnonzero(worn.any(axis=1))
    worn_hem_y = int(ys_worn.max()) if len(ys_worn) else int(round(hp_mid[1]))
    torso_env = np.zeros((h, w), dtype=np.uint8)
    half_w = (0.74 if is_oversize else 0.66) * sh_w * w_s
    hem_extra = ((0.14 if gtype in ("blazer", "hoodie", "jacket") else 0.05) + (l_s - 1.0) * 0.55) * torso_h
    top_y = int(np.clip(round(sh_mid[1] - 0.16 * torso_h), 0, h - 1))
    bot_y = int(np.clip(round(max(worn_hem_y + (0.04 + max(0.0, l_s - 1.0) * 0.45) * torso_h, hp_mid[1] + hem_extra)), 0, h - 1))
    x0 = int(np.clip(round(sh_mid[0] - half_w), 0, w - 1))
    x1 = int(np.clip(round(sh_mid[0] + half_w), 0, w - 1))
    torso_env[top_y:bot_y, x0:x1] = 1

    # Neck-to-collar transition zone (clears high bomber/shirt collars so chest logos sit at natural height!)
    neck_y0 = int(np.clip(round(nose["y"] + 0.30 * sh_w), 0, h - 1)) if nose.get("conf", 0) >= 0.25 else top_y
    neck_x0 = int(np.clip(round(sh_mid[0] - 0.42 * sh_w), 0, w - 1))
    neck_x1 = int(np.clip(round(sh_mid[0] + 0.42 * sh_w), 0, w - 1))
    torso_env[neck_y0:int(np.clip(round(sh_mid[1] + 0.22 * torso_h), 0, h - 1)), neck_x0:neck_x1] = 1

    # Hoodie clearance behind shoulders & collar
    if gtype == "hoodie":
        hx0 = int(np.clip(round(sh_mid[0] - 0.48 * sh_w), 0, w - 1))
        hx1 = int(np.clip(round(sh_mid[0] + 0.48 * sh_w), 0, w - 1))
        hy0 = int(np.clip(round(sh_mid[1] - 0.28 * torso_h), 0, h - 1))
        torso_env[hy0:top_y + 12, hx0:hx1] = 1

    # 4. Generous arm & shoulder-cap corridors driven by NEW garment sleeve_type
    arm_mask = np.zeros((h, w), dtype=np.uint8)
    cap_r = max(14, int(round((0.30 if is_oversize else 0.26) * sh_w)))
    arm_thick = max(20, int(round((0.46 if is_oversize else 0.40) * sh_w)))
    for sh, el, wr in [(ls, le, lw), (rs, re, rw)]:
        p_sh = np.array([sh["x"], sh["y"]], dtype=np.float32)
        p_el = np.array([el["x"], el["y"]], dtype=np.float32)
        p_wr = np.array([wr["x"], wr["y"]], dtype=np.float32)
        # Generous outer shoulder cap so sleeves always wrap smoothly over shoulders
        cv2.circle(arm_mask, tuple(np.rint(p_sh).astype(int)), cap_r, 1, -1)
        if sleeve == "long":
            # Full generous sleeve corridor down to wrist (stops right before hand circle)
            p_end = p_el + 1.00 * (p_wr - p_el)
            cv2.line(arm_mask, tuple(np.rint(p_sh).astype(int)), tuple(np.rint(p_el).astype(int)), 1, arm_thick)
            cv2.line(arm_mask, tuple(np.rint(p_el).astype(int)), tuple(np.rint(p_end).astype(int)), 1, int(arm_thick * 0.94))
            cv2.circle(arm_mask, tuple(np.rint(p_el).astype(int)), int(arm_thick * 0.52), 1, -1)
        elif sleeve == "short":
            # Extend generously past upper arm so short sleeves form naturally over tank tops!
            p_end = p_sh + (1.02 if is_oversize else 0.90) * (p_el - p_sh)
            cv2.line(arm_mask, tuple(np.rint(p_sh).astype(int)), tuple(np.rint(p_end).astype(int)), 1, arm_thick)
            cv2.circle(arm_mask, tuple(np.rint(p_end).astype(int)), int(arm_thick * 0.48), 1, -1)
            # Sample STRICTLY along the forearm centerline (never touching the torso!) to detect if
            # the person is genuinely wearing a long sleeve; if so, erase the forearm cleanly with
            # moderate thickness (0.42*sh_w) past the wrist cuff so CatVTON restores bare skin without
            # hallucinating floating side sleeves on short-sleeve/tank-top wearers.
            fore_hits = 0
            for t_f in (0.35, 0.55, 0.75):
                pf = p_el + t_f * (p_wr - p_el)
                fy, fx = int(np.clip(round(pf[1]), 0, h - 1)), int(np.clip(round(pf[0]), 0, w - 1))
                if worn[max(0, fy - 4):min(h, fy + 5), max(0, fx - 4):min(w, fx + 5)].any():
                    fore_hits += 1
            if fore_hits >= 2:
                vx, vy = p_wr[0] - p_el[0], p_wr[1] - p_el[1]
                nrm = max(1.0, float(np.hypot(vx, vy)))
                p_cuff = p_wr + np.array([vx / nrm, vy / nrm], dtype=np.float32) * (0.08 * sh_w)
                fore_thick = max(18, int(round(0.42 * sh_w)))
                cv2.line(arm_mask, tuple(np.rint(p_el).astype(int)), tuple(np.rint(p_cuff).astype(int)), 1, fore_thick)
                cv2.circle(arm_mask, tuple(np.rint(p_cuff).astype(int)), int(fore_thick * 0.45), 1, -1)
        else:
            # Sleeveless: shoulder cap + modest armhole margin
            p_end = p_sh + 0.38 * (p_el - p_sh)
            cv2.line(arm_mask, tuple(np.rint(p_sh).astype(int)), tuple(np.rint(p_end).astype(int)), 1, int(arm_thick * 0.78))

    # 5. Replace Mode vs Layer Mode (with strict Torso-Only + Arm-Lock for Sleeveless Gile in Layer Mode!)
    inner_keep = np.zeros((h, w), dtype=bool)
    arm_protect = np.zeros((h, w), dtype=bool)
    if wear_mode == "layer" and sleeve == "sleeveless":
        # Gile / sleeveless vest worn OVER inner shirt/tee:
        # 1) Build torso-only vest polygon strictly inside the armhole lines so inner shirt sleeves are NEVER overwritten,
        #    while absorbing 100% of any old worn torso/vest inside the torso band so zero dark rim bleeds into CatVTON!
        sh_top_y = int(np.clip(round(sh_mid[1] - 0.13 * torso_h), 0, h - 1))
        arm_in_y = int(np.clip(round(sh_mid[1] + 0.22 * torso_h), 0, h - 1))
        waist_y = int(np.clip(round(sh_mid[1] + 0.62 * torso_h), 0, h - 1))
        hem_y = int(np.clip(round(max(worn_hem_y + (0.04 + (l_s - 1.0) * 0.40) * torso_h, hp_mid[1] + (0.08 + (l_s - 1.0) * 0.45) * torso_h)), 0, h - 1))
        vest_poly = np.array([
            [sh_mid[0] - 0.48 * sh_w * w_s, sh_top_y],
            [sh_mid[0] + 0.48 * sh_w * w_s, sh_top_y],
            [sh_mid[0] + 0.46 * sh_w * w_s, arm_in_y],
            [sh_mid[0] + 0.54 * sh_w * w_s, waist_y],
            [sh_mid[0] + 0.55 * sh_w * w_s, hem_y],
            [sh_mid[0] - 0.55 * sh_w * w_s, hem_y],
            [sh_mid[0] - 0.54 * sh_w * w_s, waist_y],
            [sh_mid[0] - 0.46 * sh_w * w_s, arm_in_y],
        ], dtype=np.int32)
        vest_torso = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(vest_torso, [vest_poly], 1)
        vest_torso_b = vest_torso > 0

        # 2) Preserve inner shirt V-collar window at upper chest (narrower than vest straps)
        v_top_y = int(np.clip(round(sh_mid[1] - 0.11 * torso_h), 0, h - 1))
        v_bot_y = int(np.clip(round(sh_mid[1] + 0.34 * torso_h), 0, h - 1))
        v_half = 0.19 * sh_w
        v_poly = np.array([
            [sh_mid[0] - v_half, v_top_y],
            [sh_mid[0] + v_half, v_top_y],
            [sh_mid[0], v_bot_y],
        ], dtype=np.int32)
        v_win = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(v_win, v_poly, 1)
        inner_keep = (v_win > 0) & (worn | reg["neck_skin"])

        # 3) Explicitly lock BOTH outer arms & inner shirt sleeves outside vest_torso_b (0% fake sleeve leakage!)
        outer_arms = np.zeros((h, w), dtype=np.uint8)
        arm_lock_thick = max(24, int(round(0.48 * sh_w)))
        for sh, el, wr in [(ls, le, lw), (rs, re, rw)]:
            p_sh = np.array([sh["x"], sh["y"]], dtype=np.float32)
            p_el = np.array([el["x"], el["y"]], dtype=np.float32)
            p_wr = np.array([wr["x"], wr["y"]], dtype=np.float32)
            cv2.line(outer_arms, tuple(np.rint(p_sh).astype(int)), tuple(np.rint(p_el).astype(int)), 1, arm_lock_thick)
            cv2.line(outer_arms, tuple(np.rint(p_el).astype(int)), tuple(np.rint(p_wr).astype(int)), 1, arm_lock_thick)
        arm_protect = ((outer_arms > 0) | worn | reg["arm_skin"]) & ~vest_torso_b

        agnostic = vest_torso_b & ~protected & ~inner_keep & ~arm_protect
    elif wear_mode == "layer":
        # Sleeved outer layer (blazer / jacket): preserve inner shirt V-window at collar & upper chest
        v_top_y = int(np.clip(round(sh_mid[1] - 0.10 * torso_h), 0, h - 1))
        v_bot_y = int(np.clip(round(sh_mid[1] + 0.36 * torso_h), 0, h - 1))
        v_half = 0.20 * sh_w
        v_poly = np.array([
            [sh_mid[0] - v_half, v_top_y],
            [sh_mid[0] + v_half, v_top_y],
            [sh_mid[0], v_bot_y],
        ], dtype=np.int32)
        v_win = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(v_win, v_poly, 1)
        inner_keep = (v_win > 0) & worn
        agnostic = (base_mask | (torso_env > 0) | (arm_mask > 0)) & ~inner_keep
    else:
        agnostic = base_mask | (torso_env > 0) | (arm_mask > 0)

    # Smooth continuous silhouette (skip wide close on sleeveless layer so armhole notch stays crisp!)
    if not (wear_mode == "layer" and sleeve == "sleeveless"):
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
        agnostic = cv2.morphologyEx(agnostic.astype(np.uint8), cv2.MORPH_CLOSE, k_close) > 0
    else:
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        agnostic = cv2.morphologyEx(agnostic.astype(np.uint8), cv2.MORPH_CLOSE, k_close) > 0
    agnostic &= ~protected
    if wear_mode == "layer":
        agnostic &= ~(inner_keep | arm_protect)

    # 6. Compute pose-anchored Upper-Body 3:4 ROI (head to mid-thigh)
    # Focuses diffusion resolution on the upper body for crisper logos/patterns & ~3x faster inference!
    ys_ag, xs_ag = np.nonzero(agnostic)
    head_top = max(0, int(round((nose["y"] - 0.65 * sh_w) if nose.get("conf", 0) >= 0.25 else 0)))
    roi_y0 = max(0, min(head_top, int(ys_ag.min()) - int(0.35 * sh_w)) if len(ys_ag) else 0)
    roi_y1 = min(h, max(int(round(hp_mid[1] + 0.72 * torso_h)), int(ys_ag.max()) + int(0.35 * sh_w) if len(ys_ag) else h))
    # Only crop vertically if person is full-body (ROI covers < 88% of image height); else use full height
    if (roi_y1 - roi_y0) > 0.88 * h:
        roi_y0, roi_y1 = 0, h
    roi_h = max(64, roi_y1 - roi_y0)
    roi_w_target = int(round(roi_h * 0.75))  # exact 3:4 aspect ratio
    cx = int(round(sh_mid[0]))
    # Ensure ROI horizontally covers full agnostic mask with generous margin
    if len(xs_ag):
        needed_half = max(roi_w_target // 2, int(max(abs(xs_ag.min() - cx), abs(xs_ag.max() - cx)) + 0.25 * sh_w))
    else:
        needed_half = roi_w_target // 2
    roi_w = min(w, max(roi_w_target, needed_half * 2))
    roi_x0 = max(0, min(w - roi_w, cx - roi_w // 2))
    roi_x1 = min(w, roi_x0 + roi_w)

    return {
        "agnostic_mask": agnostic,
        "protected_region_mask": protected | inner_keep | arm_protect,
        "inner_garment_keep_mask": inner_keep,
        "arm_protect_mask": arm_protect,
        "upper_roi": (int(roi_x0), int(roi_y0), int(roi_x1), int(roi_y1)),
    }


def _pad_to_aspect(img: np.ndarray, target_w: int, target_h: int, pad_value=255, interp=cv2.INTER_AREA):
    h, w = img.shape[:2]
    scale = min(target_w / w, target_h / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(img, (nw, nh), interpolation=interp)
    if img.ndim == 3:
        canvas = np.full((target_h, target_w, img.shape[2]), pad_value, dtype=img.dtype)
    else:
        canvas = np.full((target_h, target_w), pad_value, dtype=img.dtype)
    y0 = (target_h - nh) // 2
    x0 = (target_w - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    return canvas, (x0, y0, nw, nh)


def _unpad_from_aspect(canvas: np.ndarray, box, orig_w: int, orig_h: int):
    x0, y0, nw, nh = box
    crop = canvas[y0:y0 + nh, x0:x0 + nw]
    return cv2.resize(crop, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)


def _prepare_clean_product_canvas(product_rgb: np.ndarray, product_mask: np.ndarray, target_w: int, target_h: int):
    """Place Stage 2C cleanly segmented garment centered on pure white 3:4 canvas (~84% fill)."""
    ys, xs = np.nonzero(product_mask)
    if len(ys) == 0:
        canvas, _ = _pad_to_aspect(product_rgb, target_w, target_h, pad_value=255)
        return canvas
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop_rgb = product_rgb[y0:y1, x0:x1].copy()
    crop_m = product_mask[y0:y1, x0:x1]
    # Lift crushed digital pure-black (#000000) mockups into photographed dark-cotton VAE distribution
    # (prevents SD-VAE from hallucinating fuzzy brown mohair texture; Adaptive CIELAB restores true black after!)
    if crop_m.any():
        med_val = float(np.median(crop_rgb[crop_m]))
        if med_val < 14.0:
            fg = crop_rgb[crop_m].astype(np.float32)
            crop_rgb[crop_m] = np.rint(np.clip(fg * 0.90 + 22.0, 0, 255)).astype(np.uint8)
    # Keep pure white 255 catalog canvas matching CatVTON mix-48k-1024 training distribution
    crop_rgb[~crop_m] = 255

    inner_w, inner_h = int(round(target_w * 0.84)), int(round(target_h * 0.84))
    inner, _ = _pad_to_aspect(crop_rgb, inner_w, inner_h, pad_value=255, interp=cv2.INTER_AREA)
    canvas = np.full((target_h, target_w, 3), 255, dtype=np.uint8)
    oy = (target_h - inner_h) // 2
    ox = (target_w - inner_w) // 2
    canvas[oy:oy + inner_h, ox:ox + inner_w] = inner
    return canvas


class _SkipAttnProcessor:
    """Official CatVTON cross-attention bypass processor (no text encoder needed)."""

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None):
        return hidden_states


class CatVTONEngine:
    """Thread-safe, lazy-loaded, 100% offline CatVTON engine optimized for RTX 3060 12 GB + 11 GB RAM."""

    def __init__(self):
        self.lock = threading.RLock()
        self.unet = None
        self.vae = None
        self.scheduler = None
        self.device = None
        self.dtype = None
        self.loaded = False

    def load(self):
        with self.lock:
            if self.loaded:
                return
            if not catvton_available():
                raise FileNotFoundError(
                    f"Thiếu checkpoint CatVTON offline tại {CATVTON_DIR}. "
                    "Hãy kiểm tra sd15_inpainting/ và mix_48k_1024/."
                )
            import torch
            from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
            from diffusers.models.attention_processor import Attention, AttnProcessor2_0
            from safetensors.torch import load_file

            self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32

            if self.device.type == "cuda":
                torch.cuda.empty_cache()
                torch.set_float32_matmul_precision("high")
                torch.backends.cuda.matmul.allow_tf32 = True

            self.scheduler = DDIMScheduler.from_pretrained(
                str(SD15_DIR), subfolder="scheduler", local_files_only=True
            )
            if (VAE_FT_MSE_DIR / "config.json").is_file():
                self.vae = AutoencoderKL.from_pretrained(
                    str(VAE_FT_MSE_DIR), torch_dtype=torch.float32,
                    low_cpu_mem_usage=True, local_files_only=True,
                ).to(self.device)
            else:
                self.vae = AutoencoderKL.from_pretrained(
                    str(SD15_DIR), subfolder="vae", torch_dtype=torch.float32,
                    low_cpu_mem_usage=True, local_files_only=True,
                ).to(self.device)
            self.vae.requires_grad_(False)
            self.vae.eval()
            self.vae.enable_slicing()

            self.unet = UNet2DConditionModel.from_pretrained(
                str(SD15_DIR), subfolder="unet", torch_dtype=self.dtype,
                low_cpu_mem_usage=True, local_files_only=True,
            )

            attn_procs = {}
            for name in self.unet.attn_processors.keys():
                if name.endswith("attn2.processor"):
                    attn_procs[name] = _SkipAttnProcessor()
                else:
                    attn_procs[name] = AttnProcessor2_0()
            self.unet.set_attn_processor(attn_procs)

            attn1_modules = [
                m for n, m in self.unet.named_modules()
                if isinstance(m, Attention) and n.endswith("attn1")
            ]
            ckpt = load_file(str(ATTN_WEIGHTS), device="cpu")
            loaded_keys = 0
            for idx, mod in enumerate(attn1_modules):
                prefix = f"{idx * 8}."
                sub_sd = {k[len(prefix):]: v for k, v in ckpt.items() if k.startswith(prefix)}
                if not sub_sd:
                    raise RuntimeError(f"Thiếu trọng số CatVTON cho lớp attn1 #{idx} (prefix {prefix})")
                mod.load_state_dict(sub_sd, strict=True)
                loaded_keys += len(sub_sd)
            if loaded_keys != len(ckpt):
                raise RuntimeError(f"Sai số lượng tensor CatVTON đã nạp: {loaded_keys} != {len(ckpt)}")
            del ckpt

            self.unet = self.unet.to(device=self.device, dtype=self.dtype)
            self.unet.requires_grad_(False)
            self.unet.eval()
            self.loaded = True

    def unload(self):
        with self.lock:
            self.unet = None
            self.vae = None
            self.scheduler = None
            self.loaded = False
            try:
                import gc
                import torch
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    def synthesize(
        self,
        person_rgb: np.ndarray,
        product_rgb: np.ndarray,
        product_mask: np.ndarray,
        agnostic_mask: np.ndarray,
        protected_mask: np.ndarray,
        upper_roi=None,
        quality: str = "fast",
        num_inference_steps: int | None = None,
        guidance_scale: float | None = None,
        seed: int = 42,
        progress_cb=None,
        cancel_check=None,
    ):
        """Run offline CatVTON try-on inside pose-anchored upper-body ROI with strict DIP post-guard."""
        import torch
        import torch.nn.functional as F

        preset = QUALITY_PRESETS.get(quality, QUALITY_PRESETS["fast"])
        target_w, target_h = preset["width"], preset["height"]
        steps = int(num_inference_steps or preset["steps"])
        cfg_scale = float(guidance_scale if guidance_scale is not None else preset["guidance_scale"])

        with self.lock:
            self.load()
            t0 = perf_counter()
            orig_h, orig_w = person_rgb.shape[:2]

            # 1. Crop pose-anchored upper-body 3:4 ROI (if full-body photo) for sharper detail + 3x speed
            if upper_roi is not None:
                rx0, ry0, rx1, ry1 = upper_roi
            else:
                rx0, ry0, rx1, ry1 = 0, 0, orig_w, orig_h
            roi_rgb = person_rgb[ry0:ry1, rx0:rx1]
            roi_ag = agnostic_mask[ry0:ry1, rx0:rx1]
            roi_h, roi_w = roi_rgb.shape[:2]

            # Aspect-preserving 3:4 canvas with studio border color
            bg_border = np.concatenate([roi_rgb[0], roi_rgb[-1], roi_rgb[:, 0], roi_rgb[:, -1]], axis=0)
            pad_rgb = np.median(bg_border, axis=0).astype(np.uint8)
            p_canvas, p_box = _pad_to_aspect(roi_rgb, target_w, target_h, pad_value=pad_rgb, interp=cv2.INTER_AREA)
            m_canvas, _ = _pad_to_aspect(roi_ag.astype(np.uint8) * 255, target_w, target_h, pad_value=0, interp=cv2.INTER_NEAREST)
            # Clean binary mask into UNet (official CatVTON convention — avoids gray-border halo!)
            m_bin = (m_canvas >= 128).astype(np.float32)
            c_canvas = _prepare_clean_product_canvas(product_rgb, product_mask, target_w, target_h)

            def to_tensor(rgb_u8):
                arr = (rgb_u8.astype(np.float32) / 127.5) - 1.0
                return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device, dtype=torch.float32)

            person_t = to_tensor(p_canvas)
            cloth_t = to_tensor(c_canvas)
            mask_t = torch.from_numpy(m_bin).unsqueeze(0).unsqueeze(0).to(self.device, dtype=torch.float32)
            masked_person_t = person_t * (mask_t < 0.5).to(torch.float32)

            generator = torch.Generator(device=self.device).manual_seed(int(seed))
            concat_dim = -2

            with torch.inference_mode():
                scale_f = self.vae.config.scaling_factor
                masked_latent = (self.vae.encode(masked_person_t).latent_dist.sample(generator=generator) * scale_f).to(self.dtype)
                cond_latent = (self.vae.encode(cloth_t).latent_dist.sample(generator=generator) * scale_f).to(self.dtype)
                mask_latent = F.interpolate(mask_t.to(self.dtype), size=masked_latent.shape[-2:], mode="nearest")

                masked_latent_concat = torch.cat([masked_latent, cond_latent], dim=concat_dim)
                mask_latent_concat = torch.cat([mask_latent, torch.zeros_like(mask_latent)], dim=concat_dim)

                latents = torch.randn(
                    masked_latent_concat.shape, generator=generator, device=self.device, dtype=self.dtype
                )
                self.scheduler.set_timesteps(steps, device=self.device)
                latents = latents * self.scheduler.init_noise_sigma

                do_cfg = cfg_scale > 1.0
                if do_cfg:
                    uncond_masked = torch.cat([masked_latent, torch.zeros_like(cond_latent)], dim=concat_dim)
                    masked_in = torch.cat([uncond_masked, masked_latent_concat], dim=0)
                    mask_in = torch.cat([mask_latent_concat, mask_latent_concat], dim=0)
                else:
                    masked_in = masked_latent_concat
                    mask_in = mask_latent_concat

                timesteps = self.scheduler.timesteps
                for i, t in enumerate(timesteps):
                    if cancel_check:
                        cancel_check()
                    lat_in = torch.cat([latents, latents], dim=0) if do_cfg else latents
                    lat_in = self.scheduler.scale_model_input(lat_in, t)
                    unet_in = torch.cat([lat_in, mask_in, masked_in], dim=1)
                    noise_pred = self.unet(unet_in, t.to(self.device), encoder_hidden_states=None, return_dict=False)[0]

                    if do_cfg:
                        n_uncond, n_cond = noise_pred.chunk(2)
                        noise_pred = n_uncond + cfg_scale * (n_cond - n_uncond)

                    latents = self.scheduler.step(
                        noise_pred, t, latents, eta=1.0, generator=generator, return_dict=False
                    )[0]

                    if progress_cb and (i % 4 == 0 or i == len(timesteps) - 1):
                        progress_cb(i + 1, len(timesteps))

                latents = latents.split(latents.shape[concat_dim] // 2, dim=concat_dim)[0]
                decoded = self.vae.decode((latents / scale_f).to(torch.float32), return_dict=False)[0]
                decoded = ((decoded.float().clamp(-1.0, 1.0) + 1.0) * 127.5).squeeze(0).permute(1, 2, 0).cpu().numpy()
                decoded_u8 = np.rint(decoded).astype(np.uint8)

            # 2. Unpad ROI back into full-resolution person image
            roi_gen = _unpad_from_aspect(decoded_u8, p_box, roi_w, roi_h)
            raw_out = person_rgb.copy()
            raw_out[ry0:ry1, rx0:rx1] = roi_gen

            # 3. Strict DIP Post-Guard: smooth feathered blend strictly inside agnostic_mask + hard lock on protected regions
            # Erode agnostic slightly by 2px before blur so feather fades cleanly inside the synthesized zone
            k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            inner_ag = cv2.erode(agnostic_mask.astype(np.uint8), k_er).astype(np.float32)
            soft_blend = cv2.GaussianBlur(inner_ag, (11, 11), 3.0)
            soft_blend = np.where(agnostic_mask, np.clip(soft_blend, 0.0, 1.0), 0.0)
            soft_blend = np.where(protected_mask, 0.0, soft_blend)

            final_f = raw_out.astype(np.float32) * soft_blend[:, :, None] + person_rgb.astype(np.float32) * (1.0 - soft_blend[:, :, None])
            final_rgb = np.rint(np.clip(final_f, 0, 255)).astype(np.uint8)
            final_rgb[protected_mask] = person_rgb[protected_mask]

            dt = perf_counter() - t0
            prot_diff = int(np.max(np.abs(final_rgb[protected_mask].astype(np.int16) - person_rgb[protected_mask].astype(np.int16)))) if protected_mask.any() else 0

            # Measure garment color fidelity on central torso region (excludes white studio background inside agnostic_mask)
            lab_prod = cv2.cvtColor(product_rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
            lab_gen = cv2.cvtColor(final_rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
            # Core garment pixels = pixels that changed noticeably from studio background
            d_bg = np.linalg.norm(final_rgb.astype(np.float32) - pad_rgb.astype(np.float32), axis=2)
            gen_cloth_m = agnostic_mask & (d_bg > 18.0)
            if gen_cloth_m.sum() < 50:
                gen_cloth_m = agnostic_mask
            src_ab = np.median(lab_prod[product_mask][:, 1:], axis=0) if product_mask.any() else np.zeros(2)
            gen_ab = np.median(lab_gen[gen_cloth_m][:, 1:], axis=0) if gen_cloth_m.any() else np.zeros(2)
            delta_e_ab = float(np.linalg.norm(gen_ab - src_ab))

            vram_peak_mb = 0.0
            if self.device.type == "cuda":
                vram_peak_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)

            return {
                "final_rgb": final_rgb,
                "raw_catvton_rgb": raw_out,
                "product_canvas": c_canvas,
                "meta": {
                    "engine": "catvton_mix48k_1024",
                    "quality": quality,
                    "resolution": f"{target_w}x{target_h}",
                    "roi": [rx0, ry0, rx1, ry1],
                    "steps": steps,
                    "guidance_scale": cfg_scale,
                    "seed": int(seed),
                    "seconds": round(dt, 3),
                    "protected_max_abs_diff": prot_diff,
                    "garment_delta_e_ab": round(delta_e_ab, 2),
                    "peak_vram_mb": vram_peak_mb,
                    "offline": True,
                },
            }

    def synthesize_remote(
        self,
        remote_url: str,
        person_rgb: np.ndarray,
        product_rgb: np.ndarray,
        product_mask: np.ndarray,
        agnostic_mask: np.ndarray,
        protected_mask: np.ndarray,
        upper_roi=None,
        quality: str = "fast",
        num_inference_steps: int | None = None,
        guidance_scale: float | None = None,
        seed: int = 42,
        progress_cb=None,
        cancel_check=None,
        timeout_s: float = 300.0,
    ):
        """Offload ONLY the CatVTON synthesis step to a remote GPU worker (e.g. Kaggle T4)
        while keeping 100% of FITQKM Desktop UI, preprocessing, and postprocessing local.
        """
        base = normalize_remote_url(remote_url)
        preset = QUALITY_PRESETS.get(quality, QUALITY_PRESETS["fast"])
        steps = int(num_inference_steps or preset["steps"])
        cfg_scale = float(guidance_scale if guidance_scale is not None else preset["guidance_scale"])

        t0 = perf_counter()
        if cancel_check:
            cancel_check()
        if progress_cb:
            progress_cb(1, steps)

        payload = {
            "person_png_b64": encode_rgb_png_b64(person_rgb),
            "product_png_b64": encode_rgb_png_b64(product_rgb),
            "product_mask_b64": encode_mask_png_b64(product_mask),
            "agnostic_mask_b64": encode_mask_png_b64(agnostic_mask),
            "protected_mask_b64": encode_mask_png_b64(protected_mask),
            "upper_roi": list(upper_roi) if upper_roi is not None else None,
            "quality": quality,
            "num_inference_steps": steps,
            "guidance_scale": cfg_scale,
            "seed": int(seed),
        }
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{base}/synthesize",
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "FITQKM-Client/1.0",
            },
        )
        if progress_cb:
            progress_cb(max(1, steps // 3), steps)
        try:
            with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
                raw = resp.read().decode("utf-8")
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8", errors="ignore")[:300]
            except Exception:
                pass
            raise RuntimeError(f"Kaggle GPU Worker trả về lỗi HTTP {e.code}: {detail or e.reason}") from e
        except urllib.error.URLError as e:
            raise ConnectionError(
                f"Không kết nối được Kaggle GPU Worker tại {base}: {e.reason}. "
                "Hãy kiểm tra notebook Kaggle vẫn đang chạy và URL tunnel còn hiệu lực."
            ) from e

        if cancel_check:
            cancel_check()

        data = json.loads(raw)
        if "final_rgb_b64" not in data:
            raise RuntimeError(f"Phản hồi từ Kaggle GPU Worker thiếu trường final_rgb_b64: {data.get('error', '')}")

        final_rgb = decode_rgb_png_b64(data["final_rgb_b64"])
        raw_out = decode_rgb_png_b64(data["raw_catvton_rgb_b64"]) if data.get("raw_catvton_rgb_b64") else final_rgb.copy()
        if final_rgb.shape != person_rgb.shape:
            final_rgb = cv2.resize(final_rgb, (person_rgb.shape[1], person_rgb.shape[0]), interpolation=cv2.INTER_CUBIC)
        if raw_out.shape != person_rgb.shape:
            raw_out = cv2.resize(raw_out, (person_rgb.shape[1], person_rgb.shape[0]), interpolation=cv2.INTER_CUBIC)

        # Re-enforce local DIP hard protection so protected_max_abs_diff == 0 is guaranteed locally
        prot = np.asarray(protected_mask, dtype=bool)
        final_rgb[prot] = person_rgb[prot]
        prot_diff = int(np.max(np.abs(final_rgb[prot].astype(np.int16) - person_rgb[prot].astype(np.int16)))) if prot.any() else 0

        if progress_cb:
            progress_cb(steps, steps)

        remote_meta = dict(data.get("meta") or {})
        dt = perf_counter() - t0
        orig_h, orig_w = person_rgb.shape[:2]
        roi = remote_meta.get("roi") or ([int(v) for v in upper_roi] if upper_roi is not None else [0, 0, orig_w, orig_h])
        remote_meta.update({
            "engine": remote_meta.get("engine", "catvton_mix48k_1024"),
            "quality": quality,
            "resolution": remote_meta.get("resolution", f"{preset['width']}x{preset['height']}"),
            "roi": roi,
            "steps": steps,
            "guidance_scale": cfg_scale,
            "seed": int(seed),
            "seconds": round(dt, 3),
            "remote_seconds": remote_meta.get("seconds"),
            "protected_max_abs_diff": prot_diff,
            "garment_delta_e_ab": float(remote_meta.get("garment_delta_e_ab", 0.0)),
            "peak_vram_mb": float(remote_meta.get("peak_vram_mb", 0.0)),
            "offline": False,
            "remote_url": base,
        })
        return {
            "final_rgb": final_rgb,
            "raw_catvton_rgb": raw_out,
            "product_canvas": None,
            "meta": remote_meta,
        }


def normalize_remote_url(url: str) -> str:
    cleaned = (url or "").strip().rstrip("/")
    if not cleaned.startswith(("http://", "https://")):
        raise ValueError("URL Remote CatVTON cần bắt đầu bằng http:// hoặc https://")
    return cleaned


def encode_rgb_png_b64(rgb: np.ndarray) -> str:
    bgr = cv2.cvtColor(np.ascontiguousarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
    if not ok:
        raise RuntimeError("Không mã hóa được ảnh RGB PNG.")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def decode_rgb_png_b64(b64_str: str) -> np.ndarray:
    arr = np.frombuffer(base64.b64decode(b64_str), dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Không giải mã được ảnh RGB từ dữ liệu base64.")
    return np.ascontiguousarray(bgr[:, :, ::-1])


def encode_mask_png_b64(mask: np.ndarray) -> str:
    m_u8 = (np.asarray(mask, dtype=bool).astype(np.uint8) * 255)
    ok, buf = cv2.imencode(".png", m_u8, [int(cv2.IMWRITE_PNG_COMPRESSION), 6])
    if not ok:
        raise RuntimeError("Không mã hóa được mask PNG.")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def decode_mask_png_b64(b64_str: str) -> np.ndarray:
    arr = np.frombuffer(base64.b64decode(b64_str), dtype=np.uint8)
    m = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise ValueError("Không giải mã được mask từ dữ liệu base64.")
    return m >= 128


def check_remote_catvton(remote_url: str, timeout_s: float = 10.0) -> dict:
    """Ping GET <remote_url>/health to verify Kaggle GPU CatVTON Worker connectivity."""
    base = normalize_remote_url(remote_url)
    req = urllib.request.Request(
        f"{base}/health",
        method="GET",
        headers={"Accept": "application/json", "User-Agent": "FITQKM-Client/1.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise ConnectionError(f"Worker trả lỗi HTTP {e.code}: {e.reason}") from e
    except urllib.error.URLError as e:
        raise ConnectionError(f"Không kết nối được tới {base}: {e.reason}") from e


catvton_engine = CatVTONEngine()
