"""Stage 4 (Section 2.2 & 6.2): Controlled & Adaptive CIELAB Color Preservation Module.

Implements all 5 comparative methods for Ablation Study:
  1. 'none'                            — Current system without color preservation.
  2. 'alpha_border_only'               — Keep exact source garment color inside core, alpha blend at boundary.
  3. 'lab_l_bounded'                   — Lock source (a*, b*) chromaticity, allow bounded ΔL* lighting adaptation.
  4. 'chromaticity_illumination_split' — Separate 3D relative shading (L_rel) from generated image and combine with true product (L_base, a*, b*).
  5. 'adaptive_cielab'                 — Adaptive CIELAB preservation triggered/scaled by measured CIEDE2000 drift, preserving 3D folds & logos.

Never uses the old worn garment's color as target reference. Always guarantees protected_max_abs_diff == 0.
"""
import cv2
import numpy as np
from core.evaluation.fidelity_metrics import ciede2000, rgb_to_lab_d65

COLOR_PRESERVE_METHODS = (
    "none",
    "alpha_border_only",
    "lab_l_bounded",
    "chromaticity_illumination_split",
    "adaptive_cielab",
)


def _lab_d65_to_rgb_u8(lab: np.ndarray) -> np.ndarray:
    rgb_f = cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_LAB2RGB)
    return np.rint(np.clip(rgb_f * 255.0, 0.0, 255.0)).astype(np.uint8)


def _estimate_synthesized_cloth_mask(
    result_rgb: np.ndarray,
    warped_mask: np.ndarray,
    agnostic_mask: np.ndarray | None,
    protected_mask: np.ndarray | None,
    synth_cloth_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Identify the EXACT synthesized garment pixels in result_rgb without spilling onto studio background or skin.

    When `synth_cloth_mask` (from Male YOLO26s-seg on `result_rgb`) is provided, uses that exact 3D garment
    silhouette intersected with `agnostic_mask` so color preservation NEVER creates geometric warp halos,
    shoulder triangles on white background, or mismatched hem bands.
    """
    if synth_cloth_mask is not None:
        cloth = np.asarray(synth_cloth_mask, dtype=bool).copy()
        if agnostic_mask is not None:
            ag = np.asarray(agnostic_mask, dtype=bool)
            cloth &= ag
        else:
            ag = cloth
        if protected_mask is not None:
            prot = np.asarray(protected_mask, dtype=bool)
            cloth &= ~prot
        else:
            prot = np.zeros_like(cloth, dtype=bool)
        if cloth.sum() >= 150:
            # Absorb any neutral-gray diffusion hem extension (e.g. TC-20 ONTOP gray tail when old shirt
            # was longer than new tee) connected directly to the bottom of `cloth` inside `agnostic_mask`,
            # while strictly rejecting studio background, warm skin tones, and colored pants/shorts!
            ys_c = np.flatnonzero(cloth.any(axis=1))
            if len(ys_c) and ag.any():
                mid_y = int(0.5 * (ys_c.min() + ys_c.max()))
                border = np.concatenate(
                    [result_rgb[0], result_rgb[-1], result_rgb[:, 0], result_rgb[:, -1]], axis=0
                ).astype(np.float32)
                bg_med = np.median(border, axis=0)
                d_bg = np.linalg.norm(result_rgb.astype(np.float32) - bg_med.reshape(1, 1, 3), axis=2)
                hsv = cv2.cvtColor(result_rgb, cv2.COLOR_RGB2HSV)
                # Neutral gray diffusion void: low saturation (<28), mid luminance (55..190), distinct from bg
                gray_cand = ag & ~prot & (d_bg > 22.0) & (hsv[:, :, 1] < 28) & (hsv[:, :, 2] >= 55) & (hsv[:, :, 2] <= 190)
                gray_cand[:mid_y, :] = False
                if gray_cand.any():
                    merged = (cloth | gray_cand).astype(np.uint8)
                    n_cc, labels = cv2.connectedComponents(merged, connectivity=8)
                    # Keep ONLY gray pixels in the exact connected component overlapping `cloth`!
                    cloth_lbls = set(np.unique(labels[cloth])) - {0}
                    if cloth_lbls:
                        cloth = np.isin(labels, list(cloth_lbls)) & ag & ~prot
            return cloth

    base = np.asarray(warped_mask, dtype=bool).copy()
    if agnostic_mask is not None:
        ag = np.asarray(agnostic_mask, dtype=bool)
        # Exclude studio background pixels matching border color so warp corners never paint the wall
        border = np.concatenate([result_rgb[0], result_rgb[-1], result_rgb[:, 0], result_rgb[:, -1]], axis=0).astype(np.float32)
        bg_med = np.median(border, axis=0)
        d_bg = np.linalg.norm(result_rgb.astype(np.float32) - bg_med.reshape(1, 1, 3), axis=2)
        if base.any():
            src_lum_est = float(np.median(result_rgb[base]))
        else:
            src_lum_est = 128.0
        if src_lum_est > 215.0:
            cloth = base & ag
        else:
            cloth = base & ag & (d_bg > 18.0)
    else:
        cloth = base

    if protected_mask is not None:
        cloth &= ~np.asarray(protected_mask, dtype=bool)
    return cloth


def apply_color_preservation(
    result_rgb: np.ndarray,
    warped_prod_rgb: np.ndarray,
    warped_prod_mask: np.ndarray,
    protected_mask: np.ndarray | None = None,
    logo_mask: np.ndarray | None = None,
    method: str = "adaptive_cielab",
    agnostic_mask: np.ndarray | None = None,
    synth_cloth_mask: np.ndarray | None = None,
    max_dl: float = 12.0,
) -> tuple[np.ndarray, dict]:
    """Apply selected Color Preservation method to result_rgb using warped_prod_rgb as true color reference."""
    if method not in COLOR_PRESERVE_METHODS:
        raise ValueError(f"Phương pháp bảo toàn màu không hợp lệ: {method}")
    if method == "none":
        return result_rgb.copy(), {"method": "none", "applied": False}

    h, w = result_rgb.shape[:2]
    src_m = np.asarray(warped_prod_mask, dtype=bool)
    if protected_mask is not None:
        prot = np.asarray(protected_mask, dtype=bool)
    else:
        prot = np.zeros((h, w), dtype=bool)

    cloth_m = _estimate_synthesized_cloth_mask(result_rgb, src_m, agnostic_mask, prot, synth_cloth_mask=synth_cloth_mask)
    if cloth_m.sum() < 80 or src_m.sum() < 80:
        return result_rgb.copy(), {"method": method, "applied": False, "reason": "empty_mask"}

    # Reference interior fabric pixels (eroded & excluding localized logos/graphics!)
    k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    src_core = (cv2.erode(src_m.astype(np.uint8), k_er) > 0) & ~prot
    res_core = (cv2.erode(cloth_m.astype(np.uint8), k_er) > 0) & ~prot
    if src_core.sum() < 60:
        src_core = src_m & ~prot
    if res_core.sum() < 60:
        res_core = cloth_m & ~prot

    logo_m = np.asarray(logo_mask, dtype=bool) if logo_mask is not None else np.zeros((h, w), dtype=bool)
    if logo_m.any():
        if (src_core & ~logo_m).sum() >= 60:
            src_core = src_core & ~logo_m
        if (res_core & ~logo_m).sum() >= 60:
            res_core = res_core & ~logo_m

    lab_src = rgb_to_lab_d65(warped_prod_rgb)
    lab_res = rgb_to_lab_d65(result_rgb)

    # Check if garment is solid/plain vs highly multi-colored/patterned (plaid/floral).
    # Use robust IQR alongside std so solid dark/charcoal fabrics with studio shadows/folds
    # (e.g. dark gray cotton tee with bright highlights) are NOT misclassified as multi-color patterns!
    src_ab_std = float(np.mean(np.std(lab_src[src_core, 1:], axis=0)))
    src_l_std = float(np.std(lab_src[src_core, 0]))
    src_ab_iqr = float(np.mean(np.percentile(lab_src[src_core, 1:], 75, axis=0) - np.percentile(lab_src[src_core, 1:], 25, axis=0)))
    src_l_iqr = float(np.percentile(lab_src[src_core, 0], 75) - np.percentile(lab_src[src_core, 0], 25))
    is_solid_like = (src_ab_std < 9.5 and src_l_std < 18.0) or (src_ab_std < 6.0 and src_ab_iqr < 5.0 and src_l_iqr < 22.0)

    med_src = np.median(lab_src[src_core], axis=0)  # [L, a, b]
    med_res = np.median(lab_res[res_core], axis=0)  # [L, a, b]
    drift_de00 = float(ciede2000(med_src, med_res))

    # Smooth boundary feather strictly inside cloth_m, zero on protected & zero on 3D logo interior
    logo_protect = logo_m.copy()
    if is_solid_like and logo_m.any():
        # Protect CatVTON's ACTUAL 3D rendered high-contrast logo/text pixels (even if slightly shifted vs 2D warp!)
        k_lwin = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))
        logo_search = cv2.dilate(logo_m.astype(np.uint8), k_lwin) > 0
        d_gen = np.linalg.norm(lab_res - med_res.reshape(1, 1, 3), axis=2)
        gen_logo_3d = cloth_m & logo_search & (d_gen > 18.0)
        if gen_logo_3d.any():
            gen_logo_3d = cv2.dilate(gen_logo_3d.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            logo_protect = logo_m | gen_logo_3d

    apply_region = cloth_m & (~logo_protect if logo_protect.any() else True)
    feather = cv2.GaussianBlur(apply_region.astype(np.float32), (9, 9), 2.2)
    feather = np.where(cloth_m & ~prot, np.clip(feather, 0.0, 1.0), 0.0)
    if logo_protect.any():
        logo_soft = cv2.GaussianBlur(logo_protect.astype(np.float32), (5, 5), 1.4)
        feather = feather * (1.0 - np.clip(logo_soft, 0.0, 1.0))

    out_lab = lab_res.copy()
    if method == "alpha_border_only":
        # Direct source color inside cloth_m with feathered border blend
        inner_blend = feather * src_m.astype(np.float32)
        out_rgb = np.rint(
            warped_prod_rgb.astype(np.float32) * inner_blend[:, :, None]
            + result_rgb.astype(np.float32) * (1.0 - inner_blend[:, :, None])
        ).astype(np.uint8)
        out_rgb[prot] = result_rgb[prot]
        return out_rgb, {"method": method, "applied": True, "drift_before_de00": round(drift_de00, 3)}

    if method == "lab_l_bounded":
        # Keep true product chroma (a*, b*) inside overlapping warped region + bounded ΔL lighting from result
        dl = np.clip(lab_res[:, :, 0] - lab_src[:, :, 0], -max_dl, max_dl)
        target_L = np.clip(lab_src[:, :, 0] + dl * 0.65, 0.0, 100.0)
        target_a = lab_src[:, :, 1]
        target_b = lab_src[:, :, 2]
        w_m = feather * src_m.astype(np.float32)
        out_lab[:, :, 0] = lab_res[:, :, 0] * (1.0 - w_m) + target_L * w_m
        out_lab[:, :, 1] = lab_res[:, :, 1] * (1.0 - w_m) + target_a * w_m
        out_lab[:, :, 2] = lab_res[:, :, 2] * (1.0 - w_m) + target_b * w_m

    elif method == "chromaticity_illumination_split":
        # Preserve 3D folds & shading (L_rel) from generated result while anchoring base (L, a, b) to product
        L_rel = lab_res[:, :, 0] - med_res[0]
        # Scale relative shading slightly for extreme dark/white garments so highlights don't clip
        l_gain = 0.85 if (med_src[0] < 18.0 or med_src[0] > 88.0) else 0.95
        target_L = np.clip(med_src[0] + np.clip(L_rel * l_gain, -24.0, 24.0), 0.0, 100.0)
        # Shift a*, b* medians to match product while keeping subtle local fabric variation
        da = med_src[1] - med_res[1]
        db = med_src[2] - med_res[2]
        target_a = np.clip(lab_res[:, :, 1] + da, -128.0, 127.0)
        target_b = np.clip(lab_res[:, :, 2] + db, -128.0, 127.0)
        out_lab[:, :, 0] = lab_res[:, :, 0] * (1.0 - feather) + target_L * feather
        out_lab[:, :, 1] = lab_res[:, :, 1] * (1.0 - feather) + target_a * feather
        out_lab[:, :, 2] = lab_res[:, :, 2] * (1.0 - feather) + target_b * feather

    elif method == "adaptive_cielab":
        # Adaptive strength based on measured CIEDE2000 drift and whether garment is solid vs multi-color pattern
        if drift_de00 <= 1.5:
            strength_l, strength_ab = 0.0, 0.0
        elif is_solid_like:
            # Solid/plain tees, vests, shirts, sweaters: anchor firmly to true product color while preserving 3D folds!
            strength_ab = float(np.clip((drift_de00 - 0.8) / 3.0, 0.72, 0.98))
            strength_l = float(np.clip((abs(med_src[0] - med_res[0]) - 1.5) / 6.0, 0.65, 0.96))
        else:
            # Multi-color / plaid / striped: only gently correct strong global color cast (>6 dE) so crisp patterns stay untouched!
            strength_ab = float(np.clip((drift_de00 - 5.0) / 10.0, 0.0, 0.55))
            strength_l = float(np.clip((abs(med_src[0] - med_res[0]) - 6.0) / 16.0, 0.0, 0.45))

        if strength_ab > 0.01 or strength_l > 0.01:
            # Preserve 3D folds via L_rel (clamped within realistic shading bounds)
            L_rel = lab_res[:, :, 0] - med_res[0]
            # For pure black/white fabrics, also damp artificial color cast in (a, b) variance
            da = (med_src[1] - med_res[1]) * strength_ab
            db = (med_src[2] - med_res[2]) * strength_ab
            dl_shift = (med_src[0] - med_res[0]) * strength_l

            # If product is achromatic (white/black/gray: chroma < 6) and solid, damp spurious chromatic cast
            src_chroma = float(np.hypot(med_src[1], med_src[2]))
            if is_solid_like and src_chroma < 6.0:
                target_a = med_src[1] + (lab_res[:, :, 1] - med_res[1]) * (1.0 - 0.65 * strength_ab)
                target_b = med_src[2] + (lab_res[:, :, 2] - med_res[2]) * (1.0 - 0.65 * strength_ab)
            else:
                target_a = lab_res[:, :, 1] + da
                target_b = lab_res[:, :, 2] + db

            target_L = np.clip(lab_res[:, :, 0] + dl_shift, 0.0, 100.0)
            # Keep natural shading around new L base
            if is_solid_like and med_src[0] < 16.0:
                # Deep black fabric: compress lifted gray shadows cleanly toward true black
                target_L = np.clip(med_src[0] + np.clip(L_rel * 0.75, -10.0, 22.0), 0.0, 100.0)
            elif is_solid_like and med_src[0] > 88.0:
                # Crisp white fabric: keep bright white highlights with gentle gray folds
                target_L = np.clip(med_src[0] + np.clip(L_rel * 0.80, -20.0, 8.0), 0.0, 100.0)

            w_l = feather * strength_l
            w_ab = feather * strength_ab
            out_lab[:, :, 0] = np.clip(lab_res[:, :, 0] * (1.0 - w_l) + target_L * w_l, 0.0, 100.0)
            out_lab[:, :, 1] = np.clip(lab_res[:, :, 1] * (1.0 - w_ab) + target_a * w_ab, -128.0, 127.0)
            out_lab[:, :, 2] = np.clip(lab_res[:, :, 2] * (1.0 - w_ab) + target_b * w_ab, -128.0, 127.0)

    out_rgb = _lab_d65_to_rgb_u8(out_lab)
    out_rgb[prot] = result_rgb[prot]
    med_after = np.median(rgb_to_lab_d65(out_rgb)[res_core], axis=0)
    drift_after = float(ciede2000(med_src, med_after))

    return out_rgb, {
        "method": method,
        "applied": True,
        "is_solid_like": is_solid_like,
        "drift_before_de00": round(drift_de00, 3),
        "drift_after_de00": round(drift_after, 3),
    }
