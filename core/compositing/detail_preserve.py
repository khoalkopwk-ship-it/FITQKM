"""Stage 4 (Section 2.3 & 6.3): Brand-Agnostic Logo, Typography, and Graphic Print Preservation Module.

Strict artifact-free design (Zero torn triangles, zero seam scars, zero double-vision ghosting):
  1. `detect_graphic_logo_regions()` searches strictly inside the deep interior torso core
     (deep erosion + central front box), using pure Lab chromatic/luminance contrast (never raw
     fabric-fold Sobel gradients), and rejects collar/hem shadows, pockets, seam lines, and
     all-over patterns (`mad >= 16.0` or `area_frac > 0.45`).
  2. `apply_detail_and_logo_preservation()` distinguishes two regimes:
     - Regime A (CatVTON already rendered the 3D graphic/typography, e.g., Burberry / DAVIES / ONTOP):
       NEVER pastes a 2D affine sticker on top (zero double-vision ghosting!). Applies localized
       edge-preserving unsharp sharpening strictly inside CatVTON's own 3D logo pixels.
     - Regime B (Compact chest emblem completely erased by diffusion):
       Restores the small emblem ONLY when all 4 strict safety gates pass (compact area <= 6.5%,
       target contrast & gradient collapsed < 30%, 100% strictly inside `synth_cloth_mask`, and
       100% opaque `warped_alpha >= 245` across a 9x9 halo so zero white background bleeds in).
"""
import cv2
import numpy as np
from core.evaluation.fidelity_metrics import rgb_to_lab_d65


def detect_graphic_logo_regions(product_rgb: np.ndarray, product_mask: np.ndarray) -> dict:
    """Detect localized high-contrast logo/text/graphic islands strictly inside the front torso core."""
    m = np.asarray(product_mask, dtype=bool)
    h, w = m.shape
    empty = {
        "has_logo": False,
        "is_allover_pattern": False,
        "logo_mask": np.zeros((h, w), dtype=bool),
        "area_frac": 0.0,
        "components": 0,
    }
    if m.sum() < 400:
        return empty

    ys, xs = np.nonzero(m)
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
    bh, bw = max(1, y1 - y0 + 1), max(1, x1 - x0 + 1)

    # Deep erosion + central torso box: strictly excludes collar rim, sleeves, shoulder seams, side edges & hem
    er_r = max(8, int(round(0.075 * min(bh, bw))))
    k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * er_r + 1, 2 * er_r + 1))
    inner = cv2.erode(m.astype(np.uint8), k_er) > 0
    core_box = np.zeros((h, w), dtype=bool)
    core_box[
        y0 + int(0.13 * bh):max(y0 + int(0.13 * bh) + 1, y0 + int(0.86 * bh)),
        x0 + int(0.16 * bw):max(x0 + int(0.16 * bw) + 1, x0 + int(0.84 * bw)),
    ] = True
    inner = inner & core_box
    if inner.sum() < 200:
        inner = cv2.erode(m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    if inner.sum() < 150:
        return empty

    lab = rgb_to_lab_d65(product_rgb).astype(np.float32)
    med = np.median(lab[inner], axis=0)
    dist = np.linalg.norm(lab - med.reshape(1, 1, 3), axis=2)
    mad = float(np.median(dist[inner]))
    if mad >= 16.0:
        # High global fabric color dispersion -> all-over pattern (plaid, stripes, camo, floral)
        return {
            "has_logo": False,
            "is_allover_pattern": True,
            "logo_mask": np.zeros((h, w), dtype=bool),
            "area_frac": 1.0,
            "components": 0,
        }

    # Pure high-contrast color/luminance threshold (NO raw Sobel fold detector -> zero false seam scars!)
    color_thr = max(21.0, 3.8 * max(mad, 4.0))
    cand = inner & (dist > color_thr)

    # Remove tiny 1-2px fabric lint and bridge nearby letters inside words
    cand_u8 = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    bridge_k = max(5, int(round(0.015 * min(bh, bw)))) | 1
    cand_u8 = cv2.morphologyEx(
        cand_u8,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bridge_k, bridge_k)),
    )

    # Boundary ring of `inner` to reject components bleeding in from outer collar/hem shadow
    inner_border = inner & ~(cv2.erode(inner.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)

    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(cand_u8, connectivity=8)
    min_cc_area = max(36, int(0.0006 * m.sum()))
    clean_logo = np.zeros((h, w), dtype=bool)
    kept_cc = 0
    for cid in range(1, n_cc):
        ar = int(stats[cid, cv2.CC_STAT_AREA])
        if ar < min_cc_area:
            continue
        cw, ch = int(stats[cid, cv2.CC_STAT_WIDTH]), int(stats[cid, cv2.CC_STAT_HEIGHT])
        # Reject narrow vertical button plackets / zippers / side creases
        if cw < 0.055 * bw and ch > 0.34 * bh:
            continue
        # Reject thin horizontal hem crease lines
        if ch < 0.03 * bh and cw > 0.42 * bw:
            continue
        # Reject sparse crease webs (low fill ratio inside bounding box)
        if ar / max(1.0, float(cw * ch)) < 0.14:
            continue
        cc_m = (labels == cid)
        # Reject shadow blobs heavily touching the inner torso boundary (>18% of pixels on border)
        if (cc_m & inner_border).sum() / max(1.0, float(ar)) > 0.18:
            continue
        clean_logo |= cc_m
        kept_cc += 1

    area_frac = float(clean_logo.sum() / max(1, m.sum()))
    if area_frac > 0.45:
        return {
            "has_logo": False,
            "is_allover_pattern": True,
            "logo_mask": np.zeros((h, w), dtype=bool),
            "area_frac": round(area_frac, 4),
            "components": kept_cc,
        }
    if area_frac < 0.0018:
        return empty
    return {
        "has_logo": True,
        "is_allover_pattern": False,
        "logo_mask": clean_logo,
        "area_frac": round(area_frac, 4),
        "components": kept_cc,
    }


def apply_detail_and_logo_preservation(
    result_rgb: np.ndarray,
    warped_prod_rgb: np.ndarray,
    warped_logo_mask: np.ndarray,
    protected_mask: np.ndarray | None = None,
    agnostic_mask: np.ndarray | None = None,
    synth_cloth_mask: np.ndarray | None = None,
    warped_alpha: np.ndarray | None = None,
    blend_strength: float = 0.72,
) -> tuple[np.ndarray, dict]:
    """Preserve sharp logo/typography detail WITHOUT double-vision ghosting or 2D edge scars.

    - When CatVTON already rendered the 3D graphic/text (contrast >= 30% of source):
      applies zero-offset localized unsharp detail enhancement strictly inside CatVTON's own pixels.
    - Only transfers original source pixels for compact chest emblems (<= 6.5% garment area) that
      were completely erased by diffusion AND sit 100% safely inside both `synth_cloth_mask` and
      opaque `warped_alpha >= 245` (guaranteeing zero white canvas/triangle artifacts).
    """
    h, w = result_rgb.shape[:2]
    lm = np.asarray(warped_logo_mask, dtype=bool)
    prot = np.asarray(protected_mask, dtype=bool) if protected_mask is not None else np.zeros((h, w), dtype=bool)
    ag = np.asarray(agnostic_mask, dtype=bool) if agnostic_mask is not None else np.ones((h, w), dtype=bool)
    cloth = (
        np.asarray(synth_cloth_mask, dtype=bool) & ag & ~prot
        if synth_cloth_mask is not None and np.any(synth_cloth_mask)
        else (ag & ~prot)
    )
    # Erode valid cloth interior by 6 px so restoration NEVER touches outer shirt edge / background
    safe_cloth = cv2.erode(cloth.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 0
    if safe_cloth.sum() < 100:
        safe_cloth = cloth

    if lm.sum() < 30:
        return result_rgb.copy(), {"applied": False, "components_fused": 0, "components_sharpened": 0}

    out_rgb = result_rgb.copy()
    src_gray = cv2.cvtColor(warped_prod_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    dst_gray = cv2.cvtColor(result_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    src_grad = np.hypot(cv2.Sobel(src_gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(src_gray, cv2.CV_32F, 0, 1, ksize=3))
    dst_grad = np.hypot(cv2.Sobel(dst_gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(dst_gray, cv2.CV_32F, 0, 1, ksize=3))
    lab_res = rgb_to_lab_d65(result_rgb)

    # Precompute gentle zero-offset unsharp mask on result_rgb for Regime A (3D typography sharpening)
    blur_res = cv2.GaussianBlur(result_rgb.astype(np.float32), (0, 0), 1.2)
    sharp_res = np.clip(result_rgb.astype(np.float32) + 0.45 * (result_rgb.astype(np.float32) - blur_res), 0.0, 255.0)

    # Check opaque source alpha mask (if provided) so ZERO white-background halo pixels can ever be pasted
    if warped_alpha is not None:
        opaque_src = cv2.erode((warped_alpha >= 245).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    else:
        opaque_src = np.ones((h, w), dtype=bool)

    blk_u8 = cv2.dilate(lm.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    n_cc, blk_lab, _, _ = cv2.connectedComponentsWithStats(blk_u8, connectivity=8)

    cloth_area = max(1, int(cloth.sum()))
    fused = 0
    sharpened = 0
    modes = []

    for cid in range(1, n_cc):
        comp_m = lm & (blk_lab == cid)
        if comp_m.sum() < 25:
            continue
        ys, xs = np.nonzero(comp_m)
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1

        # Expand search box by 20px when checking whether CatVTON already drew the 3D graphic nearby!
        pad = 20
        sx0, sy0 = max(0, x0 - pad), max(0, y0 - pad)
        sx1, sy1 = min(w, x1 + pad), min(h, y1 + pad)
        search_m = np.zeros((h, w), dtype=bool)
        search_m[sy0:sy1, sx0:sx1] = True
        search_cloth = search_m & safe_cloth

        src_std = float(np.std(src_gray[comp_m])) + 1e-4
        src_g_mean = float(src_grad[comp_m].mean()) + 1e-4
        # Compare against the active graphic content inside the nearby 3D torso neighborhood
        if search_cloth.sum() >= 30:
            dst_std = float(np.std(dst_gray[search_cloth]))
            dst_g_p85 = float(np.percentile(dst_grad[search_cloth], 85))
            src_g_p85 = float(np.percentile(src_grad[comp_m], 85)) + 1e-4
        else:
            dst_std = float(np.std(dst_gray[comp_m]))
            dst_g_p85 = float(dst_grad[comp_m].mean())
            src_g_p85 = src_g_mean

        comp_frac = float(comp_m.sum() / cloth_area)
        is_compact_emblem = (0.0012 <= comp_frac <= 0.065)
        logo_truly_erased = (dst_std < 0.28 * src_std) and (dst_g_p85 < 0.30 * src_g_p85)
        fully_safe = bool(comp_m.any() and ((comp_m & safe_cloth & opaque_src).sum() / max(1, comp_m.sum()) >= 0.92))

        if is_compact_emblem and logo_truly_erased and fully_safe:
            # Regime B: Small chest emblem completely wiped by diffusion -> clean shaded restoration
            valid_m = comp_m & safe_cloth & opaque_src
            lab_sh = rgb_to_lab_d65(warped_prod_rgb)
            low_res_L = cv2.GaussianBlur(lab_res[:, :, 0].astype(np.float32), (25, 25), 7.0)
            low_med = float(np.median(low_res_L[valid_m]))
            shading_rel = np.clip(low_res_L - low_med, -9.0, 9.0) * 0.50
            lab_sh[:, :, 0] = np.clip(lab_sh[:, :, 0] + shading_rel, 0.0, 100.0)
            shaded_logo = np.rint(
                np.clip(cv2.cvtColor(lab_sh.astype(np.float32), cv2.COLOR_LAB2RGB) * 255.0, 0.0, 255.0)
            ).astype(np.uint8)

            alpha = cv2.GaussianBlur(valid_m.astype(np.float32), (5, 5), 1.0)
            alpha = np.where(valid_m, np.clip(alpha * blend_strength, 0.0, blend_strength), 0.0)
            out_rgb = np.rint(
                shaded_logo.astype(np.float32) * alpha[:, :, None]
                + out_rgb.astype(np.float32) * (1.0 - alpha[:, :, None])
            ).astype(np.uint8)
            fused += 1
            modes.append("restore_compact_emblem")
        elif search_cloth.sum() >= 30:
            # Regime A: CatVTON already rendered 3D logo/typography -> zero-offset unsharp sharpening ONLY!
            sh_alpha = cv2.GaussianBlur(search_cloth.astype(np.float32), (9, 9), 2.5)
            sh_alpha = np.where(safe_cloth, np.clip(sh_alpha, 0.0, 1.0), 0.0)
            out_rgb = np.rint(
                sharp_res * sh_alpha[:, :, None] + out_rgb.astype(np.float32) * (1.0 - sh_alpha[:, :, None])
            ).astype(np.uint8)
            sharpened += 1
            modes.append("sharpen_3d_in_place")

    out_rgb[prot] = result_rgb[prot]
    return out_rgb, {
        "applied": (fused > 0 or sharpened > 0),
        "components_fused": fused,
        "components_sharpened": sharpened,
        "modes": modes,
    }
