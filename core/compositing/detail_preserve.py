"""Stage 4 (Section 2.3 & 6.3): Brand-Agnostic Logo, Typography, and Graphic Print Preservation Module.

Automatically detects localized high-contrast logos, text, and graphic prints inside the product garment
without needing any brand classifier, aligns them cleanly to the synthesized 3D try-on torso via
local normalized cross-correlation (NCC), and transfers crisp original logo pixels + high-frequency
typography detail modulated strictly by the 3D fabric shading (L_rel).
Never runs on all-over patterns (plaid/stripes > 45% area), ensuring zero regression on patterned shirts.
"""
import cv2
import numpy as np
from core.evaluation.fidelity_metrics import rgb_to_lab_d65


def detect_graphic_logo_regions(product_rgb: np.ndarray, product_mask: np.ndarray) -> dict:
    """Detect localized logo/text/graphic islands inside a standalone garment mask (brand-agnostic)."""
    m = np.asarray(product_mask, dtype=bool)
    h, w = m.shape
    empty = {"has_logo": False, "is_allover_pattern": False, "logo_mask": np.zeros((h, w), dtype=bool), "area_frac": 0.0, "components": 0}
    if m.sum() < 400:
        return empty

    # Erode garment mask to ignore outer collar/sleeve/hem boundary shadows
    ys, xs = np.nonzero(m)
    bh, bw = max(1, int(ys.max() - ys.min())), max(1, int(xs.max() - xs.min()))
    er_r = max(5, int(round(0.035 * min(bh, bw))))
    k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * er_r + 1, 2 * er_r + 1))
    inner = cv2.erode(m.astype(np.uint8), k_er) > 0
    if inner.sum() < 200:
        inner = m

    lab = rgb_to_lab_d65(product_rgb).astype(np.float32)
    med = np.median(lab[inner], axis=0)
    dist = np.linalg.norm(lab - med.reshape(1, 1, 3), axis=2)
    mad = float(np.median(dist[inner]))

    # High-contrast pixels relative to base fabric color
    color_thr = max(15.0, 3.0 * max(mad, 3.5))
    color_cand = inner & (dist > color_thr)

    # Also detect tone-on-tone monochrome embossed/near-color logos via high local Laplacian/Sobel edge density
    gray = cv2.cvtColor(product_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    grad = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    grad_thr = max(24.0, float(np.percentile(grad[inner], 93)))
    edge_cand = inner & (grad > grad_thr) & (dist > 6.5)

    cand = color_cand | edge_cand
    # Bridge characters inside words/logos while dropping isolated 1-2px fabric noise
    cand_u8 = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    bridge_k = max(5, int(round(0.016 * min(bh, bw)))) | 1
    cand_u8 = cv2.morphologyEx(cand_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bridge_k, bridge_k)))

    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(cand_u8, connectivity=8)
    min_cc_area = max(36, int(0.0005 * m.sum()))
    clean_logo = np.zeros((h, w), dtype=bool)
    kept_cc = 0
    for cid in range(1, n_cc):
        ar = int(stats[cid, cv2.CC_STAT_AREA])
        if ar < min_cc_area:
            continue
        # Exclude narrow vertical center button plackets / zippers (width < 4% bw and height > 45% bh)
        cw, ch = int(stats[cid, cv2.CC_STAT_WIDTH]), int(stats[cid, cv2.CC_STAT_HEIGHT])
        if cw < 0.045 * bw and ch > 0.42 * bh:
            continue
        clean_logo |= (labels == cid)
        kept_cc += 1

    area_frac = float(clean_logo.sum() / max(1, m.sum()))
    if area_frac > 0.45:
        # All-over pattern (plaid, stripes, floral, camo) -> do NOT treat as localized logo!
        return {"has_logo": False, "is_allover_pattern": True, "logo_mask": np.zeros((h, w), dtype=bool), "area_frac": round(area_frac, 4), "components": kept_cc}
    if area_frac < 0.0018:
        return empty
    return {
        "has_logo": True,
        "is_allover_pattern": False,
        "logo_mask": clean_logo,
        "area_frac": round(area_frac, 4),
        "components": kept_cc,
    }


def _find_local_shift(src_gray: np.ndarray, dst_gray: np.ndarray, bbox, max_shift=14):
    """Find small sub-pixel translation (dx, dy) maximizing NCC between warped logo and synthesized torso."""
    h, w = dst_gray.shape
    x0, y0, x1, y1 = bbox
    bh, bw = y1 - y0, x1 - x0
    if bh < 12 or bw < 12:
        return 0, 0, 0.0
    tpl = src_gray[y0:y1, x0:x1]
    sx0, sy0 = max(0, x0 - max_shift), max(0, y0 - max_shift)
    sx1, sy1 = min(w, x1 + max_shift), min(h, y1 + max_shift)
    search = dst_gray[sy0:sy1, sx0:sx1]
    if search.shape[0] <= tpl.shape[0] or search.shape[1] <= tpl.shape[1]:
        return 0, 0, 0.0
    res = cv2.matchTemplate(search, tpl, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    dx = (sx0 + max_loc[0]) - x0
    dy = (sy0 + max_loc[1]) - y0
    return int(dx), int(dy), float(max_val)


def apply_detail_and_logo_preservation(
    result_rgb: np.ndarray,
    warped_prod_rgb: np.ndarray,
    warped_logo_mask: np.ndarray,
    protected_mask: np.ndarray | None = None,
    agnostic_mask: np.ndarray | None = None,
    blend_strength: float = 0.82,
) -> tuple[np.ndarray, dict]:
    """Transfer sharp original logo/typography pixels modulated by 3D shading onto the synthesized garment.

    Uses per-component NCC alignment so the sharp logo locks seamlessly onto CatVTON's 3D chest position
    without ghosting, and modulates luminance with 3D shading L_rel so folds stay natural.
    """
    h, w = result_rgb.shape[:2]
    lm = np.asarray(warped_logo_mask, dtype=bool)
    prot = np.asarray(protected_mask, dtype=bool) if protected_mask is not None else np.zeros((h, w), dtype=bool)
    ag = np.asarray(agnostic_mask, dtype=bool) if agnostic_mask is not None else np.ones((h, w), dtype=bool)

    if lm.sum() < 30:
        return result_rgb.copy(), {"applied": False, "components_fused": 0}

    out_rgb = result_rgb.copy()
    src_gray = cv2.cvtColor(warped_prod_rgb, cv2.COLOR_RGB2GRAY)
    dst_gray = cv2.cvtColor(result_rgb, cv2.COLOR_RGB2GRAY)
    lab_src = rgb_to_lab_d65(warped_prod_rgb)
    lab_res = rgb_to_lab_d65(result_rgb)

    # Group nearby letters/fragments into coherent logo blocks for rigid local alignment
    blk_u8 = cv2.dilate(lm.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    n_cc, blk_lab, stats, _ = cv2.connectedComponentsWithStats(blk_u8, connectivity=8)

    fused = 0
    shifts = []
    for cid in range(1, n_cc):
        comp_m = lm & (blk_lab == cid)
        if comp_m.sum() < 25:
            continue
        ys, xs = np.nonzero(comp_m)
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1

        # Align via NCC on edge/grayscale patch to match CatVTON's exact 3D placement
        dx, dy, ncc = _find_local_shift(src_gray, dst_gray, (x0, y0, x1, y1), max_shift=14)
        # Only accept NCC shift if correlation is reasonably strong, else keep exact geometric landmark placement
        if ncc < 0.25:
            dx, dy = 0, 0
        shifts.append((dx, dy, round(ncc, 3)))

        # Translate warped logo patch and mask cleanly by (dx, dy)
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        shifted_rgb = cv2.warpAffine(warped_prod_rgb, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        shifted_m = cv2.warpAffine(comp_m.astype(np.uint8) * 255, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0) > 127
        shifted_m &= ag & ~prot
        if shifted_m.sum() < 20:
            continue

        # Modulate transferred logo with smooth low-frequency 3D shading from result_rgb (preserves folds!)
        lab_sh = rgb_to_lab_d65(shifted_rgb)
        low_res_L = cv2.GaussianBlur(lab_res[:, :, 0].astype(np.float32), (25, 25), 7.0)
        low_med = float(np.median(low_res_L[shifted_m]))
        shading_rel = np.clip(low_res_L - low_med, -10.0, 10.0) * 0.55
        lab_sh[:, :, 0] = np.clip(lab_sh[:, :, 0] + shading_rel, 0.0, 100.0)
        shaded_logo_rgb = np.rint(np.clip(cv2.cvtColor(lab_sh.astype(np.float32), cv2.COLOR_LAB2RGB) * 255.0, 0.0, 255.0)).astype(np.uint8)

        # Crisp feather strictly on logo edge (3px) so text stays razor-sharp!
        alpha = cv2.GaussianBlur(shifted_m.astype(np.float32), (5, 5), 1.0)
        alpha = np.where(shifted_m, np.clip(alpha * blend_strength, 0.0, blend_strength), np.clip(alpha * blend_strength * 0.5, 0.0, blend_strength))
        alpha = np.where(prot | ~ag, 0.0, alpha)

        out_rgb = np.rint(
            shaded_logo_rgb.astype(np.float32) * alpha[:, :, None]
            + out_rgb.astype(np.float32) * (1.0 - alpha[:, :, None])
        ).astype(np.uint8)
        fused += 1

    out_rgb[prot] = result_rgb[prot]
    return out_rgb, {"applied": fused > 0, "components_fused": fused, "shifts": shifts}
