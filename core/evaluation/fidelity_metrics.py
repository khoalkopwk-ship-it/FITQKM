"""Stage 5 Evaluation Metrics: CIEDE2000 (Delta E 2000), Hue/Sat/Lum Drift, Logo Preservation, Pattern Consistency & Rubric.

Strictly computes metrics on aligned garment regions (excluding background, occlusions, and boundary feathers).
Never conflates all metrics into a single opaque accuracy score.
"""
import cv2
import numpy as np


def rgb_to_lab_d65(rgb: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB image/pixels to true CIE L*a*b* (L in [0,100], a,b in [-128,127])."""
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    if arr.ndim == 2:
        lab = cv2.cvtColor(arr[None, :, :], cv2.COLOR_RGB2LAB)[0]
    else:
        lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
    return lab.astype(np.float64)


def ciede2000(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """Exact vectorised CIEDE2000 (Delta E 2000) color difference formula (Sharma et al., 2005)."""
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]

    C1 = np.sqrt(a1 * a1 + b1 * b1)
    C2 = np.sqrt(a2 * a2 + b2 * b2)
    C_bar = 0.5 * (C1 + C2)
    C_bar7 = C_bar ** 7
    G = 0.5 * (1.0 - np.sqrt(C_bar7 / (C_bar7 + 25.0 ** 7 + 1e-12)))

    a1p = (1.0 + G) * a1
    a2p = (1.0 + G) * a2
    C1p = np.sqrt(a1p * a1p + b1 * b1)
    C2p = np.sqrt(a2p * a2p + b2 * b2)

    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0

    dLp = L2 - L1
    dCp = C2p - C1p

    dhp_raw = h2p - h1p
    dhp = np.where(
        (C1p * C2p) == 0.0,
        0.0,
        np.where(
            np.abs(dhp_raw) <= 180.0,
            dhp_raw,
            np.where(dhp_raw > 180.0, dhp_raw - 360.0, dhp_raw + 360.0),
        ),
    )
    dHp = 2.0 * np.sqrt(np.maximum(C1p * C2p, 0.0)) * np.sin(np.radians(dhp / 2.0))

    L_bar_p = 0.5 * (L1 + L2)
    C_bar_p = 0.5 * (C1p + C2p)
    h_sum = h1p + h2p
    h_bar_p = np.where(
        (C1p * C2p) == 0.0,
        h_sum,
        np.where(
            np.abs(h1p - h2p) <= 180.0,
            0.5 * h_sum,
            np.where(h_sum < 360.0, 0.5 * (h_sum + 360.0), 0.5 * (h_sum - 360.0)),
        ),
    )

    T = (
        1.0
        - 0.17 * np.cos(np.radians(h_bar_p - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * h_bar_p))
        + 0.32 * np.cos(np.radians(3.0 * h_bar_p + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * h_bar_p - 63.0))
    )
    d_theta = 30.0 * np.exp(-(((h_bar_p - 275.0) / 25.0) ** 2))
    C_bar_p7 = C_bar_p ** 7
    RC = 2.0 * np.sqrt(C_bar_p7 / (C_bar_p7 + 25.0 ** 7 + 1e-12))
    L50_sq = (L_bar_p - 50.0) ** 2
    SL = 1.0 + (0.015 * L50_sq) / np.sqrt(20.0 + L50_sq)
    SC = 1.0 + 0.045 * C_bar_p
    SH = 1.0 + 0.015 * C_bar_p * T
    RT = -np.sin(np.radians(2.0 * d_theta)) * RC

    term_L = dLp / SL
    term_C = dCp / SC
    term_H = dHp / SH
    de00 = np.sqrt(np.maximum(term_L ** 2 + term_C ** 2 + term_H ** 2 + RT * term_C * term_H, 0.0))
    return de00


def compute_ssim_patch(img1_rgb: np.ndarray, img2_rgb: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Compute structural similarity (SSIM) on aligned RGB patches (grayscale luminance + contrast)."""
    g1 = cv2.cvtColor(img1_rgb, cv2.COLOR_RGB2GRAY).astype(np.float64)
    g2 = cv2.cvtColor(img2_rgb, cv2.COLOR_RGB2GRAY).astype(np.float64)
    if g1.shape != g2.shape:
        g2 = cv2.resize(g2, (g1.shape[1], g1.shape[0]), interpolation=cv2.INTER_AREA)
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu1 = cv2.GaussianBlur(g1, (7, 7), 1.5)
    mu2 = cv2.GaussianBlur(g2, (7, 7), 1.5)
    sig1_sq = np.maximum(cv2.GaussianBlur(g1 * g1, (7, 7), 1.5) - mu1 * mu1, 0.0)
    sig2_sq = np.maximum(cv2.GaussianBlur(g2 * g2, (7, 7), 1.5) - mu2 * mu2, 0.0)
    sig12 = cv2.GaussianBlur(g1 * g2, (7, 7), 1.5) - mu1 * mu2
    num = (2.0 * mu1 * mu2 + C1) * (2.0 * sig12 + C2)
    den = (mu1 * mu1 + mu2 * mu2 + C1) * (sig1_sq + sig2_sq + C2)
    ssim_map = num / np.maximum(den, 1e-8)
    if mask is not None and np.any(mask):
        return float(np.clip(ssim_map[mask].mean(), 0.0, 1.0))
    return float(np.clip(ssim_map.mean(), 0.0, 1.0))


def evaluate_color_fidelity(
    warped_prod_rgb: np.ndarray,
    warped_prod_mask: np.ndarray,
    result_rgb: np.ndarray,
    protected_mask: np.ndarray | None = None,
    logo_mask_warped: np.ndarray | None = None,
) -> dict:
    """Section 7.2: Evaluate color accuracy on aligned interior garment region (excluding borders/occlusions/background)."""
    m = np.asarray(warped_prod_mask, dtype=bool).copy()
    if protected_mask is not None:
        m &= ~np.asarray(protected_mask, dtype=bool)
    # Erode by 6 px to exclude boundary blending feathers
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    interior = cv2.erode(m.astype(np.uint8), k) > 0
    if interior.sum() < 80:
        interior = m
    if interior.sum() < 20:
        return {
            "delta_e2000_median": 99.0, "delta_e2000_p90": 99.0, "delta_e2000_mean": 99.0,
            "chroma_de2000_median": 99.0, "hue_diff_deg": 99.0, "sat_diff": 99.0,
            "lum_diff": 99.0, "out_of_tol_frac": 1.0, "valid_pixels": 0,
        }

    # Evaluate fabric color excluding localized logo pixels if supplied
    fabric_m = interior & (~logo_mask_warped) if (logo_mask_warped is not None and (interior & ~logo_mask_warped).sum() >= 80) else interior

    lab_src = rgb_to_lab_d65(warped_prod_rgb)
    lab_res = rgb_to_lab_d65(result_rgb)

    # Full CIEDE2000 (pixel-aligned) AND global fabric median CIEDE2000 (robust to 3D fold shifts)
    src_px = lab_src[fabric_m]
    res_px = lab_res[fabric_m]
    de_all = ciede2000(src_px, res_px)

    # Chroma-only CIEDE2000 (setting L_res = L_src to isolate pure color shift from legitimate 3D lighting/folds!)
    res_px_lmatched = res_px.copy()
    res_px_lmatched[:, 0] = src_px[:, 0]
    de_chroma = ciede2000(src_px, res_px_lmatched)

    # Median fabric swatch CIEDE2000 (measures true overall garment color shift regardless of fold positions)
    med_src = np.median(src_px, axis=0)
    med_res = np.median(res_px, axis=0)
    de_swatch = float(ciede2000(med_src, med_res))

    # HSV hue & saturation differences
    hsv_src = cv2.cvtColor(warped_prod_rgb, cv2.COLOR_RGB2HSV)[fabric_m].astype(np.float64)
    hsv_res = cv2.cvtColor(result_rgb, cv2.COLOR_RGB2HSV)[fabric_m].astype(np.float64)
    dh = np.abs(hsv_res[:, 0] - hsv_src[:, 0]) * 2.0  # OpenCV H in [0,180] -> degrees
    dh = np.minimum(dh, 360.0 - dh)
    # Ignore hue diff on achromatic pixels (S < 20)
    chrom_sel = (hsv_src[:, 1] >= 25.0)
    hue_diff = float(np.median(dh[chrom_sel])) if chrom_sel.any() else 0.0
    sat_diff = float(np.median(np.abs(hsv_res[:, 1] - hsv_src[:, 1]))) / 255.0
    lum_diff = float(np.median(np.abs(res_px[:, 0] - src_px[:, 0])))

    return {
        "delta_e2000_swatch": round(de_swatch, 3),
        "delta_e2000_median": round(float(np.median(de_all)), 3),
        "delta_e2000_p90": round(float(np.percentile(de_all, 90)), 3),
        "delta_e2000_mean": round(float(np.mean(de_all)), 3),
        "chroma_de2000_median": round(float(np.median(de_chroma)), 3),
        "hue_diff_deg": round(hue_diff, 2),
        "sat_diff": round(sat_diff, 4),
        "lum_diff": round(lum_diff, 2),
        "out_of_tol_frac": round(float((de_all > 6.0).mean()), 4),
        "valid_pixels": int(fabric_m.sum()),
    }


def evaluate_logo_preservation(
    warped_prod_rgb: np.ndarray,
    warped_logo_mask: np.ndarray,
    result_rgb: np.ndarray,
) -> dict:
    """Section 7.3: Evaluate aligned logo SSIM, ORB feature match ratio, logo color ΔE2000, and high-freq sharpness."""
    m = np.asarray(warped_logo_mask, dtype=bool)
    if m.sum() < 40:
        return {"applicable": False, "logo_ssim": None, "orb_match_ratio": None, "logo_de2000": None, "edge_retention": None}

    ys, xs = np.nonzero(m)
    pad = 8
    h, w = m.shape
    y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1)
    x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)

    p_src = warped_prod_rgb[y0:y1, x0:x1]
    p_res = result_rgb[y0:y1, x0:x1]
    p_m = m[y0:y1, x0:x1]

    ssim_val = compute_ssim_patch(p_src, p_res, mask=p_m)
    lab_s = rgb_to_lab_d65(p_src)[p_m]
    lab_r = rgb_to_lab_d65(p_res)[p_m]
    logo_de = float(np.median(ciede2000(lab_s, lab_r)))

    # High-frequency gradient energy retention inside logo region
    gs = cv2.cvtColor(p_src, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gr = cv2.cvtColor(p_res, cv2.COLOR_RGB2GRAY).astype(np.float32)
    es = float(np.hypot(cv2.Sobel(gs, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gs, cv2.CV_32F, 0, 1, ksize=3))[p_m].mean())
    er = float(np.hypot(cv2.Sobel(gr, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gr, cv2.CV_32F, 0, 1, ksize=3))[p_m].mean())
    edge_ret = float(np.clip(er / max(1.0, es), 0.0, 1.5))

    # ORB feature matching on upscaled patch (so small logos have enough keypoints)
    scale = max(1, int(round(160 / max(1, min(p_src.shape[:2])))))
    up_s = cv2.resize(gs.astype(np.uint8), (p_src.shape[1] * scale, p_src.shape[0] * scale), interpolation=cv2.INTER_CUBIC)
    up_r = cv2.resize(gr.astype(np.uint8), (p_res.shape[1] * scale, p_res.shape[0] * scale), interpolation=cv2.INTER_CUBIC)
    orb = cv2.ORB_create(nfeatures=250, edgeThreshold=8, patchSize=15)
    kp1, des1 = orb.detectAndCompute(up_s, None)
    kp2, des2 = orb.detectAndCompute(up_r, None)
    match_ratio = 0.0
    if des1 is not None and des2 is not None and len(kp1) >= 4 and len(kp2) >= 4:
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = bf.match(des1, des2)
        good = [mt for mt in matches if mt.distance <= 52]
        match_ratio = float(len(good) / max(1, min(len(kp1), len(kp2))))

    return {
        "applicable": True,
        "logo_pixels": int(m.sum()),
        "logo_ssim": round(ssim_val, 4),
        "orb_match_ratio": round(match_ratio, 4),
        "logo_de2000": round(logo_de, 3),
        "edge_retention": round(edge_ret, 4),
    }


def evaluate_pattern_preservation(
    warped_prod_rgb: np.ndarray,
    warped_prod_mask: np.ndarray,
    result_rgb: np.ndarray,
    protected_mask: np.ndarray | None = None,
) -> dict:
    """Section 7.4: Pattern/texture SSIM, directional edge preservation (plaid/stripes), and texture consistency."""
    m = np.asarray(warped_prod_mask, dtype=bool).copy()
    if protected_mask is not None:
        m &= ~np.asarray(protected_mask, dtype=bool)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    interior = cv2.erode(m.astype(np.uint8), k) > 0
    if interior.sum() < 100:
        interior = m
    if interior.sum() < 40:
        return {"pattern_ssim": 0.0, "edge_preservation": 0.0, "texture_consistency": 0.0}

    ys, xs = np.nonzero(interior)
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    p_s = warped_prod_rgb[y0:y1, x0:x1]
    p_r = result_rgb[y0:y1, x0:x1]
    p_m = interior[y0:y1, x0:x1]

    ssim_v = compute_ssim_patch(p_s, p_r, mask=p_m)
    gs = cv2.cvtColor(p_s, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gr = cv2.cvtColor(p_r, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx_s, gy_s = np.abs(cv2.Sobel(gs, cv2.CV_32F, 1, 0, ksize=3)), np.abs(cv2.Sobel(gs, cv2.CV_32F, 0, 1, ksize=3))
    gx_r, gy_r = np.abs(cv2.Sobel(gr, cv2.CV_32F, 1, 0, ksize=3)), np.abs(cv2.Sobel(gr, cv2.CV_32F, 0, 1, ksize=3))

    # Normalized correlation of edge magnitude maps + directional ratio consistency
    mag_s = np.hypot(gx_s, gy_s)[p_m]
    mag_r = np.hypot(gx_r, gy_r)[p_m]
    if mag_s.std() > 1e-4 and mag_r.std() > 1e-4:
        edge_corr = float(np.clip(np.corrcoef(mag_s, mag_r)[0, 1], 0.0, 1.0))
    else:
        edge_corr = 1.0 - min(1.0, abs(float(mag_s.mean() - mag_r.mean())) / 25.0)

    # Local texture energy ratio (checks whether plaid/stripes were wiped smooth)
    tex_ratio = float(min(mag_r.mean(), mag_s.mean()) / max(1.0, max(mag_r.mean(), mag_s.mean())))
    return {
        "pattern_ssim": round(ssim_v, 4),
        "edge_preservation": round(edge_corr, 4),
        "texture_consistency": round(tex_ratio, 4),
    }


def evaluate_gile_sleeve_leakage(
    person_rgb: np.ndarray,
    result_rgb: np.ndarray,
    human,
    wear_mode: str = "layer",
) -> dict:
    """Detect whether a sleeveless gile erroneously painted fake sleeves over the wearer's upper/lower arms."""
    h, w = person_rgb.shape[:2]
    kps = human.pose.get("keypoints", {})
    ls, rs = kps["left_shoulder"], kps["right_shoulder"]
    le, re = kps["left_elbow"], kps["right_elbow"]
    sh_w = max(20.0, float(np.hypot(ls["x"] - rs["x"], ls["y"] - rs["y"])))

    # Outer upper-arm sleeve band (strictly outside torso shoulder line)
    arm_band = np.zeros((h, w), dtype=np.uint8)
    r_line = max(8, int(round(0.14 * sh_w)))
    for sh, el, sign in [(ls, le, 1.0), (rs, re, -1.0)]:
        # Shift start slightly outward past shoulder joint so torso vest edge isn't penalized
        sx = int(round(sh["x"] + sign * 0.14 * sh_w))
        sy = int(round(sh["y"] + 0.14 * (el["y"] - sh["y"])))
        ex = int(round(el["x"]))
        ey = int(round(el["y"]))
        cv2.line(arm_band, (sx, sy), (ex, ey), 1, r_line * 2)
    arm_m = (arm_band > 0)
    if not arm_m.any():
        return {"sleeve_change_frac": 0.0, "sleeve_mean_de": 0.0, "fake_sleeve_detected": False}

    diff = np.linalg.norm(result_rgb[arm_m].astype(np.float32) - person_rgb[arm_m].astype(np.float32), axis=1)
    if wear_mode == "layer":
        # In Layer Mode, inner shirt sleeves / bare arms MUST remain unchanged!
        changed_frac = float((diff > 22.0).mean())
        return {
            "sleeve_change_frac": round(changed_frac, 4),
            "sleeve_mean_rgb_diff": round(float(diff.mean()), 2),
            "fake_sleeve_detected": bool(changed_frac > 0.18),
        }
    else:
        # In direct Replace Mode, arms should resemble skin or background, NOT vest fabric
        lab_res = rgb_to_lab_d65(result_rgb)[arm_m]
        d_skin = np.linalg.norm(lab_res - human.skin_lab_median.reshape(1, 3), axis=1)
        non_skin_changed = float(((diff > 28.0) & (d_skin > 22.0)).mean())
        return {
            "sleeve_change_frac": round(non_skin_changed, 4),
            "sleeve_mean_rgb_diff": round(float(diff.mean()), 2),
            "fake_sleeve_detected": bool(non_skin_changed > 0.35),
        }
