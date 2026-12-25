"""Stage 7: Comparative Image Compositing & CIELAB Lighting Harmonization."""
import cv2
import numpy as np

COMPOSITE_METHODS = (
    'hard', 'alpha', 'feather', 'gaussian', 'multiband', 'poisson', 'edge_aware'
)


def harmonize_lighting_lab(garment_rgb, garment_mask, person_rgb, person_ref_mask, strength=0.65):
    """Stage 7.2: Transfer low-frequency luminance shading from person torso in CIELAB
    while preserving garment hue/chroma (a, b) and avoiding logo/color shifts.
    """
    if strength <= 0.0 or not garment_mask.any() or not person_ref_mask.any():
        return garment_rgb.copy(), {'delta_L_mean': 0.0, 'delta_ab_mean': 0.0}

    g_lab = cv2.cvtColor(garment_rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    p_lab = cv2.cvtColor(person_rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)

    # Low-frequency illumination field on person's torso (normalized Gaussian convolution inside ref mask)
    ref_f = person_ref_mask.astype(np.float32)
    sigma = max(8.0, min(person_rgb.shape[:2]) / 24.0)
    num = cv2.GaussianBlur(p_lab[:, :, 0] * ref_f, (0, 0), sigma)
    den = np.maximum(cv2.GaussianBlur(ref_f, (0, 0), sigma), 1e-4)
    p_illum = num / den
    p_med = float(np.median(p_illum[person_ref_mask]))

    # Smooth relative shading modulation around 1.0 (clamped strictly to [0.84, 1.16] to preserve dark/light garment identity)
    rel_shade = np.clip(1.0 + strength * (p_illum - p_med) / 100.0, 0.84, 1.16)

    # Mild global exposure adaptation toward person ambient lighting (very gentle so white shirts stay white & black shirts stay black!)
    g_med = float(np.median(g_lab[garment_mask, 0]))
    ambient_shift = np.clip(0.10 * strength * (p_med - 65.0), -4.5, 4.5)

    out_lab = g_lab.copy()
    new_L = np.clip(g_lab[:, :, 0] * rel_shade + ambient_shift, 0.0, 100.0)
    out_lab[:, :, 0] = np.where(garment_mask, new_L, g_lab[:, :, 0])
    # Preserve a, b chromaticity untouched to guarantee color & logo fidelity!
    out_rgb = np.clip(cv2.cvtColor(out_lab, cv2.COLOR_LAB2RGB) * 255.0, 0, 255).astype(np.uint8)
    delta_L = float(np.abs(out_lab[garment_mask, 0] - g_lab[garment_mask, 0]).mean())
    return out_rgb, {'delta_L_mean': round(delta_L, 3), 'delta_ab_mean': 0.0, 'g_L_median': round(g_med, 2), 'p_L_median': round(p_med, 2)}


def _add_contact_shadow(base_rgb, garment_mask, protected_mask, strength=0.14):
    """Add subtle narrow contact shadow outside garment edges onto skin/inner shirt (never on face/hair)."""
    if strength <= 0.0 or not garment_mask.any():
        return base_rgb
    h, w = garment_mask.shape
    M = np.float32([[1, 0, 1.0], [0, 1, 2.5]])
    shifted = cv2.warpAffine(garment_mask.astype(np.float32), M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
    k = max(5, (int(round(min(h, w) / 95.0)) | 1))
    blur = cv2.GaussianBlur(shifted, (k, k), 0)
    shadow_band = np.clip(blur, 0.0, 1.0) * (~garment_mask) * (~protected_mask)
    out = np.clip(base_rgb.astype(np.float32) * (1.0 - strength * shadow_band[:, :, None]), 0, 255).astype(np.uint8)
    return out


def _multiband_blend(bg_rgb, fg_rgb, alpha_f, levels=4):
    """4-level Laplacian Pyramid Multi-band Blending."""
    h, w = bg_rgb.shape[:2]
    # Pad to multiple of 2^levels
    mult = 1 << levels
    ph = (mult - h % mult) % mult
    pw = (mult - w % mult) % mult
    A = cv2.copyMakeBorder(fg_rgb.astype(np.float32), 0, ph, 0, pw, cv2.BORDER_REFLECT)
    B = cv2.copyMakeBorder(bg_rgb.astype(np.float32), 0, ph, 0, pw, cv2.BORDER_REFLECT)
    M = cv2.copyMakeBorder(alpha_f.astype(np.float32), 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0.0)

    gA, gB, gM = [A], [B], [M]
    for _ in range(levels):
        gA.append(cv2.pyrDown(gA[-1]))
        gB.append(cv2.pyrDown(gB[-1]))
        gM.append(cv2.pyrDown(gM[-1]))

    lpA, lpB = [gA[-1]], [gB[-1]]
    for i in range(levels, 0, -1):
        lpA.append(gA[i - 1] - cv2.pyrUp(gA[i], dstsize=(gA[i - 1].shape[1], gA[i - 1].shape[0])))
        lpB.append(gB[i - 1] - cv2.pyrUp(gB[i], dstsize=(gB[i - 1].shape[1], gB[i - 1].shape[0])))

    LS = []
    for la, lb, gm in zip(lpA, lpB, reversed(gM)):
        LS.append(la * gm[:, :, None] + lb * (1.0 - gm[:, :, None]))

    cur = LS[0]
    for i in range(1, len(LS)):
        cur = cv2.pyrUp(cur, dstsize=(LS[i].shape[1], LS[i].shape[0])) + LS[i]
    return np.clip(cur[:h, :w], 0, 255).astype(np.uint8)


def composite_tryon(restored_bg_rgb, orig_person_rgb, warped_rgb, warped_alpha, masks,
                    method='edge_aware', harmonize_strength=0.65, shadow_strength=0.12):
    """Composite warped garment onto restored person image using chosen method + strict protected-region preservation."""
    if method not in COMPOSITE_METHODS:
        raise ValueError(f'Phương pháp ghép ảnh không hợp lệ: {method}')

    eff_mask = masks['new_garment_mask']
    prot = masks['protected_region_mask']
    ref_mask = masks['old_garment_mask'] if masks['old_garment_mask'].any() else eff_mask

    # Effective alpha zeroed strictly on protected regions (face, hair, hands)
    a_f = (warped_alpha.astype(np.float32) / 255.0) * (~prot).astype(np.float32)
    harm_info = {'delta_L_mean': 0.0, 'delta_ab_mean': 0.0}

    fg = warped_rgb
    bg = restored_bg_rgb
    if method == 'edge_aware':
        fg, harm_info = harmonize_lighting_lab(warped_rgb, eff_mask, orig_person_rgb, ref_mask, strength=harmonize_strength)
        bg = _add_contact_shadow(restored_bg_rgb, eff_mask, prot, strength=shadow_strength)

    if method == 'hard':
        out = bg.copy()
        out[eff_mask] = fg[eff_mask]
    elif method == 'alpha':
        out = np.clip(fg.astype(np.float32) * a_f[:, :, None] + bg.astype(np.float32) * (1.0 - a_f[:, :, None]), 0, 255).astype(np.uint8)
    elif method == 'feather':
        dist = cv2.distanceTransform(eff_mask.astype(np.uint8), cv2.DIST_L2, 3)
        fa = np.clip(dist / 3.0, 0.0, 1.0) * (~prot).astype(np.float32)
        out = np.clip(fg.astype(np.float32) * fa[:, :, None] + bg.astype(np.float32) * (1.0 - fa[:, :, None]), 0, 255).astype(np.uint8)
    elif method == 'gaussian':
        ga = cv2.GaussianBlur(eff_mask.astype(np.float32), (7, 7), 1.6) * (~prot).astype(np.float32)
        out = np.clip(fg.astype(np.float32) * ga[:, :, None] + bg.astype(np.float32) * (1.0 - ga[:, :, None]), 0, 255).astype(np.uint8)
    elif method == 'multiband':
        out = _multiband_blend(bg, fg, a_f, levels=4)
    elif method == 'poisson':
        ys, xs = np.nonzero(eff_mask)
        if len(ys) > 10 and ys.min() > 2 and xs.min() > 2 and ys.max() < bg.shape[0] - 3 and xs.max() < bg.shape[1] - 3:
            center = (int((xs.min() + xs.max()) // 2), int((ys.min() + ys.max()) // 2))
            try:
                p_bgr = cv2.seamlessClone(
                    cv2.cvtColor(fg, cv2.COLOR_RGB2BGR),
                    cv2.cvtColor(bg, cv2.COLOR_RGB2BGR),
                    (eff_mask.astype(np.uint8) * 255),
                    center,
                    cv2.NORMAL_CLONE,
                )
                out = cv2.cvtColor(p_bgr, cv2.COLOR_BGR2RGB)
            except cv2.error:
                out = np.clip(fg.astype(np.float32) * a_f[:, :, None] + bg.astype(np.float32) * (1.0 - a_f[:, :, None]), 0, 255).astype(np.uint8)
        else:
            out = np.clip(fg.astype(np.float32) * a_f[:, :, None] + bg.astype(np.float32) * (1.0 - a_f[:, :, None]), 0, 255).astype(np.uint8)
    else:  # edge_aware
        # Crisp interior + 1.5-px edge-aware feather transition (no over-blurring!)
        dist = cv2.distanceTransform(eff_mask.astype(np.uint8), cv2.DIST_L2, 3)
        ea = np.minimum(a_f, np.clip(dist / 2.0, 0.0, 1.0)) * (~prot).astype(np.float32)
        out = np.clip(fg.astype(np.float32) * ea[:, :, None] + bg.astype(np.float32) * (1.0 - ea[:, :, None]), 0, 255).astype(np.uint8)

    # Strict identity & non-tryon preservation: protected regions & untouched exterior = exact 0 error!
    out[prot] = orig_person_rgb[prot]
    protected_max_diff = int(np.abs(out[prot].astype(np.int16) - orig_person_rgb[prot].astype(np.int16)).max()) if prot.any() else 0

    # Quantitative compositing quality metrics (unpaired)
    # 1. Garment color fidelity (Lab DeltaE between warped source garment and final composited garment region)
    g_lab_orig = cv2.cvtColor(warped_rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    g_lab_final = cv2.cvtColor(out.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    inner_g = cv2.erode(eff_mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if inner_g.any():
        color_deltaE = float(np.linalg.norm(g_lab_final[inner_g] - g_lab_orig[inner_g], axis=1).mean())
        chroma_deltaE = float(np.linalg.norm(g_lab_final[inner_g, 1:] - g_lab_orig[inner_g, 1:], axis=1).mean())
    else:
        color_deltaE, chroma_deltaE = 0.0, 0.0

    # 2. Seam smoothness: mean gradient magnitude along 2px seam ring
    seam = (cv2.dilate(eff_mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~eff_mask
    gray_out = cv2.cvtColor(out, cv2.COLOR_RGB2GRAY).astype(np.float32)
    grad_out = np.hypot(cv2.Sobel(gray_out, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray_out, cv2.CV_32F, 0, 1, ksize=3))
    seam_grad = float(grad_out[seam].mean()) if seam.any() else 0.0

    # 3. Untouched exterior preservation (outside new_garment | inpaint_mask | shadow halo)
    touched = cv2.dilate((eff_mask | masks['inpaint_mask']).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    ext = ~touched
    ext_changed_frac = float((np.abs(out[ext].astype(np.int16) - orig_person_rgb[ext].astype(np.int16)).max(axis=1) > 0).mean()) if ext.any() else 0.0

    return out, {
        'method': method,
        'harmonization': harm_info,
        'protected_max_abs_diff': protected_max_diff,
        'garment_color_deltaE': round(color_deltaE, 3),
        'garment_chroma_deltaE': round(chroma_deltaE, 3),
        'seam_gradient_mean': round(seam_grad, 2),
        'exterior_changed_frac': round(ext_changed_frac, 5),
    }
