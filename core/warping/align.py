"""Stage 5: Invertible Coordinate Transforms & Comparative Garment Warping (Similarity, Affine, Piecewise Affine, Regularized TPS)."""
from dataclasses import dataclass
import cv2
import numpy as np

WARP_METHODS = ('similarity', 'affine', 'piecewise_affine', 'tps')

# Anatomical triangles for sleeved garments (indices into matched canonical points)
SLEEVED_TRIANGLES = [
    ('neck_left', 'neck_center', 'armpit_left'),
    ('neck_right', 'neck_center', 'armpit_right'),
    ('neck_center', 'armpit_left', 'armpit_right'),
    ('neck_left', 'shoulder_left', 'armpit_left'),
    ('neck_right', 'shoulder_right', 'armpit_right'),
    ('armpit_left', 'armpit_right', 'hem_left'),
    ('armpit_right', 'hem_right', 'hem_left'),
    ('shoulder_left', 'cuff_left_outer', 'armpit_left'),
    ('cuff_left_outer', 'cuff_left_inner', 'armpit_left'),
    ('shoulder_right', 'cuff_right_outer', 'armpit_right'),
    ('cuff_right_outer', 'cuff_right_inner', 'armpit_right'),
]

SLEEVELESS_TRIANGLES = [
    ('neck_left', 'neck_center', 'armpit_left'),
    ('neck_right', 'neck_center', 'armpit_right'),
    ('neck_center', 'armpit_left', 'armpit_right'),
    ('neck_left', 'shoulder_left', 'armpit_left'),
    ('neck_right', 'shoulder_right', 'armpit_right'),
    ('armpit_left', 'armpit_right', 'hem_left'),
    ('armpit_right', 'hem_right', 'hem_left'),
]


@dataclass
class CoordTransform:
    """Invertible mapping between original image coords, crop coords, and normalized [0,1] bbox coords."""
    bbox: tuple  # (x0, y0, x1, y1)

    def orig_to_crop(self, pts):
        p = np.asarray(pts, dtype=np.float64)
        return p - np.array([self.bbox[0], self.bbox[1]], dtype=np.float64)

    def crop_to_orig(self, pts):
        p = np.asarray(pts, dtype=np.float64)
        return p + np.array([self.bbox[0], self.bbox[1]], dtype=np.float64)

    def orig_to_norm(self, pts):
        x0, y0, x1, y1 = self.bbox
        bw, bh = max(1e-6, float(x1 - x0)), max(1e-6, float(y1 - y0))
        p = np.asarray(pts, dtype=np.float64)
        return (p - np.array([x0, y0])) / np.array([bw, bh])

    def norm_to_orig(self, pts):
        x0, y0, x1, y1 = self.bbox
        bw, bh = max(1e-6, float(x1 - x0)), max(1e-6, float(y1 - y0))
        p = np.asarray(pts, dtype=np.float64)
        return p * np.array([bw, bh]) + np.array([x0, y0])


def _matched_pairs(src_lm, dst_lm):
    keys = [k for k in src_lm if k in dst_lm and src_lm[k] is not None and dst_lm[k] is not None
            and k not in ('neck_front_bottom', 'neck_back_top')]
    src = np.array([src_lm[k] for k in keys], dtype=np.float64)
    dst = np.array([dst_lm[k] for k in keys], dtype=np.float64)
    return keys, src, dst


def _tps_kernel(r2):
    return r2 * np.log(np.maximum(r2, 1e-12))


def _fit_tps(dst_pts, src_pts, reg=0.08):
    """Fit scale-invariant regularized inverse TPS in normalized coordinates [0, 1]."""
    d_mean = dst_pts.mean(axis=0)
    d_scale = max(1.0, float(np.linalg.norm(dst_pts - d_mean, axis=1).mean()))
    s_mean = src_pts.mean(axis=0)
    s_scale = max(1.0, float(np.linalg.norm(src_pts - s_mean, axis=1).mean()))
    dn = (dst_pts - d_mean) / d_scale
    sn = (src_pts - s_mean) / s_scale

    n = len(dn)
    diff = dn[:, None, :] - dn[None, :, :]
    r2 = (diff ** 2).sum(axis=2)
    K = _tps_kernel(r2) + reg * np.eye(n)
    P = np.hstack([np.ones((n, 1)), dn])
    L = np.zeros((n + 3, n + 3), dtype=np.float64)
    L[:n, :n] = K
    L[:n, n:] = P
    L[n:, :n] = P.T
    rhs = np.zeros((n + 3, 2), dtype=np.float64)
    rhs[:n] = sn
    w = np.linalg.lstsq(L, rhs, rcond=None)[0]
    return w, dn, d_mean, d_scale, s_mean, s_scale


def _eval_tps_grid(tps_state, target_shape, stride=4):
    weights, dn, d_mean, d_scale, s_mean, s_scale = tps_state
    h, w = target_shape
    gh = max(2, (h + stride - 1) // stride + 1)
    gw = max(2, (w + stride - 1) // stride + 1)
    ys = np.linspace(0, h - 1, gh, dtype=np.float64)
    xs = np.linspace(0, w - 1, gw, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys)
    grid = (np.stack([gx.ravel(), gy.ravel()], axis=1) - d_mean) / d_scale
    n = len(dn)
    diff = grid[:, None, :] - dn[None, :, :]
    K = _tps_kernel((diff ** 2).sum(axis=2))
    P = np.hstack([np.ones((len(grid), 1)), grid])
    mapped = (K @ weights[:n] + P @ weights[n:]) * s_scale + s_mean
    mx_small = mapped[:, 0].reshape(gh, gw).astype(np.float32)
    my_small = mapped[:, 1].reshape(gh, gw).astype(np.float32)
    map_x = cv2.resize(mx_small, (w, h), interpolation=cv2.INTER_LINEAR)
    map_y = cv2.resize(my_small, (w, h), interpolation=cv2.INTER_LINEAR)
    return map_x, map_y


def _piecewise_affine_maps(src_lm, dst_lm, target_shape, sleeveless=False):
    """Build clean non-ghosting inverse pixel map (target -> source) via anatomical triangulation."""
    h, w = target_shape
    # Initialize outside-mesh pixels to -10 (out-of-bounds -> alpha=0, NEVER ghosting a duplicate sleeve!)
    map_x = np.full((h, w), -10.0, dtype=np.float32)
    map_y = np.full((h, w), -10.0, dtype=np.float32)
    covered = np.zeros((h, w), dtype=bool)

    triangles = SLEEVELESS_TRIANGLES if sleeveless else SLEEVED_TRIANGLES
    flipped_triangles = 0
    valid_triangles = 0

    for a, b, c in triangles:
        if any(k not in src_lm or k not in dst_lm or src_lm[k] is None or dst_lm[k] is None for k in (a, b, c)):
            continue
        s_tri = np.array([src_lm[a], src_lm[b], src_lm[c]], dtype=np.float32)
        d_tri = np.array([dst_lm[a], dst_lm[b], dst_lm[c]], dtype=np.float32)
        v1s, v2s = s_tri[1] - s_tri[0], s_tri[2] - s_tri[0]
        v1d, v2d = d_tri[1] - d_tri[0], d_tri[2] - d_tri[0]
        area_s = float(v1s[0] * v2s[1] - v1s[1] * v2s[0])
        area_d = float(v1d[0] * v2d[1] - v1d[1] * v2d[0])
        if abs(area_s) < 5.0 or abs(area_d) < 5.0:
            continue
        if area_s * area_d < 0:
            flipped_triangles += 1
            continue
        valid_triangles += 1
        # Tiny 1.5% expansion only to seal 1-px subpixel seams between adjacent triangles
        d_cent = d_tri.mean(axis=0)
        d_exp = d_cent + (d_tri - d_cent) * 1.03

        x0 = max(0, int(np.floor(d_exp[:, 0].min())))
        x1 = min(w - 1, int(np.ceil(d_exp[:, 0].max())))
        y0 = max(0, int(np.floor(d_exp[:, 1].min())))
        y1 = min(h - 1, int(np.ceil(d_exp[:, 1].max())))
        if x1 <= x0 or y1 <= y0:
            continue
        tri_mask = np.zeros((y1 - y0 + 1, x1 - x0 + 1), dtype=np.uint8)
        pts_local = np.rint(d_exp - np.array([x0, y0], dtype=np.float32)).astype(np.int32)
        cv2.fillConvexPoly(tri_mask, pts_local, 1)
        A = cv2.getAffineTransform(d_tri, s_tri)
        lx, ly = np.meshgrid(np.arange(x0, x1 + 1, dtype=np.float32), np.arange(y0, y1 + 1, dtype=np.float32))
        sel = tri_mask > 0
        map_x[y0:y1 + 1, x0:x1 + 1][sel] = (A[0, 0] * lx + A[0, 1] * ly + A[0, 2])[sel]
        map_y[y0:y1 + 1, x0:x1 + 1][sel] = (A[1, 0] * lx + A[1, 1] * ly + A[1, 2])[sel]
        covered[y0:y1 + 1, x0:x1 + 1][sel] = True

    return map_x, map_y, valid_triangles, flipped_triangles


def compute_warp_diagnostics(map_x, map_y, warped_mask, src_lm, dst_lm):
    """Compute Stage 5.4 Jacobian determinant, fold rate, stretch ratio, and landmark alignment error."""
    # Jacobian of inverse map (target -> source): det > 0 preserves orientation, det <= 0 indicates fold/flip
    dx_dx = cv2.Sobel(map_x, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    dx_dy = cv2.Sobel(map_x, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    dy_dx = cv2.Sobel(map_y, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    dy_dy = cv2.Sobel(map_y, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    det = dx_dx * dy_dy - dx_dy * dy_dx

    m = warped_mask > 0
    if m.any():
        det_m = det[m]
        fold_rate = float((det_m <= 0).mean())
        det_median = float(np.median(det_m))
        det_min = float(np.percentile(det_m, 1))
        # Anisotropy / stretch distortion via singular values ratio approximation
        fro2 = (dx_dx[m] ** 2 + dx_dy[m] ** 2 + dy_dx[m] ** 2 + dy_dy[m] ** 2)
        stretch_ratio = float(np.median(fro2 / np.maximum(2.0 * np.abs(det_m), 1e-4)))
    else:
        fold_rate, det_median, det_min, stretch_ratio = 1.0, 0.0, 0.0, 99.0

    # Landmark alignment error: evaluate map(dst_lm) vs src_lm (in target-scaled pixels)
    keys, src_pts, dst_pts = _matched_pairs(src_lm, dst_lm)
    h, w = map_x.shape
    errs = []
    for s_pt, d_pt in zip(src_pts, dst_pts):
        x = int(np.clip(round(d_pt[0]), 0, w - 1))
        y = int(np.clip(round(d_pt[1]), 0, h - 1))
        mapped_src = np.array([map_x[y, x], map_y[y, x]], dtype=np.float64)
        errs.append(float(np.linalg.norm(mapped_src - s_pt)))
    mean_err = float(np.mean(errs)) if errs else 0.0
    # Normalize by product shoulder width
    sh_w = float(np.hypot(src_lm['shoulder_right'][0] - src_lm['shoulder_left'][0],
                          src_lm['shoulder_right'][1] - src_lm['shoulder_left'][1])) if src_lm.get('shoulder_left') and src_lm.get('shoulder_right') else 100.0
    return {
        'landmark_error_px': round(mean_err, 2),
        'landmark_nme': round(mean_err / max(10.0, sh_w), 4),
        'jacobian_median': round(det_median, 4),
        'jacobian_p01': round(det_min, 4),
        'fold_rate': round(fold_rate, 5),
        'anisotropy_stretch': round(stretch_ratio, 3),
    }


def warp_garment(product_rgb, product_alpha, src_analysis, target_anchors, target_shape,
                 method='tps', wear_mode=None, tps_reg=35.0):
    """Warp product garment RGBA to target person coordinates using selected geometric method.
    Removes inner_back_collar in Replace Mode and opens front_opening in Layer Mode.
    """
    if method not in WARP_METHODS:
        raise ValueError(f'Phương pháp warp không hợp lệ: {method}')
    h, w = target_shape[:2]
    src_lm = src_analysis.landmarks
    mode = wear_mode or src_analysis.wear_mode
    keys, src_pts, dst_pts = _matched_pairs(src_lm, target_anchors)
    if len(keys) < 4:
        raise ValueError('Không đủ điểm mốc tương ứng (>=4) để biến dạng áo.')

    # Prepare effective alpha: hide inner back collar (so real neck shows) & front opening in Layer Mode
    eff_alpha = product_alpha.astype(np.float32).copy() / 255.0
    reg = src_analysis.semantic_regions
    if 'inner_back_collar' in reg and reg['inner_back_collar'].any():
        collar_cut = cv2.GaussianBlur(reg['inner_back_collar'].astype(np.float32), (5, 5), 1.2)
        eff_alpha = eff_alpha * (1.0 - collar_cut)
    if mode == 'layer' and 'front_opening' in reg and reg['front_opening'].any():
        open_cut = cv2.GaussianBlur(reg['front_opening'].astype(np.float32), (7, 7), 1.6)
        eff_alpha = eff_alpha * (1.0 - open_cut)

    # Premultiplied RGB to avoid white background halo during bilinear resampling!
    premul = product_rgb.astype(np.float32) * eff_alpha[:, :, None]

    flipped_tri = 0
    valid_tri = 0
    if method == 'similarity':
        M_inv, _ = cv2.estimateAffinePartial2D(dst_pts.astype(np.float32), src_pts.astype(np.float32), method=cv2.LMEDS)
        if M_inv is None:
            M_inv = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)
        yy, xx = np.indices((h, w), dtype=np.float32)
        map_x = M_inv[0, 0] * xx + M_inv[0, 1] * yy + M_inv[0, 2]
        map_y = M_inv[1, 0] * xx + M_inv[1, 1] * yy + M_inv[1, 2]
    elif method == 'affine':
        M_inv, _ = cv2.estimateAffine2D(dst_pts.astype(np.float32), src_pts.astype(np.float32), method=cv2.LMEDS)
        if M_inv is None:
            M_inv = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)
        yy, xx = np.indices((h, w), dtype=np.float32)
        map_x = M_inv[0, 0] * xx + M_inv[0, 1] * yy + M_inv[0, 2]
        map_y = M_inv[1, 0] * xx + M_inv[1, 1] * yy + M_inv[1, 2]
    elif method == 'piecewise_affine':
        map_x, map_y, valid_tri, flipped_tri = _piecewise_affine_maps(
            src_lm, target_anchors, (h, w), sleeveless=(src_analysis.sleeve_type == 'sleeveless')
        )
    else:  # normalized regularized TPS (scale-invariant reg=0.12 prevents folding!)
        tps_state = _fit_tps(dst_pts, src_pts, reg=0.12)
        map_x, map_y = _eval_tps_grid(tps_state, (h, w), stride=4)

    map_x = np.ascontiguousarray(map_x, dtype=np.float32)
    map_y = np.ascontiguousarray(map_y, dtype=np.float32)
    warped_premul = cv2.remap(premul, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    warped_alpha_f = cv2.remap(eff_alpha, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    warped_alpha_f = np.clip(warped_alpha_f, 0.0, 1.0)
    safe_a = np.maximum(warped_alpha_f[:, :, None], 1e-4)
    warped_rgb = np.where(warped_alpha_f[:, :, None] > 0.02, np.clip(warped_premul / safe_a, 0, 255), 0).astype(np.uint8)
    warped_alpha = np.rint(warped_alpha_f * 255.0).astype(np.uint8)
    warped_mask = warped_alpha >= 128

    diag = compute_warp_diagnostics(map_x, map_y, warped_mask, src_lm, target_anchors)
    diag['method'] = method
    diag['wear_mode'] = mode
    if method == 'piecewise_affine':
        diag['valid_triangles'] = valid_tri
        diag['flipped_triangles'] = flipped_tri

    return {
        'warped_rgb': warped_rgb,
        'warped_alpha': warped_alpha,
        'warped_mask': warped_mask,
        'map_x': map_x,
        'map_y': map_y,
        'diagnostics': diag,
    }
