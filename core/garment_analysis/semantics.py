"""Stage 3: Garment Semantic Analysis, Neckline Classification, and RGB+Mask Landmark Detection."""
from dataclasses import dataclass, field
import cv2
import numpy as np
from scipy import ndimage as ndi

CANONICAL_LANDMARKS = (
    'neck_left', 'neck_center', 'neck_right', 'shoulder_right',
    'cuff_right_outer', 'cuff_right_inner', 'armpit_right',
    'hem_right', 'hem_left', 'armpit_left',
    'cuff_left_inner', 'cuff_left_outer', 'shoulder_left',
)

LAYER_GARMENT_TYPES = {'blazer', 'vest', 'gile', 'jacket_zip'}

CATEGORY_TO_TYPE = {
    '01_Ao_thun_tay_ngan': ('tshirt_short', 'short', 'crew', 'replace'),
    '02_Polo_tay_ngan': ('polo_short', 'short', 'polo', 'replace'),
    '03_So_mi_tay_dai': ('shirt_long', 'long', 'shirt_collar', 'replace'),
    '04_So_mi_tay_ngan': ('shirt_short', 'short', 'shirt_collar', 'replace'),
    '05_Ao_vest_blazer': ('blazer', 'long', 'lapel_open', 'layer'),
    '06_Ao_gile': ('gile', 'sleeveless', 'gile_open', 'layer'),
    '08_Ao_thun_tay_dai': ('tshirt_long', 'long', 'crew', 'replace'),
    '09_Polo_tay_dai': ('polo_long', 'long', 'polo', 'replace'),
    '10_Ao_len': ('sweater', 'long', 'crew', 'replace'),
    '11_Hoodie': ('hoodie', 'long', 'hoodie', 'replace'),
}


@dataclass
class GarmentAnalysis:
    garment_type: str
    sleeve_type: str
    neckline_type: str
    wear_mode: str
    landmarks: dict
    visibility: dict
    confidence: dict
    coordinate_space: str
    bbox: tuple
    semantic_regions: dict = field(default_factory=dict)
    diagnostics: dict = field(default_factory=dict)

    def to_normalized(self):
        x0, y0, x1, y1 = self.bbox
        bw, bh = max(1.0, float(x1 - x0)), max(1.0, float(y1 - y0))
        out = {}
        for k, pt in self.landmarks.items():
            out[k] = None if pt is None else ((pt[0] - x0) / bw, (pt[1] - y0) / bh)
        return out

    def to_dict(self):
        return {
            'garment_type': self.garment_type,
            'sleeve_type': self.sleeve_type,
            'neckline_type': self.neckline_type,
            'wear_mode': self.wear_mode,
            'coordinate_space': self.coordinate_space,
            'bbox': list(self.bbox),
            'landmarks': {k: (None if v is None else [round(float(v[0]), 2), round(float(v[1]), 2)]) for k, v in self.landmarks.items()},
            'visibility': dict(self.visibility),
            'confidence': {k: round(float(v), 4) for k, v in self.confidence.items()},
            'diagnostics': dict(self.diagnostics),
        }


def _largest_contour(mask):
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        raise ValueError('Mask sản phẩm rỗng, không tìm được đường bao.')
    c = max(cnts, key=cv2.contourArea)[:, 0, :].astype(np.float32)
    # Resample contour uniformly to 320 ordered clockwise points
    if cv2.contourArea(c.reshape(-1, 1, 2)) > 0:
        # Ensure consistent clockwise order in image coordinates (y-down)
        signed = float(np.sum((np.roll(c[:, 0], -1) - c[:, 0]) * (np.roll(c[:, 1], -1) + c[:, 1])))
        if signed > 0:
            c = c[::-1].copy()
    diffs = np.linalg.norm(np.diff(np.vstack([c, c[0]]), axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(diffs)])
    total = float(cum[-1])
    if total < 10.0:
        raise ValueError('Đường bao sản phẩm quá nhỏ.')
    s_new = np.linspace(0.0, total, 320, endpoint=False)
    xs = np.interp(s_new, cum, np.append(c[:, 0], c[0, 0]))
    ys = np.interp(s_new, cum, np.append(c[:, 1], c[0, 1]))
    return np.stack([xs, ys], axis=1).astype(np.float32)


def _infer_geometry_type(mask, rgb=None):
    """Infer sleeve_type and garment_type from silhouette geometry + interior RGB seam/placket cues."""
    ys, xs = np.nonzero(mask)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    bh, bw = max(1, y1 - y0 + 1), max(1, x1 - x0 + 1)
    aspect = bw / bh

    # Compute row width profile along normalized height [0, 1]
    sub = mask[y0:y1 + 1, x0:x1 + 1]
    row_has = sub.any(axis=1)
    lefts = np.where(row_has, sub.argmax(axis=1), bw // 2)
    rights = np.where(row_has, bw - 1 - sub[:, ::-1].argmax(axis=1), bw // 2)
    widths = (rights - lefts + 1).astype(np.float32) / bw

    w10 = float(np.median(widths[int(0.06 * bh):max(int(0.06 * bh) + 1, int(0.14 * bh))]))
    w25 = float(np.median(widths[int(0.20 * bh):max(int(0.20 * bh) + 1, int(0.32 * bh))]))
    armhole_slope = w25 - w10
    upper_w = float(np.percentile(widths[int(0.18 * bh):max(int(0.18 * bh) + 1, int(0.45 * bh))], 90))
    mid_w = float(np.median(widths[int(0.55 * bh):max(int(0.55 * bh) + 1, int(0.85 * bh))]))
    lower_outer_density = float(sub[int(0.60 * bh):int(0.92 * bh), :int(0.16 * bw)].mean() +
                                sub[int(0.60 * bh):int(0.92 * bh), int(0.84 * bw):].mean()) * 0.5
    top_center_dip = float(sub[:int(0.18 * bh), int(0.38 * bw):int(0.62 * bw)].mean())
    bot_notch = float(sub[int(0.90 * bh):, int(0.44 * bw):int(0.56 * bw)].mean())

    # Outer column hem drop: short-sleeve garments end around 38%..55% height in outer 18% strips
    hem_cols = np.array([np.flatnonzero(sub[:, c])[-1] / bh if sub[:, c].any() else 0.0 for c in range(bw)])
    hem_outer = 0.5 * (
        float(np.median(hem_cols[:max(1, int(0.18 * bw))]))
        + float(np.median(hem_cols[min(bw - 1, int(0.82 * bw)):]))
    )

    # Detect armpit separation (background gap between sleeves and lower torso in 45%-82% height)
    mid_rows = sub[int(0.45 * bh):int(0.82 * bh)]
    runs = []
    for row in mid_rows[::max(1, len(mid_rows) // 25)]:
        changes = np.diff(np.concatenate([[0], row.astype(np.int8), [0]]))
        runs.append(int((changes == 1).sum()))
    multi_part_frac = float(np.mean([r >= 2 for r in runs])) if runs else 0.0

    # RGB interior cues: tucked long-sleeve vertical crease (seam_ratio) & center button/zipper placket (placket_ratio)
    seam_ratio = 1.5
    placket_ratio = 1.0
    vneck_depth_frac = 0.0
    if rgb is not None and rgb.shape[:2] == mask.shape:
        sub_rgb = rgb[y0:y1 + 1, x0:x1 + 1]
        gray = cv2.cvtColor(sub_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        # Mask out outer silhouette boundary so seam_ratio only measures INTERIOR sleeve-torso folds!
        er_m = cv2.erode(sub.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)) * er_m.astype(np.float32)
        yA, yB = int(0.35 * bh), max(int(0.35 * bh) + 1, int(0.82 * bh))
        seam_l = gx[yA:yB, int(0.14 * bw):max(int(0.14 * bw) + 1, int(0.30 * bw))]
        seam_r = gx[yA:yB, int(0.70 * bw):max(int(0.70 * bw) + 1, int(0.86 * bw))]
        mid_g = gx[yA:yB, int(0.35 * bw):max(int(0.35 * bw) + 1, int(0.65 * bw))]
        if seam_l.size and seam_r.size and mid_g.size:
            seam_line = 0.5 * (float(seam_l.mean(axis=0).max()) + float(seam_r.mean(axis=0).max()))
            seam_ratio = seam_line / (float(mid_g.mean()) + 1.0)
        cen_g = gx[int(0.35 * bh):max(int(0.35 * bh) + 1, int(0.85 * bh)), int(0.45 * bw):max(int(0.45 * bw) + 1, int(0.55 * bw))]
        side_g = gx[int(0.35 * bh):max(int(0.35 * bh) + 1, int(0.85 * bh)), int(0.28 * bw):max(int(0.28 * bw) + 1, int(0.42 * bw))]
        if cen_g.size and side_g.size:
            placket_ratio = float(cen_g.mean(axis=0).max()) / (float(side_g.mean()) + 1.0)
        # Measure interior V-neck/lining depth in top-center [0..0.46*bh, 0.42..0.58*bw] vs chest fabric
        sub_lab = cv2.cvtColor(sub_rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
        chest_m = sub[int(0.48 * bh):max(int(0.48 * bh) + 1, int(0.70 * bh)), int(0.32 * bw):max(int(0.32 * bw) + 1, int(0.68 * bw))]
        if chest_m.any():
            chest_lab = np.median(sub_lab[int(0.48 * bh):max(int(0.48 * bh) + 1, int(0.70 * bh)), int(0.32 * bw):max(int(0.32 * bw) + 1, int(0.68 * bw))][chest_m], axis=0)
            col_lab = sub_lab[:max(4, int(0.46 * bh)), int(0.42 * bw):max(int(0.42 * bw) + 1, int(0.58 * bw))]
            col_m = sub[:max(4, int(0.46 * bh)), int(0.42 * bw):max(int(0.42 * bw) + 1, int(0.58 * bw))]
            row_diff = np.linalg.norm(col_lab - chest_lab.reshape(1, 1, 3), axis=2)
            # A row belongs to the collar/V-opening if >45% of central pixels are background OR strongly differ from chest fabric
            open_rows = ((~col_m) | (row_diff > 10.0)).mean(axis=1) > 0.45
            if open_rows.any():
                # Contiguous depth from top
                v_end = 0
                for idx_r, is_open in enumerate(open_rows):
                    if is_open:
                        v_end = idx_r
                    elif idx_r > int(0.06 * bh):
                        break
                vneck_depth_frac = float(v_end / max(1, bh))

    # Physics-based 3-way sleeve classification:
    # 1. Short-sleeve: protruding upper sleeves (upper_w > 1.18*mid_w) ending before lower half
    is_short = (
        (upper_w > 1.18 * max(mid_w, 0.35))
        and (hem_outer < 0.74)
        and (lower_outer_density < 0.18)
        and (multi_part_frac < 0.25)
    )
    # 2. Sleeveless (gile / tank top): compact aspect, no sleeve-torso gap, armhole carves inward or flat
    #    (armhole_slope = w25 - w10 <= 0.065 vs +0.13..+0.40 on long sleeves), and no tucked long-sleeve vertical seam
    is_sleeveless = (
        (not is_short)
        and (aspect <= 0.80)
        and (multi_part_frac < 0.14)
        and (armhole_slope <= 0.065)
        and (seam_ratio < 3.0)
        and (upper_w <= 1.18 * max(mid_w, 0.35))
    )

    if is_sleeveless:
        sleeve_type = 'sleeveless'
        has_gile_structure = (
            (bot_notch < 0.72)
            or (placket_ratio >= 1.35)
            or (top_center_dip < 0.55)
            or (vneck_depth_frac >= 0.18)
        )
        if has_gile_structure:
            garment_type = 'gile'
            neckline_type = 'zip_open' if (placket_ratio >= 1.65 and vneck_depth_frac < 0.16) else 'gile_open'
            wear_mode = 'layer'
        else:
            garment_type = 'tank_top'
            neckline_type = 'crew'
            wear_mode = 'replace'
    elif is_short:
        sleeve_type = 'short'
        garment_type = 'tshirt_short'
        neckline_type = 'crew'
        wear_mode = 'replace'
    else:
        sleeve_type = 'long'
        garment_type = 'tshirt_long'
        neckline_type = 'crew'
        wear_mode = 'replace'

    return garment_type, sleeve_type, neckline_type, wear_mode, {
        'aspect_ratio': round(aspect, 3),
        'upper_to_mid_width': round(upper_w / max(0.1, mid_w), 3),
        'armhole_slope': round(armhole_slope, 3),
        'seam_ratio': round(seam_ratio, 3),
        'placket_ratio': round(placket_ratio, 3),
        'vneck_depth_frac': round(vneck_depth_frac, 3),
        'bot_notch_fill': round(bot_notch, 3),
        'hem_outer_frac': round(hem_outer, 3),
        'multi_part_frac': round(multi_part_frac, 3),
        'lower_outer_density': round(lower_outer_density, 3),
        'top_center_fill': round(top_center_dip, 3),
    }


def _template_points(sleeve_type):
    if sleeve_type == 'long':
        half = [[.64, .02], [.80, .10], [.99, .92], [.87, .94], [.77, .33], [.79, .99]]
    else:
        half = [[.64, .02], [.80, .09], [.99, .33], [.85, .44], [.78, .33], [.79, .99]]
    return np.array([[.36, .02], [.50, .10]] + half + [[1.0 - x, y] for x, y in reversed(half[1:])], dtype=np.float32)


def detect_landmarks_contour_only(mask, sleeve_type='short'):
    """Baseline contour+curvature DP landmark detector (outer silhouette only)."""
    c = _largest_contour(mask)
    ys, xs = np.nonzero(mask)
    x0, y0, x1, y1 = float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())
    bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
    q = np.stack([(c[:, 0] - x0) / bw, (c[:, 1] - y0) / bh], axis=1)

    start = int(np.argmin(((q - np.array([.36, .02])) ** 2).sum(1)))
    n = len(q)
    q = np.roll(q, -start + int(.025 * n), axis=0)
    c = np.roll(c, -start + int(.025 * n), axis=0)
    shift = max(2, round(n * .018))
    v = q - np.roll(q, shift, axis=0)
    u = np.roll(q, -shift, axis=0) - q
    turn = np.arctan2(v[:, 0] * u[:, 1] - v[:, 1] * u[:, 0], (v * u).sum(1))

    tpl = _template_points(sleeve_type)
    cost = ((q[None, :, :] - tpl[:, None, :]) ** 2).sum(2)
    for j in [4, 5, 7, 8, 10, 11]:
        cost[j] -= 0.025 * np.clip(turn / 1.45, 0, 1)
    for j in [6, 9]:
        cost[j] -= 0.070 * np.clip(-turn / 1.4, 0, 1)
    cost[1] -= 0.010 * np.clip(-turn, 0, 1)
    cost -= 0.010 * np.abs(turn)[None, :]

    gaps = [8, 8, 10, 16, 16, 6, 22, 36, 22, 6, 16, 16]
    back = []
    best = cost[0].copy()
    for row, gap in zip(cost[1:], gaps):
        mins = np.minimum.accumulate(best)
        ids = np.maximum.accumulate(np.where(best == mins, np.arange(n), 0))
        back.append(np.r_[np.zeros(gap, int), ids[:-gap]])
        best = row + np.r_[np.full(gap, np.inf), mins[:-gap]]
    i = int(np.argmin(best))
    path = [i]
    for prev in reversed(back):
        path.append(int(prev[path[-1]]))
    pts = c[path[::-1]]
    lm = {name: (float(pts[idx, 0]), float(pts[idx, 1])) for idx, name in enumerate(CANONICAL_LANDMARKS)}
    return lm, float(best[i])


def _detect_front_neckline_rgb_mask(rgb, mask, neck_left, neck_right, bbox, neckline_type):
    """Stage 3.2 & 3.4: RGB + Mask interior front-neckline curve & inner back-collar detection.
    Distinguishes outer back-collar silhouette from true front neckline edge inside the garment.
    """
    h, w = mask.shape
    x0, y0, x1, y1 = bbox
    bh, bw = max(1, y1 - y0 + 1), max(1, x1 - x0 + 1)

    xl = int(np.clip(min(neck_left[0], neck_right[0]), x0 + 2, x1 - 4))
    xr = int(np.clip(max(neck_left[0], neck_right[0]), xl + 4, x1 - 2))
    # Enforce realistic collar span width (18%..42% of garment width)
    cx = int(round(0.5 * (xl + xr)))
    half_span = int(np.clip((xr - xl) // 2, int(0.11 * bw), int(0.24 * bw)))
    xl = max(x0 + 2, cx - half_span)
    xr = min(x1 - 2, cx + half_span)

    # Search vertical depth depends on neckline type
    depth_map = {
        'crew': 0.22, 'polo': 0.28, 'shirt_collar': 0.26, 'hoodie': 0.28,
        'v_neck': 0.34, 'lapel_open': 0.52, 'gile_open': 0.46, 'zip_open': 0.36, 'high_neck': 0.16,
    }
    max_depth = int(round(bh * depth_map.get(neckline_type, 0.26)))
    yt = max(0, y0)
    yb = min(h - 1, y0 + max(16, max_depth))

    # Top silhouette curve y_top(x) inside [xl, xr]
    xs_col = np.arange(xl, xr + 1)
    y_top = np.full(len(xs_col), yt, dtype=np.int32)
    for i, xx in enumerate(xs_col):
        col = np.flatnonzero(mask[yt:yb + 1, xx])
        y_top[i] = yt + int(col[0]) if len(col) else yt

    # Compute Lab color + vertical Sobel edge inside ROI
    roi_rgb = rgb[yt:yb + 1, xl:xr + 1]
    roi_lab = cv2.cvtColor(roi_rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    # Reference torso fabric color sampled below collar (35%..55% height, central 30% width)
    ty0, ty1 = min(h - 1, y0 + int(0.36 * bh)), min(h, y0 + int(0.56 * bh))
    tx0, tx1 = max(0, cx - int(0.15 * bw)), min(w, cx + int(0.15 * bw))
    torso_patch = mask[ty0:ty1, tx0:tx1]
    if torso_patch.any():
        full_lab = cv2.cvtColor(rgb[ty0:ty1, tx0:tx1].astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
        torso_med = np.median(full_lab[torso_patch], axis=0)
    else:
        torso_med = np.median(roi_lab.reshape(-1, 3), axis=0)

    # Vertical gradient (strong horizontal edge of front neckline seam)
    gy = np.zeros(roi_lab.shape[:2], dtype=np.float32)
    for ch in range(3):
        gy += cv2.Sobel(roi_lab[:, :, ch], cv2.CV_32F, 0, 1, ksize=3) ** 2
    gy = np.sqrt(gy)
    gy_norm = gy / (float(np.percentile(gy, 95)) + 1e-4)

    # Color difference vs torso fabric (inner back collar/shadow cavity differs from front chest!)
    diff_torso = np.linalg.norm(roi_lab - torso_med.reshape(1, 1, 3), axis=2)
    diff_norm = diff_torso / (float(np.percentile(diff_torso, 95)) + 1e-4)

    # For each column, score candidate y as boundary between upper inner-collar cavity and lower front chest
    rh, rw = roi_lab.shape[:2]
    # Parabolic prior anchored at (xl, y_top[0]) and (xr, y_top[-1]) dipping toward center
    u = np.linspace(-1.0, 1.0, rw)
    prior_depth = (1.0 - u * u) * (0.45 * rh)
    score = np.full((rh, rw), -1e6, dtype=np.float32)

    for c_idx in range(rw):
        rel_top = int(y_top[c_idx] - yt)
        # Skip columns outside mask
        for r_idx in range(rel_top, rh):
            if not mask[yt + r_idx, xl + c_idx]:
                continue
            # Edge score + contrast jump (above differs from torso, below matches torso)
            above_val = float(diff_norm[rel_top:r_idx + 1, c_idx].mean()) if r_idx > rel_top else 0.0
            below_slice = diff_norm[r_idx:min(rh, r_idx + max(4, rh // 8)), c_idx]
            below_val = float(below_slice.mean()) if len(below_slice) else 0.0
            cavity_gain = max(0.0, above_val - below_val)
            prior_pen = 0.35 * abs((r_idx - rel_top) - prior_depth[c_idx]) / max(1.0, rh)
            score[r_idx, c_idx] = 0.65 * float(gy_norm[r_idx, c_idx]) + 0.55 * cavity_gain - prior_pen

    # DP trace smooth front neckline curve y_front(x) from xl to xr
    dp = np.full((rh, rw), -1e9, dtype=np.float32)
    parent = np.zeros((rh, rw), dtype=np.int32)
    dp[:, 0] = score[:, 0]
    max_step = max(2, rh // 22)
    for c_idx in range(1, rw):
        for r_idx in range(rh):
            if score[r_idx, c_idx] < -1e5:
                continue
            lo = max(0, r_idx - max_step)
            hi = min(rh, r_idx + max_step + 1)
            prev_vals = dp[lo:hi, c_idx - 1] - 0.08 * np.abs(np.arange(lo, hi) - r_idx)
            best_k = int(np.argmax(prev_vals))
            dp[r_idx, c_idx] = score[r_idx, c_idx] + prev_vals[best_k]
            parent[r_idx, c_idx] = lo + best_k

    # Backtrack
    r_cur = int(np.argmax(dp[:, -1]))
    curve_rel = np.zeros(rw, dtype=np.int32)
    for c_idx in range(rw - 1, -1, -1):
        curve_rel[c_idx] = r_cur
        r_cur = int(parent[r_cur, c_idx])
    curve_y = yt + ndi.gaussian_filter1d(curve_rel.astype(np.float32), sigma=max(1.0, rw / 25.0))
    curve_y = np.maximum(curve_y, y_top.astype(np.float32))

    # Front neckline bottom = lowest point along central 50% of collar span
    mid_l, mid_r = int(0.25 * rw), max(int(0.25 * rw) + 1, int(0.75 * rw))
    bot_idx = mid_l + int(np.argmax(curve_y[mid_l:mid_r]))
    front_bottom = (float(xl + bot_idx), float(curve_y[bot_idx]))
    back_top = (float(cx), float(y_top[rw // 2]))

    # Build inner_back_collar semantic mask (pixels inside garment strictly above front neckline curve)
    inner_collar = np.zeros((h, w), dtype=bool)
    front_band = np.zeros((h, w), dtype=bool)
    for c_idx, xx in enumerate(xs_col):
        yf = int(round(curve_y[c_idx]))
        yt_c = int(y_top[c_idx])
        if yf > yt_c + 2:
            inner_collar[yt_c:yf, xx] = mask[yt_c:yf, xx]
        y_b0, y_b1 = max(0, yf - 2), min(h, yf + 3)
        front_band[y_b0:y_b1, xx] = mask[y_b0:y_b1, xx]

    # Classify V-neck vs Crew/Collar curvature around front_bottom if neckline was generic crew
    inferred_neck = neckline_type
    if neckline_type == 'crew':
        dip_ratio = (front_bottom[1] - 0.5 * (y_top[0] + y_top[-1])) / max(1.0, float(xr - xl))
        # Sharp V-shape has steep linear slopes converging to a narrow bottom point
        left_slope = (curve_y[bot_idx] - curve_y[0]) / max(1.0, float(bot_idx))
        right_slope = (curve_y[bot_idx] - curve_y[-1]) / max(1.0, float(rw - 1 - bot_idx))
        if dip_ratio > 0.58 and min(left_slope, right_slope) > 0.45:
            inferred_neck = 'v_neck'

    # Confidence based on edge support along detected curve
    edge_vals = [float(gy_norm[int(np.clip(round(curve_y[i] - yt), 0, rh - 1)), i]) for i in range(rw)]
    neck_conf = float(np.clip(0.45 + 0.55 * np.mean(edge_vals), 0.35, 0.98))

    return front_bottom, back_top, inner_collar, front_band, inferred_neck, neck_conf


def analyze_garment(rgb, mask, category_hint=None, garment_type=None, sleeve_type=None,
                    neckline_type=None, wear_mode=None):
    """Full Stage 3 garment semantic & landmark analysis (RGB + Mask)."""
    m = np.asarray(mask, dtype=bool)
    if not m.any() or m.all():
        raise ValueError('Mask sản phẩm không hợp lệ.')
    ys, xs = np.nonzero(m)
    bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
    x0, y0, x1, y1 = bbox
    bh, bw = max(1, y1 - y0 + 1), max(1, x1 - x0 + 1)

    # 1. Infer or apply garment schema (using both silhouette mask and RGB interior cues)
    g_auto, s_auto, n_auto, w_auto, geom_diag = _infer_geometry_type(m, rgb=rgb)
    if category_hint and category_hint in CATEGORY_TO_TYPE:
        g_hint, s_hint, n_hint, w_hint = CATEGORY_TO_TYPE[category_hint]
        g_auto, s_auto, n_auto, w_auto = g_hint, s_hint, n_hint, w_hint

    g_type = garment_type or g_auto
    _explicit_sleeve_map = {
        'gile': 'sleeveless', 'vest': 'sleeveless', 'tank_top': 'sleeveless',
        'tshirt_short': 'short', 'oversize_tshirt': 'short', 'polo_short': 'short', 'shirt_short': 'short',
        'tshirt_long': 'long', 'polo_long': 'long', 'shirt_long': 'long',
        'sweater': 'long', 'hoodie': 'long', 'blazer': 'long', 'jacket_zip': 'long',
    }
    if sleeve_type is not None:
        s_type = sleeve_type
    elif garment_type is not None and garment_type in _explicit_sleeve_map:
        s_type = _explicit_sleeve_map[garment_type]
    else:
        s_type = s_auto
    n_type = neckline_type or n_auto
    if wear_mode is not None:
        w_mode = wear_mode
    elif garment_type is not None:
        w_mode = 'layer' if g_type in LAYER_GARMENT_TYPES else 'replace'
    else:
        w_mode = 'layer' if g_type in LAYER_GARMENT_TYPES else w_auto

    # 2. Baseline contour landmarks
    contour_lm, dp_cost = detect_landmarks_contour_only(m, sleeve_type='long' if s_type == 'long' else 'short')
    landmarks = dict(contour_lm)
    visibility = {k: 'visible' for k in CANONICAL_LANDMARKS}
    base_conf = float(np.clip(1.0 - 0.12 * dp_cost, 0.45, 0.96))
    confidence = {k: base_conf for k in CANONICAL_LANDMARKS}

    # 3. For sleeveless garments (gile / tank top): do NOT place fake cuff landmarks!
    if s_type == 'sleeveless':
        for ck in ('cuff_left_outer', 'cuff_left_inner', 'cuff_right_outer', 'cuff_right_inner'):
            landmarks[ck] = None
            visibility[ck] = 'not_applicable'
            confidence[ck] = 1.0
        # Refine shoulder & armhole points directly from top/side mask geometry
        sh_y = y0 + int(0.08 * bh)
        arm_y = y0 + int(0.42 * bh)
        for name_sh, name_ap, is_right in [('shoulder_left', 'armpit_left', False), ('shoulder_right', 'armpit_right', True)]:
            row_sh = np.flatnonzero(m[min(m.shape[0] - 1, sh_y)])
            row_ap = np.flatnonzero(m[min(m.shape[0] - 1, arm_y)])
            if len(row_sh):
                landmarks[name_sh] = (float(row_sh[-1] if is_right else row_sh[0]), float(sh_y))
            if len(row_ap):
                landmarks[name_ap] = (float(row_ap[-1] if is_right else row_ap[0]), float(arm_y))

    # 4. RGB+Mask interior front neckline & inner back-collar separation
    front_bot, back_top, inner_collar, front_band, inferred_neck, neck_conf = _detect_front_neckline_rgb_mask(
        rgb, m, landmarks['neck_left'], landmarks['neck_right'], bbox, n_type
    )
    if neckline_type is None:
        n_type = inferred_neck

    # Promote sleeveless V-neck knit/structured vest detected by RGB neckline analysis from tank_top -> gile (layer)
    if s_type == 'sleeveless' and garment_type is None and g_type == 'tank_top':
        front_depth_ratio = (front_bot[1] - y0) / max(1.0, float(bh))
        if n_type == 'v_neck' or front_depth_ratio >= 0.21:
            g_type = 'gile'
            if neckline_type is None:
                n_type = 'gile_open'
            if wear_mode is None:
                w_mode = 'layer'

    landmarks['neck_center'] = front_bot
    landmarks['neck_front_bottom'] = front_bot
    landmarks['neck_back_top'] = back_top
    visibility['neck_front_bottom'] = 'visible'
    visibility['neck_back_top'] = 'visible'
    confidence['neck_center'] = neck_conf
    confidence['neck_front_bottom'] = neck_conf
    confidence['neck_back_top'] = 0.90

    # 5. Build semantic regions (torso_front, sleeves, inner_back_collar, hem_band, front_opening)
    h, w = m.shape
    ap_l = landmarks['armpit_left']
    ap_r = landmarks['armpit_right']
    sh_l = landmarks['shoulder_left']
    sh_r = landmarks['shoulder_right']

    sleeve_left = np.zeros((h, w), dtype=bool)
    sleeve_right = np.zeros((h, w), dtype=bool)
    if s_type != 'sleeveless' and ap_l and ap_r and sh_l and sh_r:
        yy, xx = np.indices((h, w), dtype=np.float32)
        # Left sleeve: outside line from shoulder_left to armpit_left (viewer-left)
        # Line normal pointing viewer-left
        vx_l, vy_l = ap_l[0] - sh_l[0], ap_l[1] - sh_l[1]
        side_l = (xx - sh_l[0]) * vy_l - (yy - sh_l[1]) * vx_l
        sleeve_left = m & (side_l < 0) & (xx <= max(sh_l[0], ap_l[0]) + 4)
        # Right sleeve: outside line from shoulder_right to armpit_right (viewer-right)
        vx_r, vy_r = ap_r[0] - sh_r[0], ap_r[1] - sh_r[1]
        side_r = (xx - sh_r[0]) * vy_r - (yy - sh_r[1]) * vx_r
        sleeve_right = m & (side_r > 0) & (xx >= min(sh_r[0], ap_r[0]) - 4)

    torso_front = m & ~inner_collar & ~sleeve_left & ~sleeve_right
    hem_band = np.zeros((h, w), dtype=bool)
    hem_y0 = max(y0, y1 - max(4, int(0.06 * bh)))
    hem_band[hem_y0:y1 + 1, x0:x1 + 1] = m[hem_y0:y1 + 1, x0:x1 + 1]

    # Front opening mask for Layer Mode garments (blazer / gile / open jacket)
    front_opening = np.zeros((h, w), dtype=bool)
    if w_mode == 'layer':
        # V-shaped open front chest area above front_bottom (and inner collar) where inner shirt stays visible
        pts_open = np.array([
            [int(round(landmarks['neck_left'][0])), int(round(landmarks['neck_left'][1]))],
            [int(round(landmarks['neck_right'][0])), int(round(landmarks['neck_right'][1]))],
            [int(round(front_bot[0])), int(round(front_bot[1]))],
        ], dtype=np.int32)
        cv2.fillPoly(front_opening.view(np.uint8), [pts_open], 1)
        front_opening = front_opening | inner_collar

    semantic_regions = {
        'torso_front': torso_front,
        'inner_back_collar': inner_collar,
        'front_neckline_band': front_band,
        'sleeve_left': sleeve_left,
        'sleeve_right': sleeve_right,
        'hem_band': hem_band,
        'front_opening': front_opening,
    }

    diagnostics = {
        **geom_diag,
        'dp_fit_cost': round(dp_cost, 4),
        'contour_neck_y': round(float(contour_lm['neck_center'][1]), 2),
        'rgb_front_neck_y': round(float(front_bot[1]), 2),
        'neck_depth_shift_px': round(float(front_bot[1] - contour_lm['neck_center'][1]), 2),
        'inner_collar_area_frac': round(float(inner_collar.sum() / max(1, m.sum())), 4),
    }

    return GarmentAnalysis(
        garment_type=g_type,
        sleeve_type=s_type,
        neckline_type=n_type,
        wear_mode=w_mode,
        landmarks=landmarks,
        visibility=visibility,
        confidence=confidence,
        coordinate_space='image_px',
        bbox=bbox,
        semantic_regions=semantic_regions,
        diagnostics=diagnostics,
    )


def visualize_garment_analysis(rgb, mask, analysis: GarmentAnalysis):
    """Render visual diagnostic image showing semantic regions and landmarks."""
    out = rgb.copy()
    reg = analysis.semantic_regions
    if 'torso_front' in reg:
        out[reg['torso_front']] = np.rint(out[reg['torso_front']] * 0.72 + np.array([30, 170, 120]) * 0.28).astype(np.uint8)
    if 'sleeve_left' in reg:
        out[reg['sleeve_left']] = np.rint(out[reg['sleeve_left']] * 0.70 + np.array([50, 130, 220]) * 0.30).astype(np.uint8)
    if 'sleeve_right' in reg:
        out[reg['sleeve_right']] = np.rint(out[reg['sleeve_right']] * 0.70 + np.array([50, 130, 220]) * 0.30).astype(np.uint8)
    if 'inner_back_collar' in reg:
        out[reg['inner_back_collar']] = np.rint(out[reg['inner_back_collar']] * 0.50 + np.array([235, 70, 70]) * 0.50).astype(np.uint8)
    r = max(3, round(min(rgb.shape[:2]) / 140))
    for k, pt in analysis.landmarks.items():
        if pt is None or analysis.visibility.get(k) == 'not_applicable':
            continue
        x, y = int(round(pt[0])), int(round(pt[1]))
        color = (255, 50, 50) if 'neck' in k else ((255, 190, 20) if 'shoulder' in k or 'armpit' in k else (30, 230, 90))
        cv2.circle(out, (x, y), r + 2, (255, 255, 255), -1)
        cv2.circle(out, (x, y), r, color, -1)
    return out
