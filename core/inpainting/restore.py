"""Stage 6.2-6.5: Exposed Old-Garment Removal, Skin/Arm Reconstruction, and Background Inpainting."""
import cv2
import numpy as np

INPAINT_METHODS = ('telea', 'navier_stokes', 'skin_aware_hybrid')


def _cylindrical_arm_skin(rgb_shape, human, skin_mask):
    """Synthesize shaded skin (never a flat constant color!) using person-specific Lab skin + cylindrical shading."""
    h, w = rgb_shape[:2]
    skin_lab = human.skin_lab_median.astype(np.float32)
    kps = human.pose['keypoints']
    ls, rs = kps['left_shoulder'], kps['right_shoulder']
    le, re = kps['left_elbow'], kps['right_elbow']
    lw, rw = kps['left_wrist'], kps['right_wrist']
    sh_w = max(20.0, float(np.hypot(ls['x'] - rs['x'], ls['y'] - rs['y'])))

    # Compute distance to nearest limb centerline to apply realistic cylindrical Lambertian falloff
    dist_map = np.full((h, w), 1e4, dtype=np.float32)
    yy, xx = np.indices((h, w), dtype=np.float32)
    segments = []
    for sh, el, wr in [(ls, le, lw), (rs, re, rw)]:
        if el['conf'] >= 0.25:
            segments.append(((sh['x'], sh['y']), (el['x'], el['y']), 0.12 * sh_w))
        if el['conf'] >= 0.25 and wr['conf'] >= 0.25:
            segments.append(((el['x'], el['y']), (wr['x'], wr['y']), 0.09 * sh_w))

    norm_r = np.ones((h, w), dtype=np.float32)
    for (x1, y1), (x2, y2), rad in segments:
        vx, vy = x2 - x1, y2 - y1
        seg_l2 = max(1.0, vx * vx + vy * vy)
        t = np.clip(((xx - x1) * vx + (yy - y1) * vy) / seg_l2, 0.0, 1.0)
        px = x1 + t * vx
        py = y1 + t * vy
        d = np.hypot(xx - px, yy - py) / max(4.0, rad)
        norm_r = np.minimum(norm_r, d)

    # Cylindrical luminance shading: brightest along limb center, softer shadow near cylinder edge
    shade = 0.86 + 0.16 * np.sqrt(np.clip(1.0 - np.minimum(norm_r, 1.0) ** 2, 0.0, 1.0))
    # Subtle neck shadow near chin/collar
    sh_mid_y = 0.5 * (ls['y'] + rs['y'])
    neck_zone = yy < sh_mid_y + 0.12 * sh_w
    shade = np.where(neck_zone, shade * 0.96, shade)

    lab_canvas = np.zeros((h, w, 3), dtype=np.float32)
    lab_canvas[:, :, 0] = np.clip(skin_lab[0] * shade, 5.0, 98.0)
    lab_canvas[:, :, 1] = skin_lab[1]
    lab_canvas[:, :, 2] = skin_lab[2]
    skin_rgb = np.clip(cv2.cvtColor(lab_canvas, cv2.COLOR_LAB2RGB) * 255.0, 0, 255).astype(np.uint8)
    return skin_rgb


def restore_exposed_regions(person_rgb, human, masks, method='skin_aware_hybrid'):
    """Restore exposed old-garment regions without altering protected face/hair/hands/background outside inpaint_mask."""
    if method not in INPAINT_METHODS:
        raise ValueError(f'Phương pháp inpainting không hợp lệ: {method}')
    inpaint_m = masks['inpaint_mask']
    warnings = []
    out = person_rgb.copy()

    if not inpaint_m.any():
        return out, {'method': method, 'inpainted_px': 0, 'skin_px': 0, 'bg_px': 0, 'warnings': warnings}

    old_area = max(1, int(masks['old_garment_mask'].sum()))
    skin_m = masks['inpaint_skin_mask']
    bg_m = masks['inpaint_bg_mask']
    skin_frac = float(skin_m.sum() / old_area)
    if skin_frac > 0.18:
        warnings.append(f'Vùng da cần tái tạo khá lớn ({skin_frac:.1%} diện tích áo cũ); kiểm tra độ tự nhiên cánh tay/cổ.')

    bgr = cv2.cvtColor(person_rgb, cv2.COLOR_RGB2BGR)
    mask_u8 = inpaint_m.astype(np.uint8) * 255

    if method == 'telea':
        res_bgr = cv2.inpaint(bgr, mask_u8, 5, cv2.INPAINT_TELEA)
        out = cv2.cvtColor(res_bgr, cv2.COLOR_BGR2RGB)
    elif method == 'navier_stokes':
        res_bgr = cv2.inpaint(bgr, mask_u8, 5, cv2.INPAINT_NS)
        out = cv2.cvtColor(res_bgr, cv2.COLOR_BGR2RGB)
    else:
        # 1. Background part: Telea inpainting on bg_m (using surrounding real background, never overwriting skin)
        if bg_m.any():
            res_bg_bgr = cv2.inpaint(bgr, bg_m.astype(np.uint8) * 255, 6, cv2.INPAINT_TELEA)
            res_bg_rgb = cv2.cvtColor(res_bg_bgr, cv2.COLOR_BGR2RGB)
            out[bg_m] = res_bg_rgb[bg_m]
        # 2. Skin part: Cylindrical Lab-shaded skin blended smoothly with local Telea texture
        if skin_m.any():
            synth_skin = _cylindrical_arm_skin(person_rgb.shape, human, skin_m)
            # Blend boundary smoothly so transition into real neck/forearm skin has no hard step
            telea_skin = cv2.cvtColor(cv2.inpaint(cv2.cvtColor(out, cv2.COLOR_RGB2BGR), skin_m.astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA), cv2.COLOR_BGR2RGB)
            dist_in = cv2.distanceTransform(skin_m.astype(np.uint8), cv2.DIST_L2, 3)
            w_synth = np.clip(dist_in / 6.0, 0.25, 0.82)[:, :, None]
            blended_skin = np.rint(synth_skin * w_synth + telea_skin * (1.0 - w_synth)).astype(np.uint8)
            out[skin_m] = blended_skin[skin_m]

    # Strictly preserve every pixel outside inpaint_mask AND every protected pixel (exact 0 diff!)
    keep_orig = ~inpaint_m | masks['protected_region_mask']
    out[keep_orig] = person_rgb[keep_orig]

    return out, {
        'method': method,
        'inpainted_px': int(inpaint_m.sum()),
        'skin_px': int(skin_m.sum()),
        'bg_px': int(bg_m.sum()),
        'skin_reconstructed_ratio': round(skin_frac, 4),
        'warnings': warnings,
    }
