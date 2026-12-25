"""Stage 8: Explainable Weighted Visual Fit Assessment (Explicitly Distinguished from Physical Sizing)."""
import numpy as np

WEIGHTS = {
    'shoulder_alignment': 0.20,
    'neckline_alignment': 0.16,
    'torso_length_fit': 0.14,
    'sleeve_fit': 0.14,
    'silhouette_proportion': 0.12,
    'warp_naturalness': 0.12,
    'pipeline_confidence': 0.12,
}

PHYSICAL_SIZE_DISCLAIMER = (
    "Lưu ý quan trọng: Điểm số này chỉ đánh giá MỨC ĐỘ PHÙ HỢP TRỰC QUAN từ một ảnh tĩnh 2D "
    "(tỷ lệ cổ, vai, thân, tay áo và độ tự nhiên khi ghép). Do ảnh đơn không có thông tin hiệu chuẩn "
    "tỷ lệ thực tế, hệ thống KHÔNG khẳng định size vật lý (S/M/L/XL) hay độ vừa vòng ngực thực tế "
    "nếu chưa có chiều cao, số đo cơ thể và bảng size chuẩn của sản phẩm."
)


def assess_visual_fit(human, product_analysis, target_anchors, warp_diag, masks, composite_meta, product_meta):
    """Compute explainable 0-100 Visual Fit Score with per-criterion breakdown and disclaimer."""
    kps = human.pose['keypoints']
    ls, rs = kps['left_shoulder'], kps['right_shoulder']
    lh, rh = kps['left_hip'], kps['right_hip']
    le, re = kps['left_elbow'], kps['right_elbow']
    lw, rw = kps['left_wrist'], kps['right_wrist']

    sh_w = max(20.0, float(np.hypot(ls['x'] - rs['x'], ls['y'] - rs['y'])))
    torso_h = max(30.0, float(0.5 * (lh['y'] + rh['y']) - 0.5 * (ls['y'] + rs['y'])))
    sh_mid_x = 0.5 * (ls['x'] + rs['x'])
    sh_mid_y = 0.5 * (ls['y'] + rs['y'])

    # 1. Shoulder alignment: target shoulders symmetric & properly spanning pose shoulders (1.05..1.45x)
    t_sh_l, t_sh_r = target_anchors['shoulder_left'], target_anchors['shoulder_right']
    t_sh_w = float(np.hypot(t_sh_r[0] - t_sh_l[0], t_sh_r[1] - t_sh_l[1]))
    sh_ratio = t_sh_w / sh_w
    sh_center_err = abs(0.5 * (t_sh_l[0] + t_sh_r[0]) - sh_mid_x) / sh_w
    s_shoulder = float(np.clip(1.0 - abs(sh_ratio - 1.28) / 0.65 - 1.5 * sh_center_err, 0.2, 1.0))

    # 2. Neckline alignment: neck center aligned horizontally with torso axis & reasonable drop
    t_nc = target_anchors['neck_center']
    neck_x_err = abs(t_nc[0] - sh_mid_x) / sh_w
    neck_drop = (t_nc[1] - sh_mid_y) / torso_h
    neck_drop_ok = 1.0 if -0.18 <= neck_drop <= 0.35 else max(0.2, 1.0 - abs(neck_drop - 0.1) * 2.0)
    s_neck = float(np.clip(neck_drop_ok - 1.8 * neck_x_err, 0.2, 1.0))

    # 3. Torso length proportion: hem relative to hip line (ideal ~0.95..1.25x torso_h)
    t_hl, t_hr = target_anchors['hem_left'], target_anchors['hem_right']
    hem_y = 0.5 * (t_hl[1] + t_hr[1])
    len_ratio = (hem_y - sh_mid_y) / torso_h
    s_length = float(np.clip(1.0 - abs(len_ratio - 1.08) / 0.60, 0.25, 1.0))

    # 4. Sleeve fit
    if product_analysis.sleeve_type == 'sleeveless':
        s_sleeve = 0.94
        sleeve_note = 'Thiết kế không tay (gile/ba lỗ), căn theo vòng nách và vai.'
    else:
        c_lo, c_ro = target_anchors.get('cuff_left_outer'), target_anchors.get('cuff_right_outer')
        if c_lo and c_ro and lw['conf'] >= 0.25 and rw['conf'] >= 0.25:
            if product_analysis.sleeve_type == 'long':
                err_l = float(np.hypot(c_lo[0] - rw['x'], c_lo[1] - rw['y'])) / sh_w
                err_r = float(np.hypot(c_ro[0] - lw['x'], c_ro[1] - lw['y'])) / sh_w
                s_sleeve = float(np.clip(1.0 - 0.5 * (err_l + err_r) * 0.9, 0.35, 1.0))
                sleeve_note = 'Tay dài bám trục khuỷu–cổ tay.'
            else:
                err_l = float(np.hypot(c_lo[0] - re['x'], c_lo[1] - re['y'])) / sh_w
                err_r = float(np.hypot(c_ro[0] - le['x'], c_ro[1] - le['y'])) / sh_w
                s_sleeve = float(np.clip(1.0 - max(0.0, 0.5 * (err_l + err_r) - 0.35) * 0.8, 0.45, 1.0))
                sleeve_note = 'Tay ngắn nằm trên vùng bắp tay phù hợp.'
        else:
            s_sleeve = 0.72
            sleeve_note = 'Cổ tay mờ hoặc bị khuất một phần; độ tự tin tay áo trung bình.'

    # 5. Silhouette width proportion & coverage
    hem_w = abs(t_hr[0] - t_hl[0])
    w_ratio = hem_w / sh_w
    s_sil = float(np.clip(1.0 - abs(w_ratio - 1.12) / 0.75, 0.30, 1.0))

    # 6. Warp naturalness (Jacobian fold rate, anisotropy, garment color preservation)
    fold_pen = min(0.5, warp_diag.get('fold_rate', 0.0) * 10.0)
    stretch_pen = max(0.0, (warp_diag.get('anisotropy_stretch', 1.0) - 1.6) * 0.25)
    nme_pen = min(0.35, warp_diag.get('landmark_nme', 0.0) * 1.5)
    s_nat = float(np.clip(1.0 - fold_pen - stretch_pen - nme_pen, 0.25, 1.0))

    # 7. Pipeline confidence (input validation + product quality + person seg conf + protected integrity)
    val_mult = 1.0 if human.validation.severity == 'ok' else (0.78 if human.validation.severity == 'warning' else 0.35)
    prod_q = float(product_meta.get('quality_score', 0.88))
    seg_c = float(human.meta.get('seg_confidence') or 0.85)
    prot_ok = 1.0 if composite_meta.get('protected_max_abs_diff', 0) == 0 else 0.5
    s_conf = float(np.clip(val_mult * (0.45 * prod_q + 0.35 * seg_c + 0.20 * prot_ok), 0.2, 1.0))

    breakdown = {
        'shoulder_alignment': round(s_shoulder * 100, 1),
        'neckline_alignment': round(s_neck * 100, 1),
        'torso_length_fit': round(s_length * 100, 1),
        'sleeve_fit': round(s_sleeve * 100, 1),
        'silhouette_proportion': round(s_sil * 100, 1),
        'warp_naturalness': round(s_nat * 100, 1),
        'pipeline_confidence': round(s_conf * 100, 1),
    }

    total = sum(WEIGHTS[k] * breakdown[k] for k in WEIGHTS)
    if total >= 85:
        verdict = 'Phù hợp trực quan tốt'
    elif total >= 70:
        verdict = 'Phù hợp trực quan khá (có thể tinh chỉnh nhẹ tỷ lệ)'
    else:
        verdict = 'Độ phù hợp trực quan thấp — nên kiểm tra tư thế hoặc kiểu dáng'

    return {
        'visual_fit_score': round(total, 1),
        'verdict': verdict,
        'breakdown': breakdown,
        'weights': WEIGHTS,
        'notes': [
            f'Tỷ lệ rộng vai đích/người: {sh_ratio:.2f}x; chiều dài thân/vai–hông: {len_ratio:.2f}x.',
            sleeve_note,
            f'Méo hình học (fold_rate={warp_diag.get("fold_rate", 0):.3%}, stretch={warp_diag.get("anisotropy_stretch", 1):.2f}).',
        ],
        'disclaimer': PHYSICAL_SIZE_DISCLAIMER,
    }
