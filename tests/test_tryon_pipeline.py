"""Comprehensive Unit & Integration Tests for FITQKM Stages 3 through 9."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

from core.garment_analysis import analyze_garment, detect_landmarks_contour_only
from core.human_analysis import (
    validate_person_input,
    compute_body_anchors,
    HumanAnalysis,
    build_silhouette_geometry,
    evaluate_live_capture_pose,
    crop_clean_capture,
)
from core.warping import CoordTransform, WARP_METHODS, warp_garment, build_smart_agnostic_mask
from core.occlusion import build_intermediate_masks
from core.inpainting import INPAINT_METHODS, restore_exposed_regions
from core.compositing import (
    COMPOSITE_METHODS,
    COLOR_PRESERVE_METHODS,
    composite_tryon,
    apply_color_preservation,
    detect_graphic_logo_regions,
    apply_detail_and_logo_preservation,
)
from core.evaluation import assess_visual_fit
from core.evaluation.fidelity_metrics import ciede2000, rgb_to_lab_d65


def _make_synth_garment(h=240, w=240, sleeveless=False):
    im = Image.new('L', (w, h), 0)
    d = ImageDraw.Draw(im)
    if sleeveless:
        pts = [(85, 25), (120, 65), (155, 25), (165, 35), (150, 95), (165, 215), (75, 215), (90, 95), (75, 35)]
    else:
        pts = [(78, 30), (96, 24), (120, 40), (144, 24), (162, 30), (210, 86), (176, 111), (160, 96), (165, 210), (75, 210), (80, 96), (64, 111), (30, 86)]
    d.polygon(pts, fill=255)
    mask = np.asarray(im) > 0
    rgb = np.full((h, w, 3), 245, np.uint8)
    rgb[mask] = [40, 90, 145]
    # Add realistic darker inner back-collar cavity below top neckline edge
    cv_mask = Image.new('L', (w, h), 0)
    ImageDraw.Draw(cv_mask).polygon([(96, 24), (144, 24), (120, 56)], fill=255)
    cav = (np.asarray(cv_mask) > 0) & mask
    rgb[cav] = [22, 42, 68]
    return rgb, mask


def _make_mock_human(h=320, w=240):
    kps = {
        'nose': {'x': 120.0, 'y': 42.0, 'conf': 0.95},
        'left_eye': {'x': 128.0, 'y': 36.0, 'conf': 0.95},
        'right_eye': {'x': 112.0, 'y': 36.0, 'conf': 0.95},
        'left_ear': {'x': 136.0, 'y': 40.0, 'conf': 0.90},
        'right_ear': {'x': 104.0, 'y': 40.0, 'conf': 0.90},
        'right_shoulder': {'x': 82.0, 'y': 92.0, 'conf': 0.95},
        'left_shoulder': {'x': 158.0, 'y': 92.0, 'conf': 0.95},
        'right_elbow': {'x': 64.0, 'y': 162.0, 'conf': 0.92},
        'left_elbow': {'x': 176.0, 'y': 162.0, 'conf': 0.92},
        'right_wrist': {'x': 58.0, 'y': 224.0, 'conf': 0.90},
        'left_wrist': {'x': 182.0, 'y': 224.0, 'conf': 0.90},
        'right_hip': {'x': 94.0, 'y': 210.0, 'conf': 0.92},
        'left_hip': {'x': 146.0, 'y': 210.0, 'conf': 0.92},
    }
    pose = {'people': 1, 'keypoints': kps, 'box': [40, 15, 200, 310], 'confidence': 0.95}
    worn = np.zeros((h, w), dtype=bool)
    worn[85:220, 74:166] = True
    worn[90:155, 52:80] = True
    worn[90:155, 160:188] = True
    face = np.zeros((h, w), dtype=bool); face[22:62, 102:138] = True
    hair = np.zeros((h, w), dtype=bool); hair[10:28, 96:144] = True
    hand = np.zeros((h, w), dtype=bool); hand[218:242, 48:68] = True; hand[218:242, 172:192] = True
    arm_skin = np.zeros((h, w), dtype=bool); arm_skin[155:218, 52:70] = True; arm_skin[155:218, 170:188] = True
    neck_skin = np.zeros((h, w), dtype=bool); neck_skin[62:88, 108:132] = True
    lower_body = np.zeros((h, w), dtype=bool); lower_body[220:310, 82:158] = True
    skin = face | neck_skin | arm_skin | hand
    bg = ~(worn | skin | hair | lower_body)
    rgb = np.full((h, w, 3), 232, np.uint8)
    rgb[worn] = [180, 60, 60]
    rgb[skin] = [208, 168, 142]
    rgb[hair] = [30, 26, 24]
    rgb[lower_body] = [45, 55, 85]
    worn_an = analyze_garment(rgb, worn)
    val = validate_person_input(pose, rgb.shape)
    human = HumanAnalysis(
        validation=val,
        pose=pose,
        worn_garment_mask=worn,
        worn_garment_alpha=worn.astype(np.uint8) * 255,
        worn_garment_analysis=worn_an,
        body_regions={
            'worn_garment': worn, 'face': face, 'hair': hair, 'neck_skin': neck_skin,
            'arm_skin': arm_skin, 'hand': hand, 'skin': skin, 'lower_body': lower_body, 'background': bg,
        },
        skin_rgb_median=np.array([208.0, 168.0, 142.0], np.float32),
        skin_lab_median=np.array([72.0, 12.0, 16.0], np.float32),
        meta={'seg_confidence': 0.93},
    )
    return rgb, human


class Stage3To9Tests(unittest.TestCase):
    def test_stage3_sleeveless_no_fake_cuffs_and_rgb_neckline(self):
        rgb, mask = _make_synth_garment(sleeveless=True)
        an = analyze_garment(rgb, mask, category_hint='06_Ao_gile')
        self.assertEqual(an.sleeve_type, 'sleeveless')
        self.assertEqual(an.wear_mode, 'layer')
        for ck in ('cuff_left_outer', 'cuff_left_inner', 'cuff_right_outer', 'cuff_right_inner'):
            self.assertIsNone(an.landmarks[ck])
            self.assertEqual(an.visibility[ck], 'not_applicable')
        self.assertIn('front_opening', an.semantic_regions)

        rgb_s, mask_s = _make_synth_garment(sleeveless=False)
        an_s = analyze_garment(rgb_s, mask_s)
        c_lm, _ = detect_landmarks_contour_only(mask_s, 'short')
        # RGB+Mask front neckline detects deeper than top silhouette edge
        self.assertGreaterEqual(an_s.landmarks['neck_front_bottom'][1], c_lm['neck_center'][1] - 2.0)

    def test_stage4_input_validator_rejects_crossed_arms_and_multi_person(self):
        rgb, human = _make_mock_human()
        self.assertTrue(human.validation.is_valid)
        self.assertEqual(human.validation.severity, 'ok')

        # Multi-person rejected
        bad_pose = dict(human.pose, people=2)
        v_multi = validate_person_input(bad_pose, rgb.shape)
        self.assertFalse(v_multi.is_valid)
        self.assertEqual(v_multi.severity, 'rejected')

        # Crossed arms rejected
        kps_cross = {k: dict(v) for k, v in human.pose['keypoints'].items()}
        kps_cross['left_wrist']['x'], kps_cross['right_wrist']['x'] = kps_cross['right_wrist']['x'], kps_cross['left_wrist']['x']
        v_cross = validate_person_input(dict(human.pose, keypoints=kps_cross), rgb.shape)
        self.assertFalse(v_cross.is_valid)

        # Severe shoulder tilt / body lean rejected
        kps_tilt = {k: dict(v) for k, v in human.pose['keypoints'].items()}
        kps_tilt['left_shoulder']['y'] += 30.0
        v_tilt = validate_person_input(dict(human.pose, keypoints=kps_tilt), rgb.shape)
        self.assertFalse(v_tilt.is_valid)

        # Hand tucked on hip triggers warning (not 'ok')
        kps_pocket = {k: dict(v) for k, v in human.pose['keypoints'].items()}
        kps_pocket['left_wrist']['x'] = kps_pocket['left_hip']['x'] - 2.0
        v_pocket = validate_person_input(dict(human.pose, keypoints=kps_pocket), rgb.shape)
        self.assertEqual(v_pocket.severity, 'warning')

    def test_stage5_coord_transform_invertibility_and_all_warps(self):
        ct = CoordTransform((20, 30, 220, 310))
        pts = np.array([[45.5, 80.2], [180.0, 290.5]])
        self.assertTrue(np.allclose(ct.crop_to_orig(ct.orig_to_crop(pts)), pts, atol=1e-6))
        self.assertTrue(np.allclose(ct.norm_to_orig(ct.orig_to_norm(pts)), pts, atol=1e-6))

        p_rgb, p_mask = _make_synth_garment(sleeveless=False)
        p_an = analyze_garment(p_rgb, p_mask)
        h_rgb, human = _make_mock_human()
        anchors = compute_body_anchors(human, p_an)
        for m in WARP_METHODS:
            w = warp_garment(p_rgb, p_mask.astype(np.uint8) * 255, p_an, anchors, h_rgb.shape, method=m)
            self.assertEqual(w['warped_rgb'].shape, h_rgb.shape)
            self.assertTrue(w['warped_mask'].any())
            self.assertLess(w['diagnostics']['fold_rate'], 0.15, m)

    def test_stage6_replace_vs_layer_masks_and_inpainting(self):
        p_rgb, p_mask = _make_synth_garment(sleeveless=False)
        p_an = analyze_garment(p_rgb, p_mask)
        h_rgb, human = _make_mock_human()
        anchors = compute_body_anchors(human, p_an)
        w = warp_garment(p_rgb, p_mask.astype(np.uint8) * 255, p_an, anchors, h_rgb.shape, method='tps')

        # Layer mode MUST keep inpaint_mask completely empty
        m_layer = build_intermediate_masks(human, w['warped_mask'], wear_mode='layer')
        self.assertFalse(m_layer['inpaint_mask'].any())

        # Replace mode tests all 3 inpainting methods + exact protected preservation
        m_rep = build_intermediate_masks(human, w['warped_mask'], wear_mode='replace')
        for im in INPAINT_METHODS:
            out, meta = restore_exposed_regions(h_rgb, human, m_rep, method=im)
            self.assertEqual(out.shape, h_rgb.shape)
            prot = m_rep['protected_region_mask']
            self.assertTrue(np.array_equal(out[prot], h_rgb[prot]), im)

    def test_stage7_8_all_compositing_methods_and_visual_fit(self):
        p_rgb, p_mask = _make_synth_garment(sleeveless=False)
        p_an = analyze_garment(p_rgb, p_mask)
        h_rgb, human = _make_mock_human()
        anchors = compute_body_anchors(human, p_an)
        w = warp_garment(p_rgb, p_mask.astype(np.uint8) * 255, p_an, anchors, h_rgb.shape, method='tps')
        masks = build_intermediate_masks(human, w['warped_mask'], wear_mode='replace')
        restored, _ = restore_exposed_regions(h_rgb, human, masks, method='skin_aware_hybrid')

        for cm in COMPOSITE_METHODS:
            out, cmeta = composite_tryon(restored, h_rgb, w['warped_rgb'], w['warped_alpha'], masks, method=cm)
            self.assertEqual(out.shape, h_rgb.shape)
            self.assertEqual(cmeta['protected_max_abs_diff'], 0, f'Protected region modified in {cm}')
            fit = assess_visual_fit(human, p_an, anchors, w['diagnostics'], masks, cmeta, {'quality_score': 0.95})
            self.assertGreaterEqual(fit['visual_fit_score'], 0.0)
            self.assertLessEqual(fit['visual_fit_score'], 100.0)
            self.assertIn('KHÔNG khẳng định size vật lý', fit['disclaimer'])

    def test_stage5_smart_agnostic_mask_replace_vs_layer(self):
        p_rgb, p_mask = _make_synth_garment(sleeveless=False)
        p_an = analyze_garment(p_rgb, p_mask, category_hint='03_So_mi_tay_dai')
        h_rgb, human = _make_mock_human()
        h, w = h_rgb.shape[:2]

        ag_rep = build_smart_agnostic_mask(human, p_an, wear_mode='replace')
        self.assertTrue(ag_rep['agnostic_mask'].any())
        self.assertFalse((ag_rep['agnostic_mask'] & ag_rep['protected_region_mask']).any())
        x0, y0, x1, y1 = ag_rep['upper_roi']
        self.assertTrue(0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h)

        ag_lay = build_smart_agnostic_mask(human, p_an, wear_mode='layer')
        self.assertTrue(ag_lay['inner_garment_keep_mask'].any())
        self.assertFalse((ag_lay['agnostic_mask'] & ag_lay['inner_garment_keep_mask']).any())

    def test_garment_fidelity_blind_gile_and_sleeveless_arm_lock(self):
        # 1. Blind gile recognition (NO category_hint!) must detect sleeveless + gile + layer
        rgb_g, mask_g = _make_synth_garment(sleeveless=True)
        an_blind = analyze_garment(rgb_g, mask_g, category_hint=None)
        self.assertEqual(an_blind.sleeve_type, 'sleeveless')
        self.assertEqual(an_blind.garment_type, 'gile')
        self.assertEqual(an_blind.wear_mode, 'layer')

        # 2. Sleeveless Layer Mode agnostic mask MUST strictly protect outer arms & inner shirt sleeves
        h_rgb, human = _make_mock_human()
        ag_gile = build_smart_agnostic_mask(human, an_blind, wear_mode='layer')
        self.assertTrue(ag_gile['arm_protect_mask'].any())
        self.assertFalse((ag_gile['agnostic_mask'] & ag_gile['arm_protect_mask']).any())
        self.assertFalse((ag_gile['agnostic_mask'] & ag_gile['protected_region_mask']).any())
        # Verify inner shirt sleeves on viewer left/right (x < 70 or x > 170) have 0% overlap with agnostic_mask
        outer_sleeves = human.worn_garment_mask.copy()
        outer_sleeves[:, 74:166] = False
        self.assertEqual(int((ag_gile['agnostic_mask'] & outer_sleeves).sum()), 0)

    def test_garment_fidelity_color_and_logo_preservation(self):
        # 1. Exact CIEDE2000 sanity: identical = 0, black vs beige > 30
        lab_blk = np.array([[5.0, 0.0, 0.0]], dtype=np.float32)
        lab_bei = np.array([[52.0, 8.0, 18.0]], dtype=np.float32)
        self.assertAlmostEqual(float(ciede2000(lab_blk, lab_blk)[0]), 0.0, places=4)
        self.assertGreater(float(ciede2000(lab_blk, lab_bei)[0]), 30.0)

        # 2. All 5 color preservation methods fix black->brown drift with protected_max_abs_diff == 0
        h, w = 200, 200
        src = np.full((h, w, 3), 240, np.uint8)
        m = np.zeros((h, w), dtype=bool)
        m[40:160, 50:150] = True
        src[m] = [18, 18, 20]  # true black tee
        drifted = src.copy()
        drifted[m] = [142, 114, 92]  # drifted beige/brown
        prot = np.zeros((h, w), dtype=bool)
        prot[:30, :] = True

        for cm in COLOR_PRESERVE_METHODS:
            out, meta = apply_color_preservation(drifted, src, m, protected_mask=prot, method=cm, agnostic_mask=m)
            self.assertTrue(np.array_equal(out[prot], drifted[prot]), cm)
            if cm != 'none':
                de_after = float(ciede2000(
                    np.median(rgb_to_lab_d65(src)[m], axis=0),
                    np.median(rgb_to_lab_d65(out)[m], axis=0),
                ))
                self.assertLess(de_after, 6.0, f'{cm} failed to reduce drift: {de_after}')

        # 3. Localized logo detection works on chest emblem and SKIPS all-over plaid
        src_logo = src.copy()
        src_logo[78:94, 86:114] = [245, 245, 245]  # compact chest logo emblem (~3.7% area)
        info_logo = detect_graphic_logo_regions(src_logo, m)
        self.assertTrue(info_logo['has_logo'])
        self.assertFalse(info_logo['is_allover_pattern'])

        # Restoring dropped compact chest logo recovers white graphic (inside safe cloth & opaque alpha)
        out_det, dmeta = apply_detail_and_logo_preservation(
            src, src_logo, info_logo['logo_mask'], protected_mask=prot, agnostic_mask=m,
            synth_cloth_mask=m, warped_alpha=m.astype(np.uint8) * 255,
        )
        self.assertTrue(dmeta['applied'])
        self.assertGreater(float(out_det[82:90, 90:110].mean()), 130.0)

        # When CatVTON already rendered the logo, Regime A sharpens in-place WITHOUT 2D ghost pasting!
        out_3d, dmeta_3d = apply_detail_and_logo_preservation(
            src_logo, src_logo, info_logo['logo_mask'], protected_mask=prot, agnostic_mask=m,
            synth_cloth_mask=m, warped_alpha=m.astype(np.uint8) * 255,
        )
        self.assertEqual(dmeta_3d['components_fused'], 0)
        self.assertGreaterEqual(dmeta_3d['components_sharpened'], 1)

        # All-over plaid (high-contrast grid covering >50% of garment) must be skipped!
        src_plaid = src.copy()
        for r in range(40, 160, 10):
            src_plaid[r:r + 5, 50:150] = [210, 30, 30]
        for c in range(50, 150, 10):
            src_plaid[40:160, c:c + 5] = [240, 240, 240]
        info_plaid = detect_graphic_logo_regions(src_plaid, m)
        self.assertFalse(info_plaid['has_logo'])
        self.assertTrue(info_plaid['is_allover_pattern'])

    def test_explicit_garment_type_overrides_sleeve_and_mode(self):
        rgb, mask = _make_synth_garment(sleeveless=False)
        g_gile = analyze_garment(rgb, mask, garment_type='gile')
        self.assertEqual(g_gile.garment_type, 'gile')
        self.assertEqual(g_gile.sleeve_type, 'sleeveless')
        self.assertEqual(g_gile.wear_mode, 'layer')

        g_long = analyze_garment(rgb, mask, garment_type='tshirt_long')
        self.assertEqual(g_long.sleeve_type, 'long')
        self.assertEqual(g_long.wear_mode, 'replace')

    def test_width_length_scale_activates_in_catvton_smart_mask(self):
        rgb, mask = _make_synth_garment(sleeveless=False)
        prod_a = analyze_garment(rgb, mask)
        _, h_obj = _make_mock_human()
        m_default = build_smart_agnostic_mask(h_obj, prod_a, wear_mode='replace', width_scale=1.0, length_scale=1.0)['agnostic_mask']
        m_wide = build_smart_agnostic_mask(h_obj, prod_a, wear_mode='replace', width_scale=1.20, length_scale=1.15)['agnostic_mask']
        self.assertGreater(int(m_wide.sum()), int(m_default.sum()))

    def test_human_feedback_dataset_export_formats(self):
        from core.feedback_dataset import (
            save_product_mask_feedback,
            save_person_mask_feedback,
            save_pose_feedback,
            get_feedback_counts,
        )
        rgb, mask = _make_synth_garment(sleeveless=False)
        _, h_obj = _make_mock_human()
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            img_p = tdp / 'sample_input.png'
            Image.fromarray(rgb).save(img_p)
            fb_root = tdp / 'human_feedback'

            r_prod = save_product_mask_feedback(img_p, mask, category='tshirt_short', base_dir=fb_root / 'product_seg')
            self.assertTrue(Path(r_prod['mask']).is_file())
            self.assertEqual(len(r_prod['row']['sha256']), 64)

            r_pers = save_person_mask_feedback(img_p, mask, base_dir=fb_root / 'person_seg')
            txt_lines = Path(r_pers['yolo_label']).read_text(encoding='utf-8').strip().splitlines()
            self.assertGreaterEqual(len(txt_lines), 1)
            self.assertTrue(txt_lines[0].startswith('0 '))

            r_pose = save_pose_feedback(img_p, h_obj.pose, base_dir=fb_root / 'pose')
            pose_tokens = Path(r_pose['yolo_label']).read_text(encoding='utf-8').strip().split()
            self.assertEqual(len(pose_tokens), 5 + 17 * 3)
            self.assertTrue(Path(r_pose['json']).is_file())

            counts = get_feedback_counts(base_dir=fb_root)
            self.assertEqual(counts['product_seg'], 1)
            self.assertEqual(counts['person_seg'], 1)
            self.assertEqual(counts['pose'], 1)

    def test_controller_honors_nondefault_config_and_manual_overrides(self):
        from core.controller import TryOnController, TryOnConfig
        rgb_prod, mask_prod = _make_synth_garment(sleeveless=False)
        person_rgb, h_obj = _make_mock_human()

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            p_path = tdp / 'person.png'
            g_path = tdp / 'product.png'
            Image.fromarray(person_rgb).save(p_path)
            Image.fromarray(rgb_prod).save(g_path)

            ctrl = TryOnController()
            prot = np.zeros((320, 240), dtype=bool)
            prot[10:35, 10:35] = True

            cfg_a = TryOnConfig(
                tryon_engine='classic_dip',
                warp_method='piecewise_affine',
                inpaint_method='telea',
                composite_method='hard',
                color_preserve_method='none',
                width_scale=1.0,
                length_scale=1.0,
            )
            cfg_b = TryOnConfig(
                tryon_engine='classic_dip',
                warp_method='tps',
                inpaint_method='skin_aware_hybrid',
                composite_method='multiband',
                color_preserve_method='lab_l_bounded',
                preserve_logo_detail=False,
                garment_type='gile',
                width_scale=1.15,
                length_scale=1.10,
            )

            res_a = ctrl.run(
                p_path, g_path, config=cfg_a,
                pose_override=h_obj.pose,
                person_mask_override=h_obj.worn_garment_mask,
                product_mask_override=mask_prod,
                user_protect_mask=prot,
            )
            res_b = ctrl.run(
                p_path, g_path, config=cfg_b,
                pose_override=h_obj.pose,
                person_mask_override=h_obj.worn_garment_mask,
                product_mask_override=mask_prod,
                user_protect_mask=prot,
            )
            ac_b = res_b.meta['applied_config']
            self.assertEqual(ac_b['tryon_engine'], 'classic_dip')
            self.assertEqual(ac_b['warp_method'], 'tps')
            self.assertEqual(ac_b['inpaint_method'], 'skin_aware_hybrid')
            self.assertEqual(ac_b['composite_method'], 'multiband')
            self.assertEqual(ac_b['color_preserve_method'], 'lab_l_bounded')
            self.assertEqual(ac_b['garment_type_effective'], 'gile')
            self.assertEqual(ac_b['wear_mode_effective'], 'layer')
            self.assertEqual(ac_b['width_scale'], 1.15)
            self.assertEqual(ac_b['length_scale'], 1.10)
            self.assertTrue(all(ac_b['overrides'].values()))
            diff = float(np.mean(np.abs(res_a.images['result'].astype(np.float32) - res_b.images['result'].astype(np.float32))))
            self.assertGreater(diff, 0.5)

    def test_faceid_silhouette_guide_and_conditional_capture(self):
        # 1. Silhouette geometry scales cleanly for 16:9, 4:3, and portrait cameras
        for h, w in [(720, 1280), (480, 640), (1024, 768)]:
            g = build_silhouette_geometry((h, w))
            self.assertEqual(g.frame_w, w)
            self.assertEqual(g.frame_h, h)
            x0, y0, x1, y1 = g.crop_box
            self.assertTrue(0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h)
            if w > h:
                self.assertLess(x1 - x0, w)

        # 2. Construct an ideal person standing squarely inside a 720x1280 silhouette
        h, w = 720, 1280
        g = build_silhouette_geometry((h, w))
        cx, ty, gw, gh = g.cx, g.top_y, g.guide_w, g.guide_h

        def _mk_pose(dx=0.0, scale=1.0, sh_tilt_px=0.0, elbow_in_px=0.0, wrist_in_px=0.0, people=1):
            # In COCO frontal view: viewer-left = person's right_*, viewer-right = person's left_*
            sh_half = 0.27 * gw * scale
            hp_half = 0.17 * gw * scale
            el_x = 0.36 * gw * scale - elbow_in_px
            wr_x = 0.41 * gw * scale - wrist_in_px
            sh_y = ty + 0.32 * gh
            el_y = ty + 0.58 * gh
            wr_y = ty + 0.82 * gh
            hp_y = ty + 0.74 * gh
            kps = {
                'nose': {'x': cx + dx, 'y': ty + 0.13 * gh, 'conf': 0.96},
                'left_eye': {'x': cx + dx + 0.03 * gw, 'y': ty + 0.10 * gh, 'conf': 0.95},
                'right_eye': {'x': cx + dx - 0.03 * gw, 'y': ty + 0.10 * gh, 'conf': 0.95},
                'left_ear': {'x': cx + dx + 0.06 * gw, 'y': ty + 0.12 * gh, 'conf': 0.92},
                'right_ear': {'x': cx + dx - 0.06 * gw, 'y': ty + 0.12 * gh, 'conf': 0.92},
                'right_shoulder': {'x': cx + dx - sh_half, 'y': sh_y, 'conf': 0.96},
                'left_shoulder': {'x': cx + dx + sh_half, 'y': sh_y + sh_tilt_px, 'conf': 0.96},
                'right_elbow': {'x': cx + dx - el_x, 'y': el_y, 'conf': 0.94},
                'left_elbow': {'x': cx + dx + el_x, 'y': el_y, 'conf': 0.94},
                'right_wrist': {'x': cx + dx - wr_x, 'y': wr_y, 'conf': 0.92},
                'left_wrist': {'x': cx + dx + wr_x, 'y': wr_y, 'conf': 0.92},
                'right_hip': {'x': cx + dx - hp_half, 'y': hp_y, 'conf': 0.94},
                'left_hip': {'x': cx + dx + hp_half, 'y': hp_y, 'conf': 0.94},
            }
            return {'people': people, 'keypoints': kps, 'box': [cx - 0.5 * gw, ty, cx + 0.5 * gw, h], 'confidence': 0.95}

        # Ideal inside-silhouette pose -> valid (green)
        ev_ok = evaluate_live_capture_pose(_mk_pose(), (h, w), geom=g)
        self.assertTrue(ev_ok.is_valid, ev_ok.issues)
        self.assertEqual(ev_ok.status, 'valid')
        self.assertTrue(all(ev_ok.checks.values()))

        # No person / multiple people -> invalid (red)
        ev_none = evaluate_live_capture_pose({'people': 0, 'keypoints': {}}, (h, w), geom=g)
        self.assertFalse(ev_none.is_valid)
        self.assertEqual(ev_none.status, 'invalid')
        ev_two = evaluate_live_capture_pose(_mk_pose(people=2), (h, w), geom=g)
        self.assertFalse(ev_two.is_valid)

        # Shifted outside silhouette -> framing fails -> invalid (red)
        ev_shift = evaluate_live_capture_pose(_mk_pose(dx=0.30 * gw), (h, w), geom=g)
        self.assertFalse(ev_shift.is_valid)
        self.assertFalse(ev_shift.checks['framing'])

        # Standing too far -> framing fails
        ev_far = evaluate_live_capture_pose(_mk_pose(scale=0.45), (h, w), geom=g)
        self.assertFalse(ev_far.is_valid)
        self.assertFalse(ev_far.checks['framing'])

        # Tilted shoulders (>7.5 deg) -> upright fails
        ev_tilt = evaluate_live_capture_pose(_mk_pose(sh_tilt_px=42.0), (h, w), geom=g)
        self.assertFalse(ev_tilt.is_valid)
        self.assertFalse(ev_tilt.checks['upright'])

        # Hands tucked tightly on hips -> arms fail
        ev_pocket = evaluate_live_capture_pose(_mk_pose(wrist_in_px=0.23 * gw), (h, w), geom=g)
        self.assertFalse(ev_pocket.is_valid)
        self.assertFalse(ev_pocket.checks['arms'])

        # Clean 3:4 portrait crop output
        dummy = np.zeros((h, w, 3), dtype=np.uint8)
        cropped = crop_clean_capture(dummy, g, crop_portrait=True)
        self.assertEqual(cropped.shape[0], h)
        self.assertLess(cropped.shape[1], w)
        full = crop_clean_capture(dummy, g, crop_portrait=False)
        self.assertEqual(full.shape, (h, w, 3))

    def test_remote_catvton_client_and_controller_loopback(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import json
        import threading
        from core.warping import (
            catvton_engine,
            check_remote_catvton,
            decode_mask_png_b64,
            decode_rgb_png_b64,
            encode_rgb_png_b64,
        )
        from core.controller import TryOnController, TryOnConfig

        class _MockWorkerHandler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_GET(self):
                raw = json.dumps({"status": "ok", "gpu": "Tesla T4", "vram_gb": 15.0, "loaded": True}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                person = decode_rgb_png_b64(req["person_png_b64"])
                agnostic = decode_mask_png_b64(req["agnostic_mask_b64"])
                out = person.copy()
                # Deliberately alter both agnostic region AND top-left corner to prove local hard-lock protects it
                out[agnostic] = [42, 92, 148]
                out[:20, :20] = [255, 0, 255]
                resp = {
                    "final_rgb_b64": encode_rgb_png_b64(out),
                    "raw_catvton_rgb_b64": encode_rgb_png_b64(out),
                    "meta": {"engine": "catvton_mix48k_1024", "seconds": 0.42, "peak_vram_mb": 4850.0, "garment_delta_e_ab": 1.2},
                }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        server = ThreadingHTTPServer(("127.0.0.1", 0), _MockWorkerHandler)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            url = f"http://127.0.0.1:{port}"
            health = check_remote_catvton(url)
            self.assertEqual(health["status"], "ok")
            self.assertEqual(health["gpu"], "Tesla T4")

            rgb_prod, mask_prod = _make_synth_garment(sleeveless=False)
            person_rgb, h_obj = _make_mock_human()
            prot = np.zeros((320, 240), dtype=bool)
            prot[:20, :20] = True

            # Direct synthesize_remote verifies local DIP protection enforces diff == 0
            rem = catvton_engine.synthesize_remote(
                url, person_rgb, rgb_prod, mask_prod, h_obj.worn_garment_mask, prot, quality="fast", num_inference_steps=10
            )
            self.assertEqual(rem["meta"]["protected_max_abs_diff"], 0)
            self.assertFalse(rem["meta"]["offline"])
            self.assertTrue(np.array_equal(rem["final_rgb"][prot], person_rgb[prot]))

            # Full TryOnController E2E using remote URL
            with tempfile.TemporaryDirectory() as td:
                tdp = Path(td)
                p_path = tdp / "person.png"
                g_path = tdp / "product.png"
                Image.fromarray(person_rgb).save(p_path)
                Image.fromarray(rgb_prod).save(g_path)
                ctrl = TryOnController()
                cfg = TryOnConfig(tryon_engine="catvton", catvton_remote_url=url, catvton_steps=10)
                res = ctrl.run(
                    p_path, g_path, config=cfg,
                    pose_override=h_obj.pose,
                    person_mask_override=h_obj.worn_garment_mask,
                    product_mask_override=mask_prod,
                    user_protect_mask=prot,
                )
                self.assertEqual(res.meta["tryon_engine"], "catvton")
                self.assertEqual(res.meta["applied_config"]["catvton_remote_url"], url)
                self.assertEqual(res.meta["composite_meta"]["protected_max_abs_diff"], 0)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == '__main__':
    unittest.main()
