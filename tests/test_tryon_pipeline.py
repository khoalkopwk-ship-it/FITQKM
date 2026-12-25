"""Comprehensive Unit & Integration Tests for FITQKM Stages 3 through 9."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

from core.garment_analysis import analyze_garment, detect_landmarks_contour_only
from core.human_analysis import validate_person_input, compute_body_anchors, HumanAnalysis, InputValidationResult
from core.warping import CoordTransform, WARP_METHODS, warp_garment, build_smart_agnostic_mask
from core.occlusion import build_intermediate_masks
from core.inpainting import INPAINT_METHODS, restore_exposed_regions
from core.compositing import COMPOSITE_METHODS, composite_tryon
from core.evaluation import assess_visual_fit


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


if __name__ == '__main__':
    unittest.main()
