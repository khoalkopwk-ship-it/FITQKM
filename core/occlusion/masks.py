"""Stage 6.1-6.4: Intermediate Masks & Replace vs Layer Mode Occlusion Handling."""
import cv2
import numpy as np


def build_intermediate_masks(human, warped_mask, wear_mode='replace', user_protect_mask=None):
    """Construct all 10 mandatory intermediate masks with explicit Replace vs Layer separation."""
    h, w = warped_mask.shape
    reg = human.body_regions

    old_garment_mask = np.asarray(human.worn_garment_mask, dtype=bool)
    new_garment_mask = np.asarray(warped_mask, dtype=bool)

    # Protected regions that MUST NEVER be overwritten by new garment or inpainting:
    # Face, hair, hands (hands stay in front of cuffs/torso), and optional user brush protection
    protected_region_mask = (reg['face'] | reg['hair'] | reg['hand']).copy()
    if user_protect_mask is not None:
        protected_region_mask |= np.asarray(user_protect_mask, dtype=bool)

    # Occlusion mask: parts of new garment occluded by protected foreground anatomy (hair, face, hands)
    occlusion_mask = new_garment_mask & protected_region_mask
    effective_new_mask = new_garment_mask & ~protected_region_mask

    overlap_mask = old_garment_mask & effective_new_mask
    new_coverage_mask = effective_new_mask & ~old_garment_mask

    skin_mask = np.asarray(reg['skin'], dtype=bool)
    background_mask = np.asarray(reg['background'], dtype=bool)

    if wear_mode == 'layer':
        # LAYER MODE (vest, blazer, gile, open jacket):
        # Preserve the worn inner garment completely! Do NOT erase old_garment_visible_mask.
        old_garment_visible_mask = old_garment_mask & ~effective_new_mask
        inpaint_mask = np.zeros((h, w), dtype=bool)
        inpaint_skin_mask = np.zeros((h, w), dtype=bool)
        inpaint_bg_mask = np.zeros((h, w), dtype=bool)
    else:
        # REPLACE MODE:
        # Remove exposed remnants of the old garment outside the new garment & outside protected regions
        old_garment_visible_mask = old_garment_mask & ~effective_new_mask & ~protected_region_mask
        # Slightly dilate exposed old-garment mask by 2px to avoid thin colored halo seam
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        inpaint_mask = (cv2.dilate(old_garment_visible_mask.astype(np.uint8), k) > 0) & ~effective_new_mask & ~protected_region_mask

        # Distinguish exposed region into SKIN (neck / arms along pose corridors) vs BACKGROUND!
        kps = human.pose['keypoints']
        ls, rs = kps['left_shoulder'], kps['right_shoulder']
        le, re = kps['left_elbow'], kps['right_elbow']
        lw, rw = kps['left_wrist'], kps['right_wrist']
        sh_w = max(20.0, float(np.hypot(ls['x'] - rs['x'], ls['y'] - rs['y'])))

        # Build anatomical arm & neck reconstruction corridors
        skin_corridor = np.zeros((h, w), dtype=bool)
        # Neck corridor (above shoulder line + upper chest V-opening)
        sh_mid_x = int(round(0.5 * (ls['x'] + rs['x'])))
        sh_mid_y = int(round(0.5 * (ls['y'] + rs['y'])))
        cv2.ellipse(skin_corridor.view(np.uint8), (sh_mid_x, sh_mid_y), (max(10, int(0.24 * sh_w)), max(12, int(0.28 * sh_w))), 0, 0, 360, 1, -1)

        # Arm corridors (tapered cylinder from shoulder->elbow->wrist)
        for sh, el, wr in [(ls, le, lw), (rs, re, rw)]:
            if el['conf'] >= 0.25:
                r_upper = max(5, int(round(0.115 * sh_w)))
                cv2.line(skin_corridor.view(np.uint8), (int(sh['x']), int(sh['y'])), (int(el['x']), int(el['y'])), 1, r_upper * 2)
            if el['conf'] >= 0.25 and wr['conf'] >= 0.25:
                r_fore = max(4, int(round(0.085 * sh_w)))
                cv2.line(skin_corridor.view(np.uint8), (int(el['x']), int(el['y'])), (int(wr['x']), int(wr['y'])), 1, r_fore * 2)

        inpaint_skin_mask = inpaint_mask & skin_corridor
        inpaint_bg_mask = inpaint_mask & ~inpaint_skin_mask

    masks = {
        'old_garment_mask': old_garment_mask,
        'new_garment_mask': effective_new_mask,
        'raw_warped_mask': new_garment_mask,
        'overlap_mask': overlap_mask,
        'old_garment_visible_mask': old_garment_visible_mask,
        'new_coverage_mask': new_coverage_mask,
        'skin_mask': skin_mask,
        'background_mask': background_mask,
        'protected_region_mask': protected_region_mask,
        'occlusion_mask': occlusion_mask,
        'inpaint_mask': inpaint_mask,
        'inpaint_skin_mask': inpaint_skin_mask,
        'inpaint_bg_mask': inpaint_bg_mask,
    }
    validate_mask_relationships(masks, wear_mode)
    return masks


def validate_mask_relationships(masks, wear_mode):
    """Verify mathematical invariants between all intermediate masks."""
    shape = masks['old_garment_mask'].shape
    for k, m in masks.items():
        if m.shape != shape or m.dtype != bool:
            raise ValueError(f'Mask trung gian {k} sai kích thước hoặc kiểu dữ liệu.')
    # Protected region must NEVER overlap effective new_garment_mask or inpaint_mask
    if (masks['new_garment_mask'] & masks['protected_region_mask']).any():
        raise ValueError('Vi phạm bất biến: new_garment_mask đè lên protected_region_mask.')
    if (masks['inpaint_mask'] & masks['protected_region_mask']).any():
        raise ValueError('Vi phạm bất biến: inpaint_mask đè lên protected_region_mask.')
    if (masks['inpaint_mask'] & masks['new_garment_mask']).any():
        raise ValueError('Vi phạm bất biến: inpaint_mask đè lên new_garment_mask.')
    if wear_mode == 'layer' and masks['inpaint_mask'].any():
        raise ValueError('Vi phạm bất biến Layer Mode: không được xóa áo trong.')
    return True
