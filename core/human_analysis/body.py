"""Stage 4: Human Pose, Worn-Garment Segmentation, Input Validation, Body Parsing, and Body Anchors."""
from dataclasses import dataclass, field
from pathlib import Path
import threading
import cv2
import numpy as np
from scipy import ndimage as ndi

from core.garment_analysis.semantics import GarmentAnalysis, analyze_garment

ROOT = Path(__file__).resolve().parents[2]
POSE_WEIGHTS = ROOT / 'yolo26n-pose.pt'

COCO_NAMES = [
    'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
    'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
    'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
    'left_knee', 'right_knee', 'left_ankle', 'right_ankle',
]


class PoseModel:
    def __init__(self):
        self.net = None
        self.device = 'cpu'
        self.lock = threading.RLock()

    def load(self):
        with self.lock:
            if self.net is not None:
                return
            if not POSE_WEIGHTS.is_file():
                raise FileNotFoundError(f'Thiếu checkpoint pose: {POSE_WEIGHTS}')
            import torch
            from ultralytics import YOLO
            self.device = 0 if torch.cuda.is_available() else 'cpu'
            self.net = YOLO(str(POSE_WEIGHTS))

    def predict(self, bgr, conf=0.25):
        with self.lock:
            self.load()
            r = self.net.predict(source=bgr, imgsz=512, conf=conf, device=self.device, verbose=False)[0]
            n = len(r.boxes) if r.boxes is not None else 0
            if n == 0 or r.keypoints is None:
                return {'people': 0, 'keypoints': {}, 'box': None, 'confidence': 0.0}
            # Choose largest/most confident person if multiple, but record exact count n for validator
            confs = r.boxes.conf.cpu().numpy()
            best_i = int(np.argmax(confs))
            xy = r.keypoints.xy[best_i].cpu().numpy()
            kc = r.keypoints.conf[best_i].cpu().numpy()
            kps = {}
            for idx, name in enumerate(COCO_NAMES):
                kps[name] = {'x': float(xy[idx, 0]), 'y': float(xy[idx, 1]), 'conf': float(kc[idx])}
            box = r.boxes.xyxy[best_i].cpu().numpy().tolist()
            return {'people': n, 'keypoints': kps, 'box': box, 'confidence': float(confs[best_i])}


pose_model = PoseModel()


@dataclass
class InputValidationResult:
    is_valid: bool
    severity: str  # 'ok', 'warning', 'rejected'
    issues: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)

    def to_dict(self):
        return {'is_valid': self.is_valid, 'severity': self.severity, 'issues': list(self.issues), 'metrics': dict(self.metrics)}


@dataclass
class HumanAnalysis:
    validation: InputValidationResult
    pose: dict
    worn_garment_mask: np.ndarray
    worn_garment_alpha: np.ndarray
    worn_garment_analysis: GarmentAnalysis
    body_regions: dict
    skin_rgb_median: np.ndarray
    skin_lab_median: np.ndarray
    meta: dict = field(default_factory=dict)


def _joint_angle_deg(a, b, c):
    """Interior angle at joint b in degrees (180° = fully straight arm)."""
    v1 = np.array([a['x'] - b['x'], a['y'] - b['y']], dtype=np.float64)
    v2 = np.array([c['x'] - b['x'], c['y'] - b['y']], dtype=np.float64)
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    return float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))))


def validate_person_input(pose_info, image_shape, kp_thresh=0.35):
    """Validate strict upright frontal male person image requirements before try-on:
    - Exactly 1 person, facing straight forward (no tilt/lean/turn/yaw).
    - Arms hanging naturally straight down with clear separation from torso (no hands in pockets/crossed/raised).
    - Visible from head to at least below the hips.
    """
    h, w = image_shape[:2]
    issues = []
    warnings = []
    metrics = {'people_count': pose_info.get('people', 0)}

    if pose_info.get('people', 0) != 1:
        issues.append(f"Phát hiện {pose_info.get('people', 0)} người; cần đúng 1 người đứng chính diện.")
        return InputValidationResult(False, 'rejected', issues, metrics)

    kps = pose_info['keypoints']
    required = ['left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow', 'left_hip', 'right_hip']
    missing = [k for k in required if kps.get(k, {}).get('conf', 0) < kp_thresh]
    if missing:
        issues.append(f"Thiếu hoặc mờ các khớp quan trọng: {', '.join(missing)}.")
        return InputValidationResult(False, 'rejected', issues, metrics)

    # In COCO frontal view: viewer-left = person's right_*, viewer-right = person's left_*
    ls, rs = kps['left_shoulder'], kps['right_shoulder']
    le, re = kps['left_elbow'], kps['right_elbow']
    lw, rw = kps['left_wrist'], kps['right_wrist']
    lh, rh = kps['left_hip'], kps['right_hip']
    nose = kps.get('nose', {'x': 0.0, 'y': 0.0, 'conf': 0.0})
    lear = kps.get('left_ear', {'x': 0.0, 'y': 0.0, 'conf': 0.0})
    rear = kps.get('right_ear', {'x': 0.0, 'y': 0.0, 'conf': 0.0})

    sh_w = float(np.hypot(ls['x'] - rs['x'], ls['y'] - rs['y']))
    sh_mid = (0.5 * (ls['x'] + rs['x']), 0.5 * (ls['y'] + rs['y']))
    hp_mid = (0.5 * (lh['x'] + rh['x']), 0.5 * (lh['y'] + rh['y']))
    torso_h = float(hp_mid[1] - sh_mid[1])
    sh_tilt_deg = float(np.degrees(np.arctan2(abs(ls['y'] - rs['y']), max(1.0, abs(ls['x'] - rs['x'])))))
    spine_lean_deg = float(np.degrees(np.arctan2(abs(sh_mid[0] - hp_mid[0]), max(1.0, abs(torso_h)))))
    sh_torso_ratio = float(sh_w / max(1.0, abs(torso_h)))
    nose_yaw = float(abs(nose['x'] - sh_mid[0]) / max(1.0, sh_w)) if nose['conf'] >= 0.25 else 0.0

    face_sym = None
    if lear['conf'] >= 0.30 and rear['conf'] >= 0.30 and (lear['x'] - rear['x']) > 8.0:
        face_sym = float(abs(((nose['x'] - rear['x']) / (lear['x'] - rear['x'])) - 0.5))

    metrics.update(
        shoulder_width_px=round(sh_w, 1),
        shoulder_width_frac=round(sh_w / max(1, w), 3),
        torso_height_px=round(torso_h, 1),
        shoulder_tilt_deg=round(sh_tilt_deg, 1),
        spine_lean_deg=round(spine_lean_deg, 1),
        shoulder_torso_ratio=round(sh_torso_ratio, 3),
        nose_yaw_frac=round(nose_yaw, 3),
        face_symmetry_err=round(face_sym, 3) if face_sym is not None else None,
    )

    if sh_w < 0.10 * w or torso_h <= 0.12 * h:
        issues.append('Khung hình thân trên quá nhỏ hoặc sai tư thế vai–hông.')

    # Strict upright posture: no leaning left/right/forward/back
    if sh_tilt_deg > 14.0:
        issues.append(f'Vai nghiêng mạnh ({sh_tilt_deg:.1f}°); yêu cầu đứng thẳng chính diện.')
    elif sh_tilt_deg > 7.5:
        warnings.append(f'Vai hơi nghiêng ({sh_tilt_deg:.1f}°); nên đứng thẳng hơn (≤ 7.5°).')

    if spine_lean_deg > 12.0:
        issues.append(f'Thân người nghiêng lệch trục ({spine_lean_deg:.1f}°); yêu cầu đứng thẳng không nghiêng.')
    elif spine_lean_deg > 6.5:
        warnings.append(f'Thân người hơi nghiêng ({spine_lean_deg:.1f}°); nên đứng thẳng trục.')

    # Strict frontal orientation: no left/right body or head rotation
    if ls['x'] <= rs['x']:
        issues.append('Người mẫu đang quay lưng hoặc xoay ngang; cần ảnh chính diện.')
    elif sh_torso_ratio < 0.44:
        warnings.append(f'Thân người có dấu hiệu xoay nghiêng (tỷ lệ vai/thân {sh_torso_ratio:.2f} < 0.44).')

    if nose['conf'] < 0.25:
        warnings.append('Không thấy rõ vùng mặt/cổ; cần kiểm tra vị trí cổ áo.')
    else:
        if nose_yaw > 0.22:
            warnings.append(f'Đầu/thân xoay lệch sang một bên (yaw={nose_yaw:.2f}); nên nhìn thẳng chính diện.')
        elif nose_yaw > 0.14 or (face_sym is not None and face_sym > 0.24):
            warnings.append('Mặt hơi xoay lệch khỏi chính diện; nên nhìn thẳng camera.')
        if nose['y'] < 0.04 * h:
            warnings.append('Phần đầu nằm sát mép trên hoặc bị cắt; nên lấy đủ từ đỉnh đầu đến dưới hông.')

    # Strict natural hanging arms with clear torso separation
    if lw['conf'] >= kp_thresh and rw['conf'] >= kp_thresh:
        l_el_deg = _joint_angle_deg(ls, le, lw)
        r_el_deg = _joint_angle_deg(rs, re, rw)
        min_el_deg = min(l_el_deg, r_el_deg)
        l_wh_gap = (lw['x'] - lh['x']) / max(1.0, sh_w)
        r_wh_gap = (rh['x'] - rw['x']) / max(1.0, sh_w)
        min_wh_gap = min(l_wh_gap, r_wh_gap)
        metrics.update(
            min_elbow_deg=round(min_el_deg, 1),
            min_wrist_hip_gap=round(min_wh_gap, 3),
        )
        if (ls['x'] - rs['x']) * (lw['x'] - rw['x']) <= 0:
            issues.append('Hai tay đang khoanh hoặc bắt chéo trước ngực; không hỗ trợ thử đồ.')
        if not (ls['y'] < le['y'] < lw['y']) or not (rs['y'] < re['y'] < rw['y']):
            warnings.append('Cánh tay không buông xuôi tự nhiên (có tay giơ lên hoặc gập ngược).')
        elif min_el_deg < 145.0:
            warnings.append(f'Khuỷu tay gập ({min_el_deg:.0f}°); cần buông tay thẳng tự nhiên.')
        if min_wh_gap < 0.12:
            warnings.append(f'Tay áp sát hông hoặc đút túi (khoảng hở {min_wh_gap:.2f}); cần tách tay nhẹ khỏi thân.')
    else:
        warnings.append('Không nhìn rõ hoàn toàn hai cổ tay; độ chính xác tay áo có thể giảm.')

    # Hip framing
    if max(lh['y'], rh['y']) > 0.94 * h:
        warnings.append('Vùng hông nằm sát mép dưới ảnh; nên chụp rõ xuống dưới hông.')

    if issues:
        return InputValidationResult(False, 'rejected', issues + warnings, metrics)
    if warnings:
        return InputValidationResult(True, 'warning', warnings, metrics)
    return InputValidationResult(True, 'ok', [], metrics)


def _sample_skin_and_parse(rgb, worn_mask, pose_info):
    """Parse anatomical regions (face, hair, neck skin, arm skin, hands, lower body, background).
    Uses adaptive person-specific skin color sampled from face/neck landmarks (never hardcoded skin RGB).
    """
    h, w = rgb.shape[:2]
    kps = pose_info['keypoints']
    ls, rs = kps['left_shoulder'], kps['right_shoulder']
    le, re = kps['left_elbow'], kps['right_elbow']
    lw, rw = kps['left_wrist'], kps['right_wrist']
    lh, rh = kps['left_hip'], kps['right_hip']
    nose = kps['nose']

    sh_w = max(20.0, float(np.hypot(ls['x'] - rs['x'], ls['y'] - rs['y'])))
    sh_mid = np.array([0.5 * (ls['x'] + rs['x']), 0.5 * (ls['y'] + rs['y'])], dtype=np.float32)

    # 1. Face mask (strictly protected ellipse around nose/eyes)
    face_mask = np.zeros((h, w), dtype=bool)
    if nose['conf'] >= 0.2:
        fx, fy = int(round(nose['x'])), int(round(nose['y']))
        rx, ry = max(8, int(round(0.24 * sh_w))), max(10, int(round(0.32 * sh_w)))
        cv2.ellipse(face_mask.view(np.uint8), (fx, fy), (rx, ry), 0, 0, 360, 1, -1)
    else:
        fx, fy = int(round(sh_mid[0])), max(10, int(round(sh_mid[1] - 0.55 * sh_w)))
        rx, ry = max(8, int(round(0.24 * sh_w))), max(10, int(round(0.30 * sh_w)))
        cv2.ellipse(face_mask.view(np.uint8), (fx, fy), (rx, ry), 0, 0, 360, 1, -1)

    # 2. Sample adaptive skin distribution from inner face & upper neck (excluding worn garment)
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    sample_zone = np.zeros((h, w), dtype=bool)
    cv2.ellipse(sample_zone.view(np.uint8), (fx, fy), (max(4, int(rx * 0.55)), max(5, int(ry * 0.55))), 0, 0, 360, 1, -1)
    sample_zone &= ~worn_mask
    # Restrict to plausible skin chroma in YCrCb to reject sunglasses/facial hair
    yc_skin = (ycrcb[:, :, 1] >= 128) & (ycrcb[:, :, 1] <= 178) & (ycrcb[:, :, 2] >= 75) & (ycrcb[:, :, 2] <= 135)
    seed_skin = sample_zone & yc_skin
    if seed_skin.sum() < 25:
        seed_skin = sample_zone
    if seed_skin.any():
        skin_rgb_med = np.median(rgb[seed_skin], axis=0).astype(np.float32)
        skin_lab_med = np.median(lab[seed_skin], axis=0).astype(np.float32)
        skin_lab_std = np.maximum(np.std(lab[seed_skin], axis=0), np.array([6.0, 3.5, 3.5], np.float32))
    else:
        skin_rgb_med = np.array([205.0, 165.0, 140.0], np.float32)
        skin_lab_med = np.array([72.0, 12.0, 16.0], np.float32)
        skin_lab_std = np.array([10.0, 5.0, 5.0], np.float32)

    # Mahalanobis-like Lab skin likelihood across image
    d_lab = np.sqrt(
        ((lab[:, :, 0] - skin_lab_med[0]) / (2.6 * skin_lab_std[0])) ** 2 +
        ((lab[:, :, 1] - skin_lab_med[1]) / (2.5 * skin_lab_std[1])) ** 2 +
        ((lab[:, :, 2] - skin_lab_med[2]) / (2.5 * skin_lab_std[2])) ** 2
    )
    skin_prob_mask = (d_lab <= 1.15) & yc_skin

    # 3. Neck skin corridor (between chin and shoulder line)
    neck_box = np.zeros((h, w), dtype=bool)
    nx0 = max(0, int(round(sh_mid[0] - 0.28 * sh_w)))
    nx1 = min(w, int(round(sh_mid[0] + 0.28 * sh_w)))
    ny0 = max(0, int(round(fy + 0.35 * ry)))
    ny1 = min(h, int(round(sh_mid[1] + 0.25 * sh_w)))
    neck_box[ny0:ny1, nx0:nx1] = True
    neck_skin_mask = (neck_box & skin_prob_mask & ~worn_mask)

    # 4. Arm skin & hands along shoulder->elbow->wrist corridors
    arm_corridor = np.zeros((h, w), dtype=bool)
    hand_mask = np.zeros((h, w), dtype=bool)
    arm_r = max(6, int(round(0.14 * sh_w)))
    hand_r = max(8, int(round(0.16 * sh_w)))
    for sh, el, wr in [(ls, le, lw), (rs, re, rw)]:
        if el['conf'] >= 0.25:
            cv2.line(arm_corridor.view(np.uint8), (int(sh['x']), int(sh['y'])), (int(el['x']), int(el['y'])), 1, arm_r * 2)
        if el['conf'] >= 0.25 and wr['conf'] >= 0.25:
            cv2.line(arm_corridor.view(np.uint8), (int(el['x']), int(el['y'])), (int(wr['x']), int(wr['y'])), 1, int(arm_r * 1.8))
            # Extend slightly past wrist to cover hand
            vx, vy = wr['x'] - el['x'], wr['y'] - el['y']
            norm = max(1.0, float(np.hypot(vx, vy)))
            hx, hy = int(round(wr['x'] + 0.25 * vx / norm * sh_w)), int(round(wr['y'] + 0.25 * vy / norm * sh_w))
            cv2.circle(hand_mask.view(np.uint8), (int(wr['x']), int(wr['y'])), hand_r, 1, -1)
            cv2.circle(hand_mask.view(np.uint8), (hx, hy), hand_r, 1, -1)

    arm_skin_mask = arm_corridor & skin_prob_mask & ~worn_mask
    hand_mask = hand_mask & skin_prob_mask & ~worn_mask

    # 5. Hair mask (connected dark/head-adjacent region around upper head/shoulders, never overwriting face skin)
    head_zone = np.zeros((h, w), dtype=bool)
    cv2.ellipse(head_zone.view(np.uint8), (fx, max(0, fy - int(0.10 * ry))), (int(rx * 1.75), int(ry * 1.65)), 0, 0, 360, 1, -1)
    # Sample hair color from top of head (above face ellipse)
    hair_seed_zone = np.zeros((h, w), dtype=bool)
    hy0 = max(0, fy - int(1.35 * ry))
    hy1 = max(hy0 + 2, fy - int(0.65 * ry))
    hair_seed_zone[hy0:hy1, max(0, fx - rx):min(w, fx + rx)] = True
    hair_seed_zone &= ~skin_prob_mask & ~worn_mask
    # Exclude obvious uniform studio background from hair
    b_lab = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]], axis=0)
    bg_med = np.median(b_lab, axis=0)
    d_bg = np.linalg.norm(lab - bg_med.reshape(1, 1, 3), axis=2)
    hair_seed_zone &= (d_bg > 12.0)
    hair_mask = np.zeros((h, w), dtype=bool)
    if hair_seed_zone.sum() >= 20:
        hair_lab_med = np.median(lab[hair_seed_zone], axis=0)
        cand_hair = (np.linalg.norm(lab - hair_lab_med.reshape(1, 1, 3), axis=2) < 22.0) & head_zone & ~face_mask & ~skin_prob_mask & (d_bg > 10.0)
        # Keep only hair connected to the upper head seed
        hair_mask = ndi.binary_propagation(hair_seed_zone, mask=cand_hair | hair_seed_zone)

    # 6. Lower body mask (below garment hem / hip line, inside person horizontal extent)
    ys_w = np.flatnonzero(worn_mask.any(axis=1))
    hem_y = int(ys_w.max()) if len(ys_w) else int(round(0.5 * (lh['y'] + rh['y'])))
    hip_y = int(round(0.5 * (lh['y'] + rh['y'])))
    lower_y = max(hem_y, hip_y)
    lower_body_mask = np.zeros((h, w), dtype=bool)
    lx0 = max(0, int(round(min(lh['x'], rh['x']) - 0.35 * sh_w)))
    lx1 = min(w, int(round(max(lh['x'], rh['x']) + 0.35 * sh_w)))
    lower_body_mask[min(h - 1, lower_y):, lx0:lx1] = True
    lower_body_mask &= ~worn_mask & (d_bg > 8.0)

    # 7. Background mask (pixels outside person body + close to border color)
    person_envelope = worn_mask | face_mask | hair_mask | neck_skin_mask | arm_skin_mask | hand_mask | lower_body_mask
    bg_mask = ~person_envelope

    return {
        'worn_garment': worn_mask,
        'face': face_mask,
        'hair': hair_mask,
        'neck_skin': neck_skin_mask,
        'arm_skin': arm_skin_mask,
        'hand': hand_mask,
        'skin': (face_mask | neck_skin_mask | arm_skin_mask | hand_mask),
        'lower_body': lower_body_mask,
        'background': bg_mask,
    }, skin_rgb_med, skin_lab_med


def compute_body_anchors(human: HumanAnalysis, product_analysis: GarmentAnalysis,
                         width_scale=1.0, length_scale=1.0):
    """Stage 4.4: Compute target try-on landmarks combining Pose + Worn Garment + New Garment Style.
    Does NOT lock oversize or long-sleeve target garments to a slim/short-sleeve worn shirt.
    """
    kps = human.pose['keypoints']
    h, w = human.worn_garment_mask.shape
    # Viewer-left = person's RIGHT side (right_shoulder/elbow/wrist/hip in COCO)
    # Viewer-right = person's LEFT side (left_shoulder/elbow/wrist/hip in COCO)
    v_sh_l = np.array([kps['right_shoulder']['x'], kps['right_shoulder']['y']], dtype=np.float32)
    v_sh_r = np.array([kps['left_shoulder']['x'], kps['left_shoulder']['y']], dtype=np.float32)
    v_el_l = np.array([kps['right_elbow']['x'], kps['right_elbow']['y']], dtype=np.float32)
    v_el_r = np.array([kps['left_elbow']['x'], kps['left_elbow']['y']], dtype=np.float32)
    v_wr_l = np.array([kps['right_wrist']['x'], kps['right_wrist']['y']], dtype=np.float32)
    v_wr_r = np.array([kps['left_wrist']['x'], kps['left_wrist']['y']], dtype=np.float32)
    v_hp_l = np.array([kps['right_hip']['x'], kps['right_hip']['y']], dtype=np.float32)
    v_hp_r = np.array([kps['left_hip']['x'], kps['left_hip']['y']], dtype=np.float32)

    sh_mid = 0.5 * (v_sh_l + v_sh_r)
    hp_mid = 0.5 * (v_hp_l + v_hp_r)
    sh_vec = v_sh_r - v_sh_l
    sh_w = max(20.0, float(np.linalg.norm(sh_vec)))
    sh_dir = sh_vec / sh_w
    torso_vec = hp_mid - sh_mid
    torso_h = max(30.0, float(np.linalg.norm(torso_vec)))
    down_dir = torso_vec / torso_h

    # Product aspect proportions (normalized by product shoulder width)
    plm = product_analysis.landmarks
    p_sh_w = max(10.0, float(np.hypot(plm['shoulder_right'][0] - plm['shoulder_left'][0],
                                      plm['shoulder_right'][1] - plm['shoulder_left'][1])))
    p_torso_h = max(15.0, float(0.5 * (plm['hem_left'][1] + plm['hem_right'][1]) -
                                0.5 * (plm['shoulder_left'][1] + plm['shoulder_right'][1])))
    p_hem_w = max(10.0, float(abs(plm['hem_right'][0] - plm['hem_left'][0])))
    p_neck_w = max(6.0, float(abs(plm['neck_right'][0] - plm['neck_left'][0])))
    p_neck_drop = max(2.0, float(plm['neck_center'][1] - 0.5 * (plm['neck_left'][1] + plm['neck_right'][1])))

    # Style expansion factors (oversize / hoodie / blazer naturally wider & slightly longer)
    style_w = width_scale * (1.14 if 'oversize' in product_analysis.garment_type or product_analysis.garment_type in ('hoodie', 'blazer') else 1.04)
    style_l = length_scale * (1.08 if product_analysis.garment_type in ('blazer', 'hoodie') else 1.00)

    # Outer shoulder points extend slightly past skeleton joint centers
    out_sh_l = v_sh_l - sh_dir * (0.14 * sh_w * style_w) - down_dir * (0.04 * torso_h)
    out_sh_r = v_sh_r + sh_dir * (0.14 * sh_w * style_w) - down_dir * (0.04 * torso_h)

    # True neck base anchored at pose shoulder midpoint shifted slightly upward
    neck_half = np.clip(0.5 * (p_neck_w / p_sh_w) * sh_w * 1.15, 0.16 * sh_w, 0.30 * sh_w)
    neck_top_y_offset = -0.14 * torso_h
    neck_left = sh_mid - sh_dir * neck_half + down_dir * neck_top_y_offset
    neck_right = sh_mid + sh_dir * neck_half + down_dir * neck_top_y_offset
    neck_drop_px = np.clip((p_neck_drop / p_sh_w) * sh_w * 1.15, 0.06 * torso_h, 0.42 * torso_h)
    neck_center = sh_mid + down_dir * (neck_top_y_offset + neck_drop_px)

    # Armpits anchored at body torso edge ~27% down from shoulder to hip
    armpit_y_frac = 0.27
    torso_half_upper = 0.50 * sh_w * style_w
    armpit_left = sh_mid - sh_dir * torso_half_upper + down_dir * (armpit_y_frac * torso_h)
    armpit_right = sh_mid + sh_dir * torso_half_upper + down_dir * (armpit_y_frac * torso_h)

    # Hem anchored to hip line scaled by product length proportion
    target_len = np.clip((p_torso_h / p_sh_w) * sh_w * style_l, 0.92 * torso_h, 1.32 * torso_h)
    hem_half = np.clip(0.5 * (p_hem_w / p_sh_w) * sh_w * style_w * 1.08, 0.44 * sh_w, 0.72 * sh_w)
    hem_center = sh_mid + down_dir * target_len
    hem_left = hem_center - sh_dir * hem_half
    hem_right = hem_center + sh_dir * hem_half

    anchors = {
        'neck_left': tuple(neck_left.tolist()),
        'neck_center': tuple(neck_center.tolist()),
        'neck_right': tuple(neck_right.tolist()),
        'shoulder_left': tuple(out_sh_l.tolist()),
        'shoulder_right': tuple(out_sh_r.tolist()),
        'armpit_left': tuple(armpit_left.tolist()),
        'armpit_right': tuple(armpit_right.tolist()),
        'hem_left': tuple(hem_left.tolist()),
        'hem_right': tuple(hem_right.tolist()),
    }

    # Sleeve cuffs follow BODY POSE ARMS according to NEW GARMENT sleeve_type (not old shirt sleeves!)
    if product_analysis.sleeve_type == 'sleeveless':
        for k in ('cuff_left_outer', 'cuff_left_inner', 'cuff_right_outer', 'cuff_right_inner'):
            anchors[k] = None
    else:
        for side, sh_pt, el_pt, wr_pt, ap_pt, sign in [
            ('left', out_sh_l, v_el_l, v_wr_l, armpit_left, -1.0),
            ('right', out_sh_r, v_el_r, v_wr_r, armpit_right, 1.0),
        ]:
            upper_vec = el_pt - sh_pt
            upper_len = max(15.0, float(np.linalg.norm(upper_vec)))
            fore_vec = wr_pt - el_pt
            fore_len = max(15.0, float(np.linalg.norm(fore_vec)))

            if product_analysis.sleeve_type == 'long':
                cuff_center = el_pt + 0.94 * fore_vec
                axis = fore_vec / fore_len
                cuff_half = 0.13 * sh_w * style_w
            else:
                # Short sleeve ends around 62% of upper arm (or slightly lower for oversize)
                frac = 0.76 if 'oversize' in product_analysis.garment_type else 0.62
                cuff_center = sh_pt + frac * upper_vec
                axis = upper_vec / upper_len
                cuff_half = 0.17 * sh_w * style_w

            # Perpendicular to arm axis pointing outward from body
            perp = np.array([-axis[1], axis[0]], dtype=np.float32)
            if np.dot(perp, sh_dir * sign) < 0:
                perp = -perp
            cuff_outer = cuff_center + perp * cuff_half
            cuff_inner = cuff_center - perp * cuff_half
            anchors[f'cuff_{side}_outer'] = tuple(cuff_outer.tolist())
            anchors[f'cuff_{side}_inner'] = tuple(cuff_inner.tolist())

    # Clamp safely inside image bounds
    for k, pt in list(anchors.items()):
        if pt is not None:
            anchors[k] = (float(np.clip(pt[0], 1, w - 2)), float(np.clip(pt[1], 1, h - 2)))
    return anchors


def analyze_human(rgb, mask_override=None, radius=0, backend='auto', pose_override=None):
    """Full Stage 4 pipeline: Person -> YOLO26s-seg -> Mask Refinement -> Pose -> Validation -> Parsing -> Worn Garment Analysis."""
    from processing import refine
    bgr = np.ascontiguousarray(rgb[:, :, ::-1])
    h, w = rgb.shape[:2]

    # 1. Pose detection (or manual user-edited skeleton) & Input Condition Validation
    if pose_override is not None:
        pose_info = pose_override
        pose_source = 'Khung xương thủ công'
    else:
        pose_info = pose_model.predict(bgr)
        pose_source = 'YOLO26n-pose'
    validation = validate_person_input(pose_info, rgb.shape)

    # 2. Person upper-garment segmentation (YOLO26s-seg baseline) + Mask Refinement
    seg_conf = None
    if mask_override is not None:
        raw_mask = np.asarray(mask_override, dtype=bool)
        seg_source = 'Mask thủ công / đã lưu'
    else:
        from upper_core import upper
        raw_mask, seg_conf = upper.predict(bgr)
        seg_source = 'YOLO26s-seg'
    refined_mask, alpha, used_backend = refine(bgr, raw_mask, radius, backend=backend)

    # 3. Reuse Stage 3 garment semantic analyzer on cutout worn garment (Section 4.1)
    cutout_rgb = rgb.copy()
    cutout_rgb[~refined_mask] = 245
    worn_analysis = analyze_garment(cutout_rgb, refined_mask)

    # 4. Anatomical body region parsing (skin, face, hair, arms, hands, lower body, background)
    body_regions, skin_rgb_med, skin_lab_med = _sample_skin_and_parse(rgb, refined_mask, pose_info)

    return HumanAnalysis(
        validation=validation,
        pose=pose_info,
        worn_garment_mask=refined_mask,
        worn_garment_alpha=alpha,
        worn_garment_analysis=worn_analysis,
        body_regions=body_regions,
        skin_rgb_median=skin_rgb_med,
        skin_lab_median=skin_lab_med,
        meta={
            'seg_source': seg_source,
            'pose_source': pose_source,
            'seg_confidence': seg_conf,
            'refinement_backend': used_backend,
            'width': w,
            'height': h,
        },
    )


def visualize_human_analysis(rgb, human: HumanAnalysis, anchors=None):
    out = rgb.copy()
    reg = human.body_regions
    out[reg['worn_garment']] = np.rint(out[reg['worn_garment']] * 0.68 + np.array([30, 185, 110]) * 0.32).astype(np.uint8)
    out[reg['face']] = np.rint(out[reg['face']] * 0.78 + np.array([240, 190, 50]) * 0.22).astype(np.uint8)
    out[reg['hair']] = np.rint(out[reg['hair']] * 0.75 + np.array([170, 70, 220]) * 0.25).astype(np.uint8)
    out[reg['arm_skin']] = np.rint(out[reg['arm_skin']] * 0.75 + np.array([50, 150, 240]) * 0.25).astype(np.uint8)
    r = max(3, round(min(rgb.shape[:2]) / 160))
    # Draw pose skeleton
    kps = human.pose.get('keypoints', {})
    edges = [
        ('left_shoulder', 'right_shoulder'), ('left_shoulder', 'left_elbow'), ('left_elbow', 'left_wrist'),
        ('right_shoulder', 'right_elbow'), ('right_elbow', 'right_wrist'),
        ('left_shoulder', 'left_hip'), ('right_shoulder', 'right_hip'), ('left_hip', 'right_hip'),
    ]
    for a, b in edges:
        if kps.get(a, {}).get('conf', 0) >= 0.25 and kps.get(b, {}).get('conf', 0) >= 0.25:
            cv2.line(out, (int(kps[a]['x']), int(kps[a]['y'])), (int(kps[b]['x']), int(kps[b]['y'])), (255, 255, 255), 2, cv2.LINE_AA)
    if anchors:
        for k, pt in anchors.items():
            if pt is not None:
                cv2.circle(out, (int(pt[0]), int(pt[1])), r + 1, (0, 0, 0), -1)
                cv2.circle(out, (int(pt[0]), int(pt[1])), r, (255, 120, 20), -1)
    return out
