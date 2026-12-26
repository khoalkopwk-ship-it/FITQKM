"""Human-in-the-Loop Active Learning Feedback Store.

Safely accumulates manually corrected product masks, person upper-garment masks,
and human pose skeletons into `datasets/human_feedback/` for future model retraining
(`train_product.py`, `upper_train.py`, `YOLO26n-pose`) WITHOUT ever touching or
overwriting original Ground Truth datasets or locked Test splits.
"""
from datetime import datetime
from pathlib import Path
import csv
import hashlib
import json
import os
import cv2
import numpy as np
from PIL import Image, ImageOps

from core.human_analysis.body import COCO_NAMES

ROOT = Path(__file__).resolve().parents[1]
FEEDBACK_ROOT = ROOT / "datasets" / "human_feedback"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_write_csv(csv_path: Path, fieldnames: list[str], rows: list[dict]):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = csv_path.with_suffix(".tmp.csv")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, csv_path)


def _read_csv_rows(csv_path: Path) -> list[dict]:
    if not csv_path.is_file():
        return []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _save_source_image_copy(src_path: Path, images_dir: Path) -> tuple[Path, str, tuple[int, int]]:
    """Save an EXIF-normalized RGB copy keyed by SHA-256 prefix so duplicates never clash."""
    images_dir.mkdir(parents=True, exist_ok=True)
    src_path = Path(src_path)
    with Image.open(src_path) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
    raw_bytes = rgb.tobytes()
    img_hash = _sha256_bytes(raw_bytes)
    stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in src_path.stem)[:40] or "sample"
    dst_img = images_dir / f"{stem}_{img_hash[:10]}.png"
    if not dst_img.is_file():
        tmp = dst_img.with_suffix(".tmp.png")
        rgb.save(tmp)
        os.replace(tmp, dst_img)
    return dst_img, _sha256_file(dst_img), rgb.size


def _mask_to_yolo_polygons(mask_u8: np.ndarray, class_id: int = 0) -> list[str]:
    """Convert binary 0/255 mask into normalized YOLO segmentation polygon lines."""
    h, w = mask_u8.shape[:2]
    cnts, _ = cv2.findContours((mask_u8 > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lines = []
    min_area = max(32.0, 0.0005 * h * w)
    for cnt in sorted(cnts, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(cnt) < min_area:
            continue
        eps = max(1.0, 0.002 * cv2.arcLength(cnt, True))
        approx = cv2.approxPolyDP(cnt, eps, True).reshape(-1, 2)
        if len(approx) < 3:
            continue
        coords = []
        for x, y in approx:
            coords.append(f"{np.clip(x / w, 0.0, 1.0):.6f}")
            coords.append(f"{np.clip(y / h, 0.0, 1.0):.6f}")
        lines.append(f"{class_id} " + " ".join(coords))
    return lines


def save_product_mask_feedback(
    image_path: Path,
    mask_bool: np.ndarray,
    category: str = "unclassified",
    notes: str = "",
    base_dir: Path | None = None,
) -> dict:
    """Save a human-corrected product segmentation mask for future `train_product.py` fine-tuning."""
    root = Path(base_dir) if base_dir is not None else (FEEDBACK_ROOT / "product_seg")
    img_dir = root / "images"
    mask_dir = root / "masks"
    mask_dir.mkdir(parents=True, exist_ok=True)

    dst_img, img_sha, (w, h) = _save_source_image_copy(Path(image_path), img_dir)
    m = np.asarray(mask_bool, dtype=bool)
    if m.shape != (h, w):
        raise ValueError(f"Kích thước mask {m.shape[::-1]} không khớp ảnh gốc {(w, h)}.")
    cov = float(m.mean())
    if not (0.003 < cov < 0.98):
        raise ValueError(f"Mask không hợp lệ (độ phủ {cov:.1%}); cần mask có vùng áo rõ ràng.")

    m_u8 = (m.astype(np.uint8) * 255)
    dst_mask = mask_dir / dst_img.name
    tmp_m = dst_mask.with_suffix(".tmp.png")
    Image.fromarray(m_u8, mode="L").save(tmp_m)
    os.replace(tmp_m, dst_mask)
    mask_sha = _sha256_file(dst_mask)

    fields = [
        "image", "mask", "sha256", "mask_sha256", "category", "coverage",
        "split", "quality", "annotation", "original_path", "notes", "updated_at",
    ]
    csv_path = root / "labels.csv"
    rows = {r["image"]: r for r in _read_csv_rows(csv_path)}
    rel_img = dst_img.relative_to(root).as_posix()
    rel_mask = dst_mask.relative_to(root).as_posix()
    row = {
        "image": rel_img,
        "mask": rel_mask,
        "sha256": img_sha,
        "mask_sha256": mask_sha,
        "category": category or "unclassified",
        "coverage": f"{cov:.4f}",
        "split": "train_candidate",
        "quality": "human_corrected",
        "annotation": "desktop_manual_feedback",
        "original_path": str(Path(image_path)),
        "notes": notes,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    rows[rel_img] = row
    _atomic_write_csv(csv_path, fields, list(rows.values()))
    return {"saved_dir": str(root), "image": str(dst_img), "mask": str(dst_mask), "row": row}


def save_person_mask_feedback(
    image_path: Path,
    mask_bool: np.ndarray,
    notes: str = "",
    base_dir: Path | None = None,
) -> dict:
    """Save a human-corrected person upper-garment mask + YOLO-seg polygon label for `upper_train.py`."""
    root = Path(base_dir) if base_dir is not None else (FEEDBACK_ROOT / "person_seg")
    img_dir = root / "images"
    mask_dir = root / "masks"
    lbl_dir = root / "yolo_labels"
    mask_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    dst_img, img_sha, (w, h) = _save_source_image_copy(Path(image_path), img_dir)
    m = np.asarray(mask_bool, dtype=bool)
    if m.shape != (h, w):
        raise ValueError(f"Kích thước mask {m.shape[::-1]} không khớp ảnh gốc {(w, h)}.")
    cov = float(m.mean())
    if not (0.003 < cov < 0.95):
        raise ValueError(f"Mask áo người mẫu không hợp lệ (độ phủ {cov:.1%}).")

    m_u8 = (m.astype(np.uint8) * 255)
    dst_mask = mask_dir / dst_img.name
    tmp_m = dst_mask.with_suffix(".tmp.png")
    Image.fromarray(m_u8, mode="L").save(tmp_m)
    os.replace(tmp_m, dst_mask)
    mask_sha = _sha256_file(dst_mask)

    poly_lines = _mask_to_yolo_polygons(m_u8, class_id=0)
    dst_txt = lbl_dir / dst_img.with_suffix(".txt").name
    dst_txt.write_text("\n".join(poly_lines) + ("\n" if poly_lines else ""), encoding="utf-8")

    fields = [
        "image", "mask", "yolo_label", "sha256", "mask_sha256", "coverage",
        "polygons", "split", "quality", "original_path", "notes", "updated_at",
    ]
    csv_path = root / "manifest.csv"
    rows = {r["image"]: r for r in _read_csv_rows(csv_path)}
    rel_img = dst_img.relative_to(root).as_posix()
    row = {
        "image": rel_img,
        "mask": dst_mask.relative_to(root).as_posix(),
        "yolo_label": dst_txt.relative_to(root).as_posix(),
        "sha256": img_sha,
        "mask_sha256": mask_sha,
        "coverage": f"{cov:.4f}",
        "polygons": str(len(poly_lines)),
        "split": "train_candidate",
        "quality": "human_corrected",
        "original_path": str(Path(image_path)),
        "notes": notes,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    rows[rel_img] = row
    _atomic_write_csv(csv_path, fields, list(rows.values()))
    return {"saved_dir": str(root), "image": str(dst_img), "mask": str(dst_mask), "yolo_label": str(dst_txt), "row": row}


def save_pose_feedback(
    image_path: Path,
    pose_info: dict,
    notes: str = "",
    base_dir: Path | None = None,
) -> dict:
    """Save human-corrected 17 COCO keypoints in both JSON and YOLO-Pose `.txt` format."""
    root = Path(base_dir) if base_dir is not None else (FEEDBACK_ROOT / "pose")
    img_dir = root / "images"
    json_dir = root / "keypoints_json"
    lbl_dir = root / "yolo_labels"
    json_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    dst_img, img_sha, (w, h) = _save_source_image_copy(Path(image_path), img_dir)
    kps = pose_info.get("keypoints", {})
    if not kps:
        raise ValueError("Không có dữ liệu khung xương để lưu.")

    # Compute bounding box from visible keypoints or provided box
    box = pose_info.get("box")
    vis_pts = [(float(kps[n]["x"]), float(kps[n]["y"])) for n in COCO_NAMES if n in kps and float(kps[n].get("conf", 0.0)) > 0.05]
    if not vis_pts:
        raise ValueError("Cần ít nhất 1 khớp xương hợp lệ để lưu nhãn.")
    if box is None or len(box) != 4:
        xs = [p[0] for p in vis_pts]
        ys = [p[1] for p in vis_pts]
        pad_x = max(12.0, 0.12 * (max(xs) - min(xs) + 1.0))
        pad_y = max(12.0, 0.10 * (max(ys) - min(ys) + 1.0))
        box = [
            max(0.0, min(xs) - pad_x),
            max(0.0, min(ys) - pad_y),
            min(float(w), max(xs) + pad_x),
            min(float(h), max(ys) + pad_y),
        ]

    bx0, by0, bx1, by1 = [float(v) for v in box]
    cx = np.clip(0.5 * (bx0 + bx1) / w, 0.0, 1.0)
    cy = np.clip(0.5 * (by0 + by1) / h, 0.0, 1.0)
    bw = np.clip(max(1.0, bx1 - bx0) / w, 0.0, 1.0)
    bh = np.clip(max(1.0, by1 - by0) / h, 0.0, 1.0)

    tokens = ["0", f"{cx:.6f}", f"{cy:.6f}", f"{bw:.6f}", f"{bh:.6f}"]
    clean_kps = {}
    for name in COCO_NAMES:
        pt = kps.get(name, {"x": 0.0, "y": 0.0, "conf": 0.0})
        conf = float(pt.get("conf", 0.0))
        if conf > 0.05:
            x = float(np.clip(pt["x"], 0.0, w - 1))
            y = float(np.clip(pt["y"], 0.0, h - 1))
            v = 2
            tokens.extend([f"{x / w:.6f}", f"{y / h:.6f}", str(v)])
            clean_kps[name] = {"x": round(x, 2), "y": round(y, 2), "conf": round(conf, 4), "visibility": v}
        else:
            tokens.extend(["0.000000", "0.000000", "0"])
            clean_kps[name] = {"x": 0.0, "y": 0.0, "conf": 0.0, "visibility": 0}

    dst_txt = lbl_dir / dst_img.with_suffix(".txt").name
    dst_txt.write_text(" ".join(tokens) + "\n", encoding="utf-8")

    dst_json = json_dir / dst_img.with_suffix(".json").name
    payload = {
        "image": dst_img.name,
        "width": w,
        "height": h,
        "sha256": img_sha,
        "box_xyxy": [round(bx0, 2), round(by0, 2), round(bx1, 2), round(by1, 2)],
        "keypoints": clean_kps,
        "annotation": "desktop_manual_feedback",
        "notes": notes,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    dst_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    fields = [
        "image", "yolo_label", "keypoints_json", "sha256", "visible_keypoints",
        "split", "quality", "original_path", "notes", "updated_at",
    ]
    csv_path = root / "manifest.csv"
    rows = {r["image"]: r for r in _read_csv_rows(csv_path)}
    rel_img = dst_img.relative_to(root).as_posix()
    row = {
        "image": rel_img,
        "yolo_label": dst_txt.relative_to(root).as_posix(),
        "keypoints_json": dst_json.relative_to(root).as_posix(),
        "sha256": img_sha,
        "visible_keypoints": str(len(vis_pts)),
        "split": "train_candidate",
        "quality": "human_corrected",
        "original_path": str(Path(image_path)),
        "notes": notes,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    rows[rel_img] = row
    _atomic_write_csv(csv_path, fields, list(rows.values()))
    return {"saved_dir": str(root), "image": str(dst_img), "yolo_label": str(dst_txt), "json": str(dst_json), "row": row}


def get_feedback_counts(base_dir: Path | None = None) -> dict:
    """Return live counts of accumulated human-corrected samples ready for future retraining."""
    root = Path(base_dir) if base_dir is not None else FEEDBACK_ROOT
    return {
        "product_seg": len(_read_csv_rows(root / "product_seg" / "labels.csv")),
        "person_seg": len(_read_csv_rows(root / "person_seg" / "manifest.csv")),
        "pose": len(_read_csv_rows(root / "pose" / "manifest.csv")),
        "root": str(root),
    }
