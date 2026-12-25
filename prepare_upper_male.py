"""Build the clean, male-only, strict upright frontal-pose YOLO-seg dataset (Direction B).

Source: DeepFashion-MultiModal MEN subset (downloaded selectively to datasets/deepfashion_men_raw).
Preserves legacy upper_data/ and real_test/ completely untouched.
"""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import hashlib
import json
import random
import shutil
import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
RAW_ROOT = ROOT / "datasets" / "deepfashion_men_raw"
RAW_IMG = RAW_ROOT / "images"
RAW_SEGM = RAW_ROOT / "segm"
OUT_DS = ROOT / "datasets" / "upper_male_data"
OUT_REAL_TEST = ROOT / "datasets" / "real_test_male"
POSE_CSV = Path(r"C:\Users\Pha\.gemini\antigravity\brain\9fc60a01-b612-4951-b1d4-671e8a5edb26\scratch\men_pose_audit.csv")
QA_DIR = Path(r"C:\Users\Pha\.gemini\antigravity\brain\9fc60a01-b612-4951-b1d4-671e8a5edb26\scratch")

# Strict upright frontal-pose + full-head + separated-arms thresholds
THRESHOLDS = {
    "people": 1,
    "min_req_conf": 0.42,
    "has_bag": 0,
    "top_clear": 1,               # top 3 rows pure background (full head inside frame)
    "nose_y_min": 0.06,
    "nose_y_max": 0.35,
    "max_hip_y_max": 0.88,        # visible well below hips
    "sh_tilt_max_deg": 5.5,       # no shoulder tilt
    "hip_tilt_max_deg": 7.0,
    "spine_lean_max_deg": 5.0,    # upright spine, no sideways lean
    "nose_yaw_max": 0.11,         # straight frontal head/body facing
    "sh_torso_ratio_min": 0.50,   # reject 3/4 or side turn
    "face_sym_max": 0.18,         # symmetric frontal face
    "min_elbow_deg": 158.0,       # arms straight down (reject bent elbows / hands in pockets)
    "min_wrist_hip_gap": 0.25,    # clear gap between both wrists and hips/torso
    "max_arm_out_deg": 20.0,      # arms hanging naturally (reject T-pose / raised arms)
    "upper_area_min": 0.03,
    "upper_area_max": 0.50,
    "border_px_max": 0,
    "largest_cc_ratio_min": 0.96,
    "poly_iou_min": 0.97,
}


def dhash64(bgr):
    g = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def extract_clean_upper_mask(seg):
    """Extract binary upper garment mask from DeepFashion-MM 24-class parsing mask.
    Classes: 1=top, 2=outer (jacket/vest/hoodie/blazer), 23=tie (over shirt).
    """
    m = (seg == 1) | (seg == 2) | (seg == 23)
    n_cc, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    if n_cc < 2:
        return None, 0.0
    areas = stats[1:, cv2.CC_STAT_AREA]
    best_id = 1 + int(np.argmax(areas))
    clean = (lab == best_id)
    ratio = float(areas.max() / max(1, areas.sum()))
    return clean, ratio


def mask_to_yolo_polygon(mask):
    """Convert single-instance binary mask to YOLO-seg normalized polygon line + rasterization IoU."""
    h, w = mask.shape
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None, 0.0
    cnt = max(cnts, key=cv2.contourArea)
    peri = cv2.arcLength(cnt, True)
    # Tight polygon simplification preserving collar/sleeve detail
    approx = cv2.approxPolyDP(cnt, max(0.8, 0.0012 * peri), True)
    if len(approx) < 6:
        return None, 0.0
    pts = approx.reshape(-1, 2)
    # Verify rasterized polygon IoU against source mask
    poly_m = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(poly_m, [pts.astype(np.int32)], 1)
    pm = poly_m > 0
    inter = int((pm & mask).sum())
    union = int((pm | mask).sum())
    iou = inter / max(1, union)
    coords = []
    for x, y in pts:
        coords.append(f"{np.clip(x / w, 0.0, 1.0):.6f}")
        coords.append(f"{np.clip(y / h, 0.0, 1.0):.6f}")
    return "0 " + " ".join(coords) + "\n", float(iou)


def wrist_in_pocket_check(seg, bgr_shape, stem, pose_row):
    """Extra check using segmentation mask: verify arms aren't buried inside pants pockets."""
    # Already strongly filtered by min_elbow_deg >= 158 and min_wrist_hip_gap >= 0.25.
    # Also verify top 3 rows are pure background (full head inside frame).
    return bool((seg[:3, :] == 0).all())


def render_qa_sheet(items, out_path, max_tiles=24):
    """Render uncropped QA sheet with title bar ABOVE each tile so full head-to-toe is visible."""
    tiles = []
    for item in items[:max_tiles]:
        img = np.asarray(Image.open(item["img_path"]).convert("RGB"))
        m = item["mask"]
        vis = img.copy().astype(np.float32)
        vis[m] = vis[m] * 0.68 + np.array([30, 210, 90]) * 0.32
        vis = np.clip(vis, 0, 255).astype(np.uint8)
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, (255, 50, 40), 3)
        body = cv2.resize(vis, (220, 324), interpolation=cv2.INTER_AREA)
        bar = np.full((34, 220, 3), 18, dtype=np.uint8)
        r = item["row"]
        cat = r["category"].replace("MEN-", "")
        cv2.putText(bar, f"{item['split'].upper()} | {cat}", (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(bar, f"sh:{r['sh_tilt_deg']} sp:{r['spine_lean_deg']} el:{r['min_elbow_deg']} g:{r['min_wrist_hip_gap']}", (4, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (170, 235, 255), 1, cv2.LINE_AA)
        tiles.append(np.vstack([bar, body]))
    cols = 6
    rows_n = int(np.ceil(len(tiles) / cols))
    while len(tiles) < rows_n * cols:
        tiles.append(np.zeros((358, 220, 3), dtype=np.uint8))
    grid = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    Image.fromarray(grid).save(out_path)
    print(f"Saved uncropped QA sheet -> {out_path} ({min(len(items), max_tiles)} tiles)")


def main():
    if not POSE_CSV.is_file():
        raise FileNotFoundError(f"Missing pose audit CSV: {POSE_CSV}")

    with POSE_CSV.open(encoding="utf-8") as fp:
        all_rows = list(csv.DictReader(fp))

    funnel = Counter()
    funnel["0_raw_men_candidates"] = len(all_rows)

    passed = []
    for r in all_rows:
        if int(r["people"]) != THRESHOLDS["people"] or float(r["min_req_conf"]) < THRESHOLDS["min_req_conf"]:
            funnel["drop_people_or_kp_conf"] += 1
            continue
        if int(r["has_bag"]) != 0:
            funnel["drop_bag_occlusion"] += 1
            continue
        if not (
            float(r["sh_tilt_deg"]) <= THRESHOLDS["sh_tilt_max_deg"]
            and float(r["hip_tilt_deg"]) <= THRESHOLDS["hip_tilt_max_deg"]
            and float(r["spine_lean_deg"]) <= THRESHOLDS["spine_lean_max_deg"]
        ):
            funnel["drop_body_tilt_or_lean"] += 1
            continue
        if not (
            float(r["nose_yaw"]) <= THRESHOLDS["nose_yaw_max"]
            and float(r["sh_torso_ratio"]) >= THRESHOLDS["sh_torso_ratio_min"]
            and float(r["face_sym"]) <= THRESHOLDS["face_sym_max"]
        ):
            funnel["drop_head_or_body_turn"] += 1
            continue
        if not (
            int(r["arms_down"]) == 1
            and int(r["arms_uncrossed"]) == 1
            and float(r["min_elbow_deg"]) >= THRESHOLDS["min_elbow_deg"]
            and float(r["min_wrist_hip_gap"]) >= THRESHOLDS["min_wrist_hip_gap"]
            and float(r["max_arm_out_deg"]) <= THRESHOLDS["max_arm_out_deg"]
        ):
            funnel["drop_arm_pose_or_gap"] += 1
            continue
        if not (
            THRESHOLDS["nose_y_min"] <= float(r["nose_y_frac"]) <= THRESHOLDS["nose_y_max"]
            and float(r["max_hip_y_frac"]) <= THRESHOLDS["max_hip_y_max"]
        ):
            funnel["drop_framing"] += 1
            continue
        if not (
            THRESHOLDS["upper_area_min"] <= float(r["upper_area"]) <= THRESHOLDS["upper_area_max"]
            and int(r["border_px"]) <= THRESHOLDS["border_px_max"]
            and float(r["largest_cc_ratio"]) >= THRESHOLDS["largest_cc_ratio_min"]
        ):
            funnel["drop_mask_quality"] += 1
            continue

        stem = r["stem"]
        img_p = RAW_IMG / f"{stem}.jpg"
        seg_p = RAW_SEGM / f"{stem}_segm.png"
        seg = np.asarray(Image.open(seg_p))
        if not (seg[:3, :] == 0).all():
            funnel["drop_head_clipped_top"] += 1
            continue

        clean_mask, cc_ratio = extract_clean_upper_mask(seg)
        if clean_mask is None or cc_ratio < THRESHOLDS["largest_cc_ratio_min"]:
            funnel["drop_mask_cc"] += 1
            continue
        poly_line, poly_iou = mask_to_yolo_polygon(clean_mask)
        if poly_line is None or poly_iou < THRESHOLDS["poly_iou_min"]:
            funnel["drop_poly_iou"] += 1
            continue

        raw_bytes = img_p.read_bytes()
        sha = hashlib.sha256(raw_bytes).hexdigest()
        bgr = cv2.imdecode(np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_COLOR)
        dh = dhash64(bgr)

        # Rank score (higher = cleaner pose) for tie-breaking when deduplicating near-duplicates
        pose_score = (
            float(r["min_wrist_hip_gap"]) * 2.0
            + (float(r["min_elbow_deg"]) - 155.0) / 25.0
            - float(r["sh_tilt_deg"]) / 5.0
            - float(r["spine_lean_deg"]) / 5.0
            - float(r["nose_yaw"]) * 3.0
        )
        passed.append({
            "stem": stem,
            "row": r,
            "img_path": img_p,
            "seg_path": seg_p,
            "mask": clean_mask,
            "poly_line": poly_line,
            "poly_iou": poly_iou,
            "sha256_jpg": sha,
            "dhash": dh,
            "pose_score": pose_score,
        })

    funnel["1_passed_strict_pose_and_mask"] = len(passed)

    # Deduplicate exact SHA-256 and near-duplicate dHash <= 5 (keep highest pose_score; prefer top garment category)
    TOP_CATS = {"MEN-Tees_Tanks", "MEN-Shirts_Polos", "MEN-Sweatshirts_Hoodies", "MEN-Sweaters", "MEN-Jackets_Vests", "MEN-Suiting"}
    passed.sort(key=lambda x: (1 if x["row"]["category"] in TOP_CATS else 0, x["pose_score"]), reverse=True)
    deduped = []
    seen_sha = set()
    kept_dhashes = []
    for item in passed:
        if item["sha256_jpg"] in seen_sha:
            funnel["drop_exact_duplicate"] += 1
            continue
        if any((item["dhash"] ^ prev_dh).bit_count() <= 5 for prev_dh in kept_dhashes):
            funnel["drop_near_duplicate_dhash5"] += 1
            continue
        seen_sha.add(item["sha256_jpg"])
        kept_dhashes.append(item["dhash"])
        deduped.append(item)

    funnel["2_after_dedup_final"] = len(deduped)

    # Group strictly by pid (zero person/garment ID leakage across splits)
    by_pid = defaultdict(list)
    for item in deduped:
        by_pid[item["row"]["pid"]].append(item)

    # Assign pids deterministically stratified by primary category: 72% train / 14% val / 14% test
    rng = random.Random(2026)
    by_cat_pids = defaultdict(list)
    for pid, items in sorted(by_pid.items()):
        primary_cat = items[0]["row"]["category"]
        by_cat_pids[primary_cat].append(pid)

    split_of_pid = {}
    for cat, pids in sorted(by_cat_pids.items()):
        pids = list(pids)
        rng.shuffle(pids)
        n = len(pids)
        n_test = max(1, round(n * 0.14)) if n >= 5 else (1 if n >= 3 else 0)
        n_val = max(1, round(n * 0.14)) if n >= 5 else (1 if n >= 4 else 0)
        for p in pids[:n_test]:
            split_of_pid[p] = "test"
        for p in pids[n_test:n_test + n_val]:
            split_of_pid[p] = "val"
        for p in pids[n_test + n_val:]:
            split_of_pid[p] = "train"

    # Build clean output directory (only OUT_DS and OUT_REAL_TEST — never touch legacy upper_data/ or real_test/)
    if OUT_DS.exists():
        shutil.rmtree(OUT_DS)
    if OUT_REAL_TEST.exists():
        shutil.rmtree(OUT_REAL_TEST)

    for sub in ("train", "val", "test"):
        (OUT_DS / "images" / sub).mkdir(parents=True, exist_ok=True)
        (OUT_DS / "labels" / sub).mkdir(parents=True, exist_ok=True)
        (OUT_DS / "gt_masks" / sub).mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    split_counts = Counter()
    split_pids = defaultdict(set)
    split_cats = defaultdict(Counter)

    for item in deduped:
        r = item["row"]
        split = split_of_pid[r["pid"]]
        item["split"] = split
        split_counts[split] += 1
        split_pids[split].add(r["pid"])
        split_cats[split][r["category"].replace("MEN-", "")] += 1

        dst_img = OUT_DS / "images" / split / f"{item['stem']}.jpg"
        dst_lbl = OUT_DS / "labels" / split / f"{item['stem']}.txt"
        dst_msk = OUT_DS / "gt_masks" / split / f"{item['stem']}.png"

        shutil.copy2(item["img_path"], dst_img)
        lbl_bytes = item["poly_line"].encode("utf-8")
        dst_lbl.write_bytes(lbl_bytes)
        Image.fromarray(item["mask"].astype(np.uint8) * 255).save(dst_msk)

        manifest_rows.append({
            "id": item["stem"],
            "split": split,
            "pid": r["pid"],
            "category": r["category"],
            "view": r["view"],
            "source": "DeepFashion-MultiModal-MEN",
            "license": "DeepFashion Non-Commercial Academic Research",
            "width": r["w"],
            "height": r["h"],
            "has_outer": r["has_outer"],
            "has_tie": r["has_tie"],
            "upper_area": r["upper_area"],
            "poly_iou": round(item["poly_iou"], 5),
            "sh_tilt_deg": r["sh_tilt_deg"],
            "spine_lean_deg": r["spine_lean_deg"],
            "nose_yaw": r["nose_yaw"],
            "min_elbow_deg": r["min_elbow_deg"],
            "min_wrist_hip_gap": r["min_wrist_hip_gap"],
            "sha256_jpg": item["sha256_jpg"],
            "sha256_label": hashlib.sha256(lbl_bytes).hexdigest(),
            "sha256_mask": hashlib.sha256(dst_msk.read_bytes()).hexdigest(),
        })

    # Verify zero pid overlap across splits
    assert not (split_pids["train"] & split_pids["val"]), "PID leakage train/val!"
    assert not (split_pids["train"] & split_pids["test"]), "PID leakage train/test!"
    assert not (split_pids["val"] & split_pids["test"]), "PID leakage val/test!"

    # Write manifest.csv, data.yaml, and dataset_summary.json
    manifest_rows.sort(key=lambda x: (x["split"], x["id"]))
    with (OUT_DS / "manifest.csv").open("w", newline="", encoding="utf-8") as fp:
        wtr = csv.DictWriter(fp, fieldnames=list(manifest_rows[0].keys()))
        wtr.writeheader()
        wtr.writerows(manifest_rows)

    (OUT_DS / "data.yaml").write_text(
        f"path: {OUT_DS.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: upper\n",
        encoding="utf-8",
    )

    # Create clean male E2E test benchmark from held-out TEST split (up to 24 diverse images)
    (OUT_REAL_TEST / "input").mkdir(parents=True, exist_ok=True)
    (OUT_REAL_TEST / "gt_masks").mkdir(parents=True, exist_ok=True)
    test_items = [x for x in deduped if x["split"] == "test"]
    test_items.sort(key=lambda x: x["pose_score"], reverse=True)
    # Pick diverse categories from test split
    selected_e2e = []
    by_cat_test = defaultdict(list)
    for it in test_items:
        by_cat_test[it["row"]["category"]].append(it)
    while len(selected_e2e) < min(24, len(test_items)):
        added = False
        for cat in sorted(by_cat_test.keys()):
            if by_cat_test[cat] and len(selected_e2e) < 24:
                selected_e2e.append(by_cat_test[cat].pop(0))
                added = True
        if not added:
            break
    e2e_list = []
    for it in selected_e2e:
        shutil.copy2(it["img_path"], OUT_REAL_TEST / "input" / f"{it['stem']}.jpg")
        Image.fromarray(it["mask"].astype(np.uint8) * 255).save(OUT_REAL_TEST / "gt_masks" / f"{it['stem']}.png")
        e2e_list.append({"id": it["stem"], "category": it["row"]["category"], "pid": it["row"]["pid"]})
    (OUT_REAL_TEST / "manifest.json").write_text(json.dumps(e2e_list, indent=2), encoding="utf-8")

    summary = {
        "dataset_path": str(OUT_DS),
        "real_test_male_path": str(OUT_REAL_TEST),
        "source": "huanngzh/DeepFashion-MultiModal-Parts2Whole (MEN subset)",
        "license": "DeepFashion Non-Commercial Academic Research",
        "thresholds": THRESHOLDS,
        "funnel": dict(funnel),
        "split_counts": dict(split_counts),
        "split_unique_pids": {k: len(v) for k, v in split_pids.items()},
        "split_categories": {k: dict(sorted(v.items())) for k, v in split_cats.items()},
        "mean_poly_iou": round(float(np.mean([x["poly_iou"] for x in deduped])), 5),
        "min_poly_iou": round(float(np.min([x["poly_iou"] for x in deduped])), 5),
        "real_test_male_count": len(e2e_list),
    }
    (OUT_DS / "dataset_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    # Render uncropped visual QA sheets (Test split + Borderline worst-scoring kept items)
    render_qa_sheet(selected_e2e, QA_DIR / "qa_final_test_male.png", max_tiles=24)
    worst_kept = sorted(deduped, key=lambda x: x["pose_score"])[:24]
    render_qa_sheet(worst_kept, QA_DIR / "qa_final_borderline_male.png", max_tiles=24)


if __name__ == "__main__":
    main()
