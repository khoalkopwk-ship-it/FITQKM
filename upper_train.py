"""Train and validate YOLO26s-seg for single-class `upper` segmentation.

Supports retraining cleanly from pretrained `yolo26s-seg.pt` on the new male-only strict-pose
dataset (`datasets/upper_male_data`) while preserving legacy `upper_data/` and
`upper_runs/train_upper/` untouched.
"""
from collections import Counter
from pathlib import Path
import argparse
import csv
import hashlib
import os

ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = ROOT / "datasets" / "upper_male_data"
DEFAULT_BASE_WEIGHTS = ROOT / "yolo26s-seg.pt"


def verify(ds: Path):
    manifest = ds / "manifest.csv"
    if not manifest.is_file():
        raise FileNotFoundError(f"Missing manifest.csv in {ds}")
    counts = Counter()
    seen_sha = set()
    pids_by_split = {}
    with manifest.open(encoding="utf-8") as fp:
        for r in csv.DictReader(fp):
            sub = r["split"]
            counts[sub] += 1
            if "pid" in r and r["pid"]:
                pids_by_split.setdefault(sub, set()).add(r["pid"])
            for folder, ext, key in [("images", ".jpg", "sha256_jpg"), ("labels", ".txt", "sha256_label")]:
                p = ds / folder / sub / (r["id"] + ext)
                if not p.is_file():
                    raise FileNotFoundError(f"Missing dataset file: {p}")
                if hashlib.sha256(p.read_bytes()).hexdigest() != r[key]:
                    raise ValueError(f"Checksum mismatch: {p}")
            if r["sha256_jpg"] in seen_sha:
                raise ValueError(f"Duplicate image SHA-256: {r['id']}")
            seen_sha.add(r["sha256_jpg"])

    for sub, n in counts.items():
        for folder in ["images", "labels"]:
            actual = len(list((ds / folder / sub).glob("*")))
            if actual != n:
                raise ValueError(f"Unexpected file count in {folder}/{sub}: {actual} != {n}")

    # Verify zero PID overlap across train/val/test if pid column exists
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        overlap = pids_by_split.get(a, set()) & pids_by_split.get(b, set())
        if overlap:
            raise ValueError(f"PID leakage between {a} and {b}: {len(overlap)} shared IDs")

    print("Manifest verified OK:", dict(counts))
    return dict(counts)


def build_parser():
    parser = argparse.ArgumentParser(
        description="Huấn luyện và đánh giá YOLO26s-seg phân vùng áo thân trên (1 lớp `upper`).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # Chế độ chạy & đường dẫn
    parser.add_argument("--train", action="store_true", help="Chạy huấn luyện mô hình")
    parser.add_argument("--test", type=Path, help="Đánh giá checkpoint .pt trên tập test của --data")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATASET, help="Thư mục dataset chứa data.yaml và manifest.csv")
    parser.add_argument("--weights", type=Path, default=DEFAULT_BASE_WEIGHTS, help="Trọng số khởi tạo (mặc định yolo26s-seg.pt để train lại từ đầu)")
    parser.add_argument("--run-name", type=str, default="train_upper_male", help="Tên thư mục lưu kết quả dưới upper_runs/")
    parser.add_argument("--exist-ok", action="store_true", help="Cho phép ghi tiếp/đè vào --run-name nếu đã tồn tại (không áp dụng cho train_upper)")
    parser.add_argument("--resume", action="store_true", help="Tiếp tục huấn luyện từ checkpoint last.pt truyền vào --weights")

    # Siêu tham số huấn luyện chính
    parser.add_argument("--size", type=int, default=512, help="Kích thước ảnh đầu vào (imgsz), ví dụ: 512, 640")
    parser.add_argument("--epochs", type=int, default=80, help="Số epoch tối đa")
    parser.add_argument("--batch", type=int, default=8, help="Batch size (RTX 3060 12GB: 8 ở 512px dùng ~2.2GB VRAM; có thể tăng 12-16)")
    parser.add_argument("--patience", type=int, default=20, help="Số epoch dừng sớm (early stopping) nếu val không cải thiện")
    parser.add_argument("--optimizer", type=str, default="auto", choices=["auto", "SGD", "Adam", "AdamW", "MuSGD"], help="Thuật toán tối ưu")
    parser.add_argument("--lr0", type=float, default=0.01, help="Learning rate khởi đầu")
    parser.add_argument("--lrf", type=float, default=0.01, help="Hệ số learning rate cuối (final_lr = lr0 * lrf)")
    parser.add_argument("--weight-decay", type=float, default=0.0005, help="Hệ số weight decay")
    parser.add_argument("--freeze", type=int, default=0, help="Số layer backbone cần đóng băng (0 = train toàn bộ)")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed để tái lập kết quả")

    # Augmentation (giữ sát tư thế mẫu nam đứng thẳng chính diện)
    parser.add_argument("--fliplr", type=float, default=0.5, help="Xác suất lật ngang (0.0 - 1.0)")
    parser.add_argument("--degrees", type=float, default=3.0, help="Biên độ xoay tối đa (+/- độ)")
    parser.add_argument("--scale", type=float, default=0.18, help="Biên độ phóng to/thu nhỏ (+/- tỷ lệ)")
    parser.add_argument("--translate", type=float, default=0.06, help="Biên độ tịnh tiến (+/- tỷ lệ)")
    parser.add_argument("--mosaic", type=float, default=0.0, help="Xác suất Mosaic (khuyến nghị 0.0 cho ảnh 1 người chính diện)")
    parser.add_argument("--mixup", type=float, default=0.0, help="Xác suất MixUp (khuyến nghị 0.0)")
    parser.add_argument("--hsv-h", type=float, default=0.015, help="Biến đổi Hue")
    parser.add_argument("--hsv-s", type=float, default=0.4, help="Biến đổi Saturation")
    parser.add_argument("--hsv-v", type=float, default=0.35, help="Biến đổi Brightness/Value")

    # Phần cứng & hiệu năng
    parser.add_argument("--device", type=str, default="0", help="Thiết bị: '0' (GPU 0) hoặc 'cpu'")
    parser.add_argument("--workers", type=int, default=0, help="Số DataLoader workers (0 ổn định nhất trên Windows)")
    parser.add_argument("--no-amp", action="store_true", help="Tắt Automatic Mixed Precision (FP16)")
    parser.add_argument("--cache", action="store_true", help="Cache ảnh vào RAM để train nhanh hơn")
    return parser


def main():
    args = build_parser().parse_args()
    ds = args.data.resolve()
    verify(ds)
    if not args.train and not args.test:
        return

    os.environ.setdefault("YOLO_OFFLINE", "1")
    import torch
    from ultralytics import YOLO

    device = 0 if (args.device == "0" and torch.cuda.is_available()) else args.device
    if args.device != "cpu" and not torch.cuda.is_available():
        raise SystemExit("Không phát hiện CUDA. Hãy dùng --device cpu hoặc kiểm tra PyTorch CUDA.")

    opts = dict(
        data=str(ds / "data.yaml"),
        device=device,
        imgsz=args.size,
        batch=args.batch,
        workers=args.workers,
        project=str(ROOT / "upper_runs"),
    )

    if args.test:
        YOLO(str(args.test)).val(split="test", name=f"test_{args.run_name}", exist_ok=True, **opts)
        return

    if not args.weights.is_file():
        raise FileNotFoundError(f"Missing initial weights: {args.weights}")

    # Bảo vệ tuyệt đối baseline cũ upper_runs/train_upper
    if args.run_name == "train_upper":
        raise ValueError("Từ chối ghi đè baseline cũ 'train_upper'. Hãy đặt --run-name khác.")

    net = YOLO(str(args.weights))
    net.train(
        **opts,
        name=args.run_name,
        exist_ok=args.exist_ok,
        resume=args.resume,
        epochs=args.epochs,
        cache=args.cache,
        amp=not args.no_amp,
        optimizer=args.optimizer,
        lr0=args.lr0,
        lrf=args.lrf,
        weight_decay=args.weight_decay,
        freeze=args.freeze,
        mosaic=args.mosaic,
        mixup=args.mixup,
        fliplr=args.fliplr,
        scale=args.scale,
        translate=args.translate,
        degrees=args.degrees,
        hsv_h=args.hsv_h,
        hsv_s=args.hsv_s,
        hsv_v=args.hsv_v,
        patience=args.patience,
        seed=args.seed,
        deterministic=True,
        plots=True,
    )
    best = Path(net.trainer.best)
    print("Best checkpoint:", best)
    print("Best SHA-256:", hashlib.sha256(best.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
