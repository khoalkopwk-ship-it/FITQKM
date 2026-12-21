from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent

MODEL = ROOT / "upper_runs/train_upper/weights/best.pt"

INPUT = ROOT / "real_test/input"
OUTPUT = ROOT / "real_test/output"
MASKS = ROOT / "real_test/masks"
CUTOUT = ROOT / "real_test/cutout"

for folder in [INPUT, OUTPUT, MASKS, CUTOUT]:
    folder.mkdir(parents=True, exist_ok=True)

if not MODEL.exists():
    raise FileNotFoundError(MODEL)

model = YOLO(str(MODEL))

device = 0 if torch.cuda.is_available() else "cpu"

print("Model:", MODEL)
print("Device:", device)
print("Classes:", model.names)

extensions = {".jpg", ".jpeg", ".png", ".webp"}

images = [
    p for p in INPUT.iterdir()
    if p.suffix.lower() in extensions
]

if not images:
    raise SystemExit("No input images found.")

success = 0
failed = 0


def save_image(path, image):
    ok, data = cv2.imencode(path.suffix, image)

    if not ok:
        raise ValueError(f"Cannot encode {path}")

    data.tofile(str(path))


for path in images:

    image = cv2.imdecode(
        np.fromfile(str(path), dtype=np.uint8),
        cv2.IMREAD_COLOR
    )

    if image is None:
        print("[INVALID]", path.name)
        failed += 1
        continue

    result = model.predict(
        source=image,
        imgsz=512,
        conf=0.35,
        device=device,
        retina_masks=True,
        verbose=False
    )[0]

    if result.masks is None or len(result.masks.data) != 1:
        count = 0 if result.masks is None else len(result.masks.data)
        print(f"[CHECK] {path.name}: {count} masks")
        save_image(
            OUTPUT / f"{path.name}_check.jpg",
            result.plot()
        )
        failed += 1
        continue

    mask = result.masks.data[0].cpu().numpy()

    mask = (mask > 0.5).astype(np.uint8) * 255

    if mask.shape != image.shape[:2]:
        mask = cv2.resize(
            mask,
            (image.shape[1], image.shape[0]),
            interpolation=cv2.INTER_NEAREST
        )

    confidence = float(result.boxes.conf[0])

    # Binary mask
    save_image(
        MASKS / f"{path.name}_mask.png",
        mask
    )

    # Transparent garment
    cutout = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2BGRA
    )

    cutout[:, :, 3] = mask

    save_image(
        CUTOUT / f"{path.name}_cutout.png",
        cutout
    )

    # Mask overlay
    overlay = image.copy()

    color = np.array(
        [0, 220, 80],
        dtype=np.float32
    )

    selected = mask > 0

    overlay[selected] = (
        image[selected] * 0.55 + color * 0.45
    ).astype(np.uint8)

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    cv2.drawContours(
        overlay,
        contours,
        -1,
        (0, 0, 255),
        2
    )

    cv2.putText(
        overlay,
        f"Upper: {confidence:.3f}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    comparison = np.hstack([image, overlay])

    save_image(
        OUTPUT / f"{path.name}_result.jpg",
        comparison
    )

    print(f"[OK] {path.name}: {confidence:.4f}")

    success += 1

print("\n========== SUMMARY ==========")
print("Total:", len(images))
print("Exactly one mask:", success)
print("Need review:", failed)
print("Detection rate:", round(success / len(images) * 100, 2), "%")