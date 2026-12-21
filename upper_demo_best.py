from pathlib import Path
import argparse

import app
import torch
import uvicorn

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent

WEIGHTS = ROOT / "upper_runs/train_upper/weights/best.pt"


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--conf", type=float, default=0.35)

    args = parser.parse_args()

    if not WEIGHTS.exists():
        raise FileNotFoundError(WEIGHTS)

    device = 0 if torch.cuda.is_available() else "cpu"

    print("=" * 55)
    print("ThuAo - Upper Clothing Segmentation")
    print("Weights:", WEIGHTS)
    print("Image size:", args.size)
    print("Confidence:", args.conf)
    print("CUDA:", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    app.weights = WEIGHTS
    app.model = YOLO(str(WEIGHTS))

    print("Classes:", app.model.names)
    print("=" * 55)

    def segment(im):

        result = app.model.predict(
            source=im.convert("RGB"),
            imgsz=args.size,
            conf=args.conf,
            device=device,
            retina_masks=True,
            verbose=False
        )[0]

        if result.masks is None:
            raise ValueError(
                "Không phát hiện được áo. "
                "Hãy sử dụng ảnh chính diện."
            )

        if len(result.masks.data) != 1:
            raise ValueError(
                "Phát hiện nhiều vùng áo. "
                "Vui lòng sử dụng ảnh một người."
            )

        mask = result.masks.data[0].cpu().numpy()

        return mask > 0.5

    app.segment = segment

    uvicorn.run(
        app.app,
        host="127.0.0.1",
        port=args.port
    )


if __name__ == "__main__":
    main()