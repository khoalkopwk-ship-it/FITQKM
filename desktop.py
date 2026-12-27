"""FITQKM desktop entry point.

Launches the offline PySide6 Precision Vision Studio UI (design-system/fitqkm/MASTER.md)
and retains the full offline CLI (`--tryon`, `--person`, `--product`) for reproducible evaluation.
"""
import argparse
import json
from pathlib import Path

from processing import analyze_person, analyze_product, save_result
from core.controller import TryOnConfig, TryOnController
from core.warping import WARP_METHODS
from core.inpainting import INPAINT_METHODS
from core.compositing import COLOR_PRESERVE_METHODS, COMPOSITE_METHODS

PRODUCT_METHODS = {
    "Hybrid (Stage 2C)": "hybrid",
    "Product U-Net (Stage 2C)": "unet",
    "Tự động (Truyền thống)": "auto",
    "Flood Fill": "flood",
    "Lab + Flood Fill": "lab",
    "Lab + GrabCut": "grabcut",
}


def main():
    p = argparse.ArgumentParser(description="FITQKM — Offline Desktop Virtual Try-On Studio & CLI")
    p.add_argument("--tryon", action="store_true", help="Chạy thử đồ trọn quy trình (CLI)")
    p.add_argument("--person", type=Path)
    p.add_argument("--mask", type=Path)
    p.add_argument("--product", type=Path)
    p.add_argument("--radius", type=int, default=0, choices=range(4))
    p.add_argument("--out", type=Path)
    p.add_argument("--product-method", choices=list(PRODUCT_METHODS.values()), default="hybrid")
    p.add_argument("--product-weights", type=Path)
    p.add_argument("--product-gt", type=Path)
    p.add_argument("--wear-mode", choices=["auto", "replace", "layer"], default="auto")
    p.add_argument("--engine", choices=["auto", "catvton", "classic_dip"], default="auto")
    p.add_argument("--quality", choices=["fast", "high"], default="fast")
    p.add_argument("--warp", choices=list(WARP_METHODS), default="piecewise_affine")
    p.add_argument("--inpaint", choices=list(INPAINT_METHODS), default="skin_aware_hybrid")
    p.add_argument("--composite", choices=list(COMPOSITE_METHODS), default="edge_aware")
    p.add_argument("--color-preserve", choices=list(COLOR_PRESERVE_METHODS), default="adaptive_cielab")
    p.add_argument("--no-detail-preserve", action="store_true")
    p.add_argument("--catvton-roi-crop", action="store_true", help="Dùng lại chế độ ROI crop Baseline")
    p.add_argument("--catvton-remote-url", type=str, default=None, help="URL Kaggle/Remote GPU Worker cho CatVTON (mặc định None = offline)")
    a = p.parse_args()

    if a.mask and not a.person:
        p.error("--mask cần --person")

    if a.tryon:
        if not a.person or not a.product:
            p.error("--tryon cần cả --person và --product")
        ctrl = TryOnController()
        cfg = TryOnConfig(
            tryon_engine=a.engine,
            catvton_quality=a.quality,
            catvton_full_frame=not a.catvton_roi_crop,
            catvton_remote_url=a.catvton_remote_url,
            color_preserve_method=a.color_preserve,
            preserve_logo_detail=not a.no_detail_preserve,
            product_method=a.product_method,
            product_weights=a.product_weights,
            wear_mode=a.wear_mode,
            warp_method=a.warp,
            inpaint_method=a.inpaint,
            composite_method=a.composite,
            person_radius=a.radius,
        )
        res = ctrl.run(a.person, a.product, config=cfg)
        print(json.dumps({"meta": res.meta, "visual_fit": res.visual_fit, "validation": res.validation}, ensure_ascii=False, indent=2))
        if a.out:
            print(TryOnController.save(res, a.out, "tryon"))
    elif a.person or a.product:
        for name, path in (("person", a.person), ("product", a.product)):
            if path:
                res = analyze_person(path, a.radius, a.mask) if name == "person" else analyze_product(
                    path, a.product_method, a.product_weights, a.product_gt, refine_unet=(a.product_method in ("unet", "hybrid"))
                )
                print(json.dumps(res.meta, ensure_ascii=False, indent=2))
                if a.out:
                    print(save_result(res, a.out, name))
    else:
        from core.ui_qt import launch_app
        raise SystemExit(launch_app())


if __name__ == "__main__":
    main()
