"""FITQKM image-processing services. No UI, HTTP, or model loading at import."""
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from datetime import datetime
import json
import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage as ndi

LIMIT = 1000

@dataclass
class ImageResult:
    images: dict
    meta: dict

def read_image(path, mode="RGB"):
    path = Path(path)
    if path.stat().st_size > 24 * 1024 * 1024:
        raise ValueError("Ảnh vượt quá 24 MB.")
    with Image.open(path) as im:
        if min(im.size) < 32 or max(im.size) > 8192 or im.width * im.height > 12_000_000:
            raise ValueError("Ảnh cần từ 32 px, tối đa 12 MP và cạnh tối đa 8192 px.")
        original = ImageOps.exif_transpose(im).convert(mode)
        resized = original.copy()
        resized.thumbnail((LIMIT, LIMIT), Image.Resampling.LANCZOS)
        return np.asarray(resized).copy(), original.size

def read_mask(path, original_size, size):
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if im.size not in (original_size, size):
            raise ValueError(f"Mask có kích thước {im.size}, cần {original_size} hoặc {size}.")
        return np.asarray(im.convert("L").resize(size, Image.Resampling.NEAREST)) >= 128

def refine_scipy(bgr, mask, radius=None):
    """Portable morphology + guided filter, keeping the original narrow-band constraint."""
    m = np.asarray(mask, dtype=np.uint8)
    if m.shape != bgr.shape[:2] or not m.any() or m.all():
        raise ValueError("Mask rỗng, đầy hoặc khác kích thước ảnh.")
    r = int(np.clip(round(min(m.shape) / 480), 1, 5)) if radius is None else radius
    if not 1 <= r <= 6:
        raise ValueError("Radius cần từ 1 đến 6.")
    y, x = np.mgrid[-r:r+1, -r:r+1]
    footprint = np.abs(x) <= np.rint(np.sqrt(np.maximum(0, r*r-y*y)))
    erode = lambda a: ndi.minimum_filter(a, footprint=footprint, mode="constant", cval=1)
    dilate = lambda a: ndi.maximum_filter(a, footprint=footprint, mode="constant", cval=0)
    lo, hi = erode(m), dilate(m)
    clean = dilate(erode(erode(dilate(m)))).astype(np.float32)
    g = np.rint(bgr.astype(np.float32) @ np.array([.114,.587,.299], np.float32)) / 255
    mean = lambda a: ndi.uniform_filter(a.astype(np.float32), size=4*r+1, mode="mirror")
    G, P = mean(g), mean(clean)
    A = (mean(g*clean)-G*P)/(np.maximum(mean(g*g)-G*G,0)+.025**2)
    q = np.clip(mean(A)*g+mean(P-A*G), lo, hi)
    ref = q >= .5
    if not ref.any() or ref.all():
        raise ValueError("Mask sau tinh chỉnh không hợp lệ.")
    alpha = np.clip((q-.15)/.70,0,1)
    return ref, np.rint(255*alpha*alpha*(3-2*alpha)).astype(np.uint8)

def refine(bgr, mask, radius, backend="auto"):
    if backend not in ("auto", "opencv", "scipy"):
        raise ValueError("Backend không hợp lệ.")
    if backend != "scipy":
        try:
            from mask_refine import refine_mask
        except (ImportError, OSError):
            if backend == "opencv":
                raise
        else:
            refined, alpha = refine_mask(bgr, mask, radius or None)
            return refined, alpha, "OpenCV"
    refined, alpha = refine_scipy(bgr, mask, radius or None)
    return refined, alpha, "SciPy"

def analyze_person(path, radius=0, mask_path=None, backend="auto"):
    if radius not in (0,1,2,3):
        raise ValueError("Chọn radius 0–3.")
    start = perf_counter()
    rgb, original = read_image(path)
    bgr = np.ascontiguousarray(rgb[:,:,::-1])
    h,w = rgb.shape[:2]
    if mask_path is None:
        from upper_core import upper
        mask, confidence = upper.predict(bgr)
        source = "YOLO26s-seg"
        device, sha = upper.label, upper.sha
    else:
        mask = read_mask(mask_path, original, (w,h))
        confidence, device, sha = None, "CPU", None
        source = "Mask đã lưu (không chạy YOLO)"
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != (h,w) or not mask.any() or mask.all():
        raise ValueError("Mask không hợp lệ.")
    ref, alpha, used = refine(bgr, mask, radius, backend)
    overlay = rgb.copy()
    overlay[ref] = np.rint(rgb[ref]*.55+np.array([30,200,90])*.45).astype(np.uint8)
    delta = np.rint(rgb*.55).astype(np.uint8)
    delta[ref & ~mask] = [35,220,80]
    delta[mask & ~ref] = [230,65,65]
    images = {"person":rgb,"raw":mask.astype(np.uint8)*255,
              "refined":ref.astype(np.uint8)*255,"alpha":alpha,
              "overlay":overlay,"cutout":np.dstack([rgb,alpha]),"changes":delta}
    return ImageResult(images, {"source":source,"device":device,"sha256":sha,
        "confidence": None if confidence is None else float(confidence),
        "radius_requested":radius,"radius_used":radius or int(np.clip(round(min(h,w)/480),1,5)),
        "refinement_backend":used,"width":w,"height":h,
        "added_px":int((ref & ~mask).sum()),"removed_px":int((mask & ~ref).sum()),
        "iou_vs_raw":float((mask & ref).sum()/(mask | ref).sum()),
        "seconds":round(perf_counter()-start,4),"input":str(path),
        "mask_input":str(mask_path) if mask_path else None})

def analyze_product(path, method="auto", weights=None, gt_path=None, refine_unet=False):
    from product_seg import segment, flood, valid, iou, refine_product_mask, assess_mask_quality
    start=perf_counter()
    rgba,original=read_image(path,"RGBA")
    if method in ("unet", "hybrid") and rgba[:,:,3].min()>=128:
        import cv2
        from product_model import predict_product
        rgb=np.ascontiguousarray(rgba[:,:,:3]); mask,prob,info=predict_product(rgb,weights)
        if not valid(mask):
            if method=="unet":raise ValueError("Product U-Net không tạo mask hợp lệ.")
            mask = None
        selected_method = "Product U-Net"
        fallback_used = False
        warnings = []
        if mask is not None and (refine_unet or method == "hybrid"):
            ref_mask, alpha = refine_product_mask(rgb, mask, prob)
            mask = ref_mask
            selected_method = "Product U-Net + Boundary Refinement"
        elif mask is not None:
            alpha = np.rint(cv2.GaussianBlur(mask.astype(np.float32),(3,3),.55)*255).astype(np.uint8)

        # Compute GT-free quality diagnostics (Stage 2C.6)
        qual = assess_mask_quality(rgb, mask, prob) if mask is not None else {'quality_score': 0.0, 'is_anomalous': True, 'warnings': ['U-Net không tạo được mask hợp lệ.']}
        warnings.extend(qual['warnings'])

        # Hybrid quality-gated fallback (never uses Ground Truth)
        if method == "hybrid" and qual['is_anomalous']:
            candidates = []
            if mask is not None:
                candidates.append((selected_method, mask, alpha, qual['quality_score'], qual))
            for fb_method in ('flood', 'auto'):
                try:
                    fb_imgs, fb_meta = segment(rgba, fb_method)
                    fb_m = fb_imgs['mask'] > 0
                    fb_m_ref, fb_a_ref = refine_product_mask(rgb, fb_m, None)
                    fb_q = assess_mask_quality(rgb, fb_m_ref, None, peer_masks=[mask] if mask is not None else None)
                    candidates.append((f"Hybrid Fallback ({fb_meta['method']})", fb_m_ref, fb_a_ref, fb_q['quality_score'], fb_q))
                except Exception:
                    pass
            if not candidates:
                raise ValueError("Hybrid không tạo được mask hợp lệ.")
            best = max(candidates, key=lambda c: c[3])
            if best[0] != selected_method and best[3] >= qual['quality_score'] + 0.08:
                selected_method, mask, alpha, _, qual = best
                fallback_used = True
                warnings = list(qual['warnings']) + [f"Đã kích hoạt dự phòng Hybrid ({selected_method}) do dấu hiệu bất thường ở U-Net."]

        cut=rgba.copy();cut[:,:,3]=alpha;overlay=rgb.copy();overlay[mask]=np.rint(rgb[mask]*.65+np.array([30,190,105])*.35).astype(np.uint8)
        diff=(rgb*.55).astype(np.uint8)
        meta={
            "method": selected_method,
            "requested_method": method,
            "automation_mode": "automatic",
            "fallback_used": fallback_used,
            "area_fraction": float(mask.mean()),
            "quality_score": qual['quality_score'],
            "quality_diagnostics": {k: v for k, v in qual.items() if k != 'warnings'},
            "review_required": bool(qual['is_anomalous'] or fallback_used or warnings),
            "warnings": warnings,
            **info,
        }
        try:
            baseline=flood(rgb)
            if valid(baseline):
                diff[mask&~baseline]=[30,220,90];diff[baseline&~mask]=[230,55,55];meta["iou_vs_flood"]=iou(mask,baseline)
        except ValueError:pass
        images={"product":rgba,"mask":mask.astype(np.uint8)*255,"cutout":cut,"alpha":alpha,"overlay":overlay,"difference":diff}
    else:
        images,meta=segment(rgba,"auto" if method in ("unet","hybrid") else method)
        meta["automation_mode"]="automatic"
        if method in ("unet","hybrid"):meta["requested_method"]=method;meta["warnings"].append("Giữ alpha có sẵn, không chạy U-Net.")
    h,w=rgba.shape[:2]
    if gt_path is not None:
        from product_dataset import extended_metrics
        ref=read_mask(gt_path,original,(w,h));meta["reference_metrics"]=extended_metrics(images["mask"]>0,ref);meta["reference_path"]=str(gt_path)
    return ImageResult(images,{**meta,"width":w,"height":h,"seconds":round(perf_counter()-start,4),"input":str(path),"note":"Mask không chứa nhãn giải phẫu; cần kiểm tra cổ, ve áo và vùng mở."})

def save_result(result, directory, prefix):
    out=Path(directory)/f"{prefix}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out.mkdir(parents=True,exist_ok=False)
    for key,arr in result.images.items():
        Image.fromarray(arr).save(out/f"{key}.png")
    (out/"metrics.json").write_text(json.dumps(result.meta,ensure_ascii=False,indent=2),encoding="utf8")
    return out
