"""Stage 9: Application Controller orchestrating the full offline FITQKM Virtual Try-On pipeline."""
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
import json
import psutil
import numpy as np
from PIL import Image

from processing import read_image, analyze_product
from core.garment_analysis import analyze_garment, visualize_garment_analysis
from core.human_analysis import analyze_human, compute_body_anchors, visualize_human_analysis
from core.warping import warp_garment, build_smart_agnostic_mask, catvton_available, catvton_engine
from core.occlusion import build_intermediate_masks
from core.inpainting import restore_exposed_regions
from core.compositing import composite_tryon
from core.evaluation import assess_visual_fit


@dataclass
class TryOnConfig:
    tryon_engine: str = 'auto'  # 'auto' (catvton if available else classic_dip), 'catvton', 'classic_dip'
    catvton_quality: str = 'fast'  # 'fast' (576x768 ROI ~15s) or 'high' (768x1024 ROI ~38s)
    catvton_seed: int = 42
    product_method: str = 'hybrid'
    product_weights: Path | None = None
    wear_mode: str = 'auto'  # 'auto', 'replace', 'layer'
    garment_type: str | None = None
    sleeve_type: str | None = None
    neckline_type: str | None = None
    warp_method: str = 'piecewise_affine'
    inpaint_method: str = 'skin_aware_hybrid'
    composite_method: str = 'edge_aware'
    width_scale: float = 1.0
    length_scale: float = 1.0
    harmonize_strength: float = 0.65
    shadow_strength: float = 0.12
    person_radius: int = 0
    allow_warning_pose: bool = True


@dataclass
class TryOnResult:
    images: dict
    meta: dict
    visual_fit: dict
    validation: dict
    garment_info: dict
    timing_s: dict = field(default_factory=dict)


class TryOnController:
    """Stateless-config controller with cached models and safe cancellation hook."""

    def __init__(self):
        self._cancel = False

    def request_cancel(self):
        self._cancel = True

    def _check_cancel(self):
        if self._cancel:
            raise InterruptedError('Người dùng đã hủy tác vụ xử lý.')

    def run(self, person_path, product_path, config: TryOnConfig | None = None,
            progress_cb=None, user_protect_mask=None, person_mask_override=None,
            product_category_hint=None):
        self._cancel = False
        cfg = config or TryOnConfig()
        timings = {}
        t_all = perf_counter()

        def step(pct, msg):
            self._check_cancel()
            if progress_cb:
                progress_cb(pct, msg)

        step(5, 'Đọc ảnh người mẫu và sản phẩm...')
        t0 = perf_counter()
        person_rgb, person_orig = read_image(person_path, 'RGB')
        timings['load_person'] = round(perf_counter() - t0, 4)

        step(18, 'Phân vùng sản phẩm (Stage 2C)...')
        t0 = perf_counter()
        prod_res = analyze_product(
            product_path,
            method=cfg.product_method,
            weights=cfg.product_weights,
            refine_unet=(cfg.product_method in ('unet', 'hybrid')),
        )
        prod_rgb = np.ascontiguousarray(prod_res.images['product'][:, :, :3])
        prod_mask = prod_res.images['mask'] > 0
        prod_alpha = prod_res.images['alpha']
        timings['product_seg'] = round(perf_counter() - t0, 4)

        step(34, 'Phân tích ngữ nghĩa & điểm mốc sản phẩm (Stage 3)...')
        t0 = perf_counter()
        cat_hint = product_category_hint
        if cat_hint is None:
            parent_name = Path(product_path).parent.name
            if parent_name[:2].isdigit() and '_' in parent_name:
                cat_hint = parent_name
        prod_analysis = analyze_garment(
            prod_rgb, prod_mask,
            category_hint=cat_hint,
            garment_type=cfg.garment_type,
            sleeve_type=cfg.sleeve_type,
            neckline_type=cfg.neckline_type,
            wear_mode=None if cfg.wear_mode == 'auto' else cfg.wear_mode,
        )
        effective_mode = prod_analysis.wear_mode if cfg.wear_mode == 'auto' else cfg.wear_mode
        timings['garment_semantics'] = round(perf_counter() - t0, 4)

        step(52, 'Phân tích thân người, tư thế & kiểm tra điều kiện đầu vào (Stage 4)...')
        t0 = perf_counter()
        human = analyze_human(person_rgb, mask_override=person_mask_override, radius=cfg.person_radius)
        timings['human_analysis'] = round(perf_counter() - t0, 4)

        if not human.validation.is_valid:
            raise ValueError('Ảnh người mẫu không đạt điều kiện đầu vào: ' + ' '.join(human.validation.issues))
        if human.validation.severity == 'warning' and not cfg.allow_warning_pose:
            raise ValueError('Cảnh báo tư thế đầu vào: ' + ' '.join(human.validation.issues))

        step(62, 'Tính Body Anchors & chọn Engine biến dạng áo...')
        t0 = perf_counter()
        anchors = compute_body_anchors(human, prod_analysis, width_scale=cfg.width_scale, length_scale=cfg.length_scale)
        effective_engine = cfg.tryon_engine
        if effective_engine == 'auto':
            effective_engine = 'catvton' if catvton_available() else 'classic_dip'

        if effective_engine == 'catvton':
            smart = build_smart_agnostic_mask(
                human, prod_analysis, wear_mode=effective_mode, user_protect_mask=user_protect_mask
            )
            timings['smart_mask'] = round(perf_counter() - t0, 4)

            step(68, f'Chạy CatVTON Offline ({cfg.catvton_quality}, {effective_mode})...')
            t0 = perf_counter()

            def _cat_prog(cur, total):
                pct = 68 + int(round(24.0 * cur / max(1, total)))
                step(pct, f'CatVTON denoising bước {cur}/{total}...')

            cat_out = catvton_engine.synthesize(
                person_rgb=person_rgb,
                product_rgb=prod_rgb,
                product_mask=prod_mask,
                agnostic_mask=smart['agnostic_mask'],
                protected_mask=smart['protected_region_mask'],
                upper_roi=smart['upper_roi'],
                quality=cfg.catvton_quality,
                seed=cfg.catvton_seed,
                progress_cb=_cat_prog,
                cancel_check=self._check_cancel,
            )
            timings['catvton_synthesis'] = round(perf_counter() - t0, 4)
            final_rgb = cat_out['final_rgb']
            restored_bg = cat_out['raw_catvton_rgb']
            warped_vis = cat_out['product_canvas']
            masks = {
                'inpaint_mask': smart['agnostic_mask'],
                'protected_region_mask': smart['protected_region_mask'],
                'old_garment_visible_mask': np.zeros_like(smart['agnostic_mask'], dtype=bool),
                'inner_garment_keep_mask': smart['inner_garment_keep_mask'],
            }
            warp_diag = {
                'method': f"catvton_{cfg.catvton_quality}",
                'wear_mode': effective_mode,
                'landmark_nme': 0.0,
                'fold_rate': 0.0,
                'anisotropy_stretch': 1.0,
                'roi': cat_out['meta']['roi'],
            }
            inpaint_meta = {'method': 'catvton_inpainting', 'warnings': []}
            comp_meta = {
                'method': 'catvton_dip_postguard',
                'protected_max_abs_diff': cat_out['meta']['protected_max_abs_diff'],
                'garment_delta_e_ab': cat_out['meta']['garment_delta_e_ab'],
                'catvton_meta': cat_out['meta'],
            }
        else:
            warped = warp_garment(
                prod_rgb, prod_alpha, prod_analysis, anchors, person_rgb.shape,
                method=cfg.warp_method, wear_mode=effective_mode,
            )
            timings['warping'] = round(perf_counter() - t0, 4)

            step(78, 'Tính mặt nạ che khuất & tái tạo vùng lộ (Stage 6)...')
            t0 = perf_counter()
            masks = build_intermediate_masks(human, warped['warped_mask'], wear_mode=effective_mode, user_protect_mask=user_protect_mask)
            restored_bg, inpaint_meta = restore_exposed_regions(person_rgb, human, masks, method=cfg.inpaint_method)
            timings['occlusion_inpaint'] = round(perf_counter() - t0, 4)

            step(90, 'Ghép ảnh, hài hòa ánh sáng CIELAB & đánh giá độ phù hợp (Stage 7–8)...')
            t0 = perf_counter()
            final_rgb, comp_meta = composite_tryon(
                restored_bg, person_rgb, warped['warped_rgb'], warped['warped_alpha'], masks,
                method=cfg.composite_method,
                harmonize_strength=cfg.harmonize_strength,
                shadow_strength=cfg.shadow_strength,
            )
            timings['compositing'] = round(perf_counter() - t0, 4)
            warped_vis = warped['warped_rgb']
            warp_diag = warped['diagnostics']

        t0 = perf_counter()
        fit = assess_visual_fit(human, prod_analysis, anchors, warp_diag, masks, comp_meta, prod_res.meta)
        timings['visual_fit'] = round(perf_counter() - t0, 4)
        timings['total'] = round(perf_counter() - t_all, 4)

        # Resource telemetry
        ram_mb = round(psutil.Process().memory_info().rss / (1024 * 1024), 1)
        vram_mb = 0.0
        try:
            import torch
            if torch.cuda.is_available():
                vram_mb = round(max(torch.cuda.memory_allocated(), torch.cuda.max_memory_allocated()) / (1024 * 1024), 1)
        except Exception:
            pass

        # Diagnostic visualizations for Research Mode
        garment_vis = visualize_garment_analysis(prod_rgb, prod_mask, prod_analysis)
        human_vis = visualize_human_analysis(person_rgb, human, anchors=anchors)
        compare = np.concatenate([person_rgb, final_rgb], axis=1)

        images = {
            'person': person_rgb,
            'product': prod_rgb,
            'product_mask': prod_res.images['mask'],
            'product_semantics': garment_vis,
            'person_mask': human.worn_garment_mask.astype(np.uint8) * 255,
            'person_analysis': human_vis,
            'warped_garment': warped_vis,
            'inpaint_mask': masks['inpaint_mask'].astype(np.uint8) * 255,
            'protected_mask': masks['protected_region_mask'].astype(np.uint8) * 255,
            'restored_bg': restored_bg,
            'result': final_rgb,
            'before_after': compare,
        }

        meta = {
            'person_input': str(person_path),
            'product_input': str(product_path),
            'tryon_engine': effective_engine,
            'wear_mode': effective_mode,
            'product_meta': prod_res.meta,
            'human_meta': human.meta,
            'warp_diagnostics': warp_diag,
            'inpaint_meta': inpaint_meta,
            'composite_meta': comp_meta,
            'ram_mb': ram_mb,
            'vram_mb': vram_mb,
            'timing_s': timings,
            'warnings': list(human.validation.issues) + list(prod_res.meta.get('warnings', [])) + list(inpaint_meta.get('warnings', [])),
        }

        step(100, f'Hoàn tất thử đồ ({timings["total"]:.2f}s).')
        return TryOnResult(
            images=images,
            meta=meta,
            visual_fit=fit,
            validation=human.validation.to_dict(),
            garment_info=prod_analysis.to_dict(),
            timing_s=timings,
        )

    @staticmethod
    def save(result: TryOnResult, directory, prefix='tryon'):
        from datetime import datetime
        out = Path(directory) / f'{prefix}_{datetime.now():%Y%m%d_%H%M%S_%f}'
        out.mkdir(parents=True, exist_ok=False)
        for key, arr in result.images.items():
            Image.fromarray(arr).save(out / f'{key}.png')
        payload = {
            'meta': result.meta,
            'visual_fit': result.visual_fit,
            'validation': result.validation,
            'garment_info': result.garment_info,
        }
        (out / 'tryon_report.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
        return out
