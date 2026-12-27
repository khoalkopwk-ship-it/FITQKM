"""Stage 9: Application Controller orchestrating the full offline FITQKM Virtual Try-On pipeline."""
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
import json
import os
import psutil
import numpy as np
from PIL import Image

from processing import read_image, analyze_product
from core.garment_analysis import analyze_garment, visualize_garment_analysis
from core.human_analysis import analyze_human, compute_body_anchors, visualize_human_analysis
from core.warping import warp_garment, build_smart_agnostic_mask, catvton_available, catvton_engine
from core.occlusion import build_intermediate_masks
from core.inpainting import restore_exposed_regions
from core.compositing import (
    composite_tryon,
    apply_color_preservation,
    detect_graphic_logo_regions,
    apply_detail_and_logo_preservation,
)
from core.evaluation import assess_visual_fit


@dataclass
class TryOnConfig:
    tryon_engine: str = 'auto'  # 'auto' (catvton if available else classic_dip), 'catvton', 'classic_dip'
    catvton_quality: str = 'fast'  # 'fast' (768x1024 full-frame 20 steps) or 'high' (768x1024 35 steps)
    catvton_seed: int = 42
    catvton_full_frame: bool = True  # True matches CatVTON mix-48k-1024 spatial scale (fixes black->beige drift!)
    catvton_steps: int | None = None
    catvton_remote_url: str | None = None  # Optional Kaggle/Remote GPU worker URL (None = 100% offline local)
    color_preserve_method: str = 'adaptive_cielab'  # one of COLOR_PRESERVE_METHODS
    preserve_logo_detail: bool = True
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
            pose_override=None, product_mask_override=None,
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
        if product_mask_override is not None:
            prod_rgba, _ = read_image(product_path, 'RGBA')
            prod_rgb = np.ascontiguousarray(prod_rgba[:, :, :3])
            prod_mask = np.asarray(product_mask_override, dtype=bool)
            if prod_mask.shape != prod_rgb.shape[:2]:
                raise ValueError(f'Mask sản phẩm thủ công {prod_mask.shape[::-1]} không khớp ảnh sản phẩm {prod_rgb.shape[:2][::-1]}.')
            prod_alpha = prod_mask.astype(np.uint8) * 255
            prod_meta = {
                'input': str(product_path),
                'method': 'manual_override',
                'area_fraction': round(float(prod_mask.mean()), 4),
                'warnings': [],
                'seconds': round(perf_counter() - t0, 4),
            }
            prod_mask_u8 = prod_alpha.copy()
        else:
            prod_res = analyze_product(
                product_path,
                method=cfg.product_method,
                weights=cfg.product_weights,
                refine_unet=(cfg.product_method in ('unet', 'hybrid')),
            )
            prod_rgb = np.ascontiguousarray(prod_res.images['product'][:, :, :3])
            prod_mask = prod_res.images['mask'] > 0
            prod_alpha = prod_res.images['alpha']
            prod_meta = prod_res.meta
            prod_mask_u8 = prod_res.images['mask']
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
        human = analyze_human(
            person_rgb,
            mask_override=person_mask_override,
            radius=cfg.person_radius,
            pose_override=pose_override,
        )
        timings['human_analysis'] = round(perf_counter() - t0, 4)

        if not human.validation.is_valid:
            raise ValueError('Ảnh người mẫu không đạt điều kiện đầu vào: ' + ' '.join(human.validation.issues))
        if human.validation.severity == 'warning' and not cfg.allow_warning_pose:
            raise ValueError('Cảnh báo tư thế đầu vào: ' + ' '.join(human.validation.issues))

        step(62, 'Tính Body Anchors, nhận diện vùng logo & chọn Engine...')
        t0 = perf_counter()
        anchors = compute_body_anchors(human, prod_analysis, width_scale=cfg.width_scale, length_scale=cfg.length_scale)
        logo_info = detect_graphic_logo_regions(prod_rgb, prod_mask)
        warped = warp_garment(
            prod_rgb, prod_alpha, prod_analysis, anchors, person_rgb.shape,
            method=cfg.warp_method, wear_mode=effective_mode,
        )
        warped_logo_mask = np.zeros(person_rgb.shape[:2], dtype=bool)
        if logo_info['has_logo']:
            wl = warp_garment(
                prod_rgb, logo_info['logo_mask'].astype(np.uint8) * 255, prod_analysis, anchors, person_rgb.shape,
                method=cfg.warp_method, wear_mode=effective_mode,
            )
            warped_logo_mask = wl['warped_alpha'] > 127

        remote_url = (cfg.catvton_remote_url or os.environ.get('FITQKM_CATVTON_URL') or '').strip() or None
        effective_engine = cfg.tryon_engine
        if effective_engine == 'auto':
            effective_engine = 'catvton' if (remote_url or catvton_available()) else 'classic_dip'

        color_preserve_meta = {'method': cfg.color_preserve_method, 'applied': False}
        detail_preserve_meta = {'applied': False, 'components_fused': 0}

        if effective_engine == 'catvton':
            smart = build_smart_agnostic_mask(
                human,
                prod_analysis,
                wear_mode=effective_mode,
                user_protect_mask=user_protect_mask,
                width_scale=cfg.width_scale,
                length_scale=cfg.length_scale,
            )
            timings['smart_mask'] = round(perf_counter() - t0, 4)

            if remote_url:
                step(68, f'Gửi sang Kaggle GPU Worker ({cfg.catvton_quality}, {effective_mode})...')
                t0 = perf_counter()

                def _cat_prog(cur, total):
                    pct = 68 + int(round(20.0 * cur / max(1, total)))
                    step(pct, f'Kaggle GPU đang xử lý CatVTON ({cur}/{total})...')

                cat_out = catvton_engine.synthesize_remote(
                    remote_url=remote_url,
                    person_rgb=person_rgb,
                    product_rgb=prod_rgb,
                    product_mask=prod_mask,
                    agnostic_mask=smart['agnostic_mask'],
                    protected_mask=smart['protected_region_mask'],
                    upper_roi=None if cfg.catvton_full_frame else smart['upper_roi'],
                    quality=cfg.catvton_quality,
                    num_inference_steps=cfg.catvton_steps,
                    seed=cfg.catvton_seed,
                    progress_cb=_cat_prog,
                    cancel_check=self._check_cancel,
                )
            else:
                step(68, f'Chạy CatVTON Offline ({cfg.catvton_quality}, {effective_mode})...')
                t0 = perf_counter()

                def _cat_prog(cur, total):
                    pct = 68 + int(round(20.0 * cur / max(1, total)))
                    step(pct, f'CatVTON denoising bước {cur}/{total}...')

                cat_out = catvton_engine.synthesize(
                    person_rgb=person_rgb,
                    product_rgb=prod_rgb,
                    product_mask=prod_mask,
                    agnostic_mask=smart['agnostic_mask'],
                    protected_mask=smart['protected_region_mask'],
                    upper_roi=None if cfg.catvton_full_frame else smart['upper_roi'],
                    quality=cfg.catvton_quality,
                    num_inference_steps=cfg.catvton_steps,
                    seed=cfg.catvton_seed,
                    progress_cb=_cat_prog,
                    cancel_check=self._check_cancel,
                )
            timings['catvton_synthesis'] = round(perf_counter() - t0, 4)

            step(90, 'Bảo toàn màu sắc CIELAB & chi tiết logo/hình in...')
            t0 = perf_counter()
            pre_color_rgb = cat_out['final_rgb']
            # Segment synthesized 3D garment directly with Male YOLO26s-seg (~20ms) for halo-free color preservation!
            synth_cloth_m = None
            try:
                import cv2 as _cv2
                from upper_core import upper as _upper_seg
                synth_mask_raw, _ = _upper_seg.predict(_cv2.cvtColor(pre_color_rgb, _cv2.COLOR_RGB2BGR))
                if synth_mask_raw is not None and synth_mask_raw.any():
                    synth_cloth_m = synth_mask_raw.astype(bool)
            except Exception:
                synth_cloth_m = None
            final_rgb, color_preserve_meta = apply_color_preservation(
                pre_color_rgb,
                warped['warped_rgb'],
                warped['warped_mask'],
                protected_mask=smart['protected_region_mask'],
                logo_mask=warped_logo_mask if (cfg.preserve_logo_detail and logo_info['has_logo']) else None,
                method=cfg.color_preserve_method,
                agnostic_mask=smart['agnostic_mask'],
                synth_cloth_mask=synth_cloth_m,
            )
            if cfg.preserve_logo_detail and logo_info['has_logo'] and not logo_info['is_allover_pattern']:
                final_rgb, detail_preserve_meta = apply_detail_and_logo_preservation(
                    final_rgb,
                    warped['warped_rgb'],
                    warped_logo_mask,
                    protected_mask=smart['protected_region_mask'],
                    agnostic_mask=smart['agnostic_mask'],
                    synth_cloth_mask=synth_cloth_m,
                    warped_alpha=warped['warped_alpha'],
                )
            timings['fidelity_post'] = round(perf_counter() - t0, 4)

            restored_bg = pre_color_rgb
            warped_vis = warped['warped_rgb']
            masks = {
                'inpaint_mask': smart['agnostic_mask'],
                'protected_region_mask': smart['protected_region_mask'],
                'old_garment_visible_mask': np.zeros_like(smart['agnostic_mask'], dtype=bool),
                'inner_garment_keep_mask': smart['inner_garment_keep_mask'],
            }
            warp_diag = {
                'method': f"catvton_{cfg.catvton_quality}_{'full' if cfg.catvton_full_frame else 'roi'}",
                'wear_mode': effective_mode,
                'landmark_nme': 0.0,
                'fold_rate': 0.0,
                'anisotropy_stretch': 1.0,
                'roi': cat_out['meta']['roi'],
            }
            inpaint_meta = {'method': 'catvton_inpainting', 'warnings': []}
            prot_diff = int(np.max(np.abs(final_rgb[smart['protected_region_mask']].astype(np.int16) - person_rgb[smart['protected_region_mask']].astype(np.int16)))) if smart['protected_region_mask'].any() else 0
            comp_meta = {
                'method': 'catvton_fidelity_postguard',
                'protected_max_abs_diff': prot_diff,
                'garment_delta_e_ab': cat_out['meta']['garment_delta_e_ab'],
                'catvton_meta': cat_out['meta'],
                'color_preservation': color_preserve_meta,
                'detail_preservation': detail_preserve_meta,
                'logo_detection': {k: v for k, v in logo_info.items() if k != 'logo_mask'},
            }
        else:
            timings['warping'] = round(perf_counter() - t0, 4)

            step(78, 'Tính mặt nạ che khuất & tái tạo vùng lộ (Stage 6)...')
            t0 = perf_counter()
            masks = build_intermediate_masks(human, warped['warped_mask'], wear_mode=effective_mode, user_protect_mask=user_protect_mask)
            restored_bg, inpaint_meta = restore_exposed_regions(person_rgb, human, masks, method=cfg.inpaint_method)
            timings['occlusion_inpaint'] = round(perf_counter() - t0, 4)

            step(90, 'Ghép ảnh, bảo toàn màu CIELAB & đánh giá độ phù hợp (Stage 7–8)...')
            t0 = perf_counter()
            final_rgb, comp_meta = composite_tryon(
                restored_bg, person_rgb, warped['warped_rgb'], warped['warped_alpha'], masks,
                method=cfg.composite_method,
                harmonize_strength=cfg.harmonize_strength,
                shadow_strength=cfg.shadow_strength,
            )
            if cfg.color_preserve_method != 'none':
                final_rgb, color_preserve_meta = apply_color_preservation(
                    final_rgb,
                    warped['warped_rgb'],
                    masks['new_garment_mask'],
                    protected_mask=masks['protected_region_mask'],
                    logo_mask=warped_logo_mask if (cfg.preserve_logo_detail and logo_info['has_logo']) else None,
                    method=cfg.color_preserve_method,
                    agnostic_mask=masks['new_garment_mask'],
                )
            comp_meta['color_preservation'] = color_preserve_meta
            comp_meta['detail_preservation'] = detail_preserve_meta
            comp_meta['logo_detection'] = {k: v for k, v in logo_info.items() if k != 'logo_mask'}
            timings['compositing'] = round(perf_counter() - t0, 4)
            warped_vis = warped['warped_rgb']
            warp_diag = warped['diagnostics']

        t0 = perf_counter()
        fit = assess_visual_fit(human, prod_analysis, anchors, warp_diag, masks, comp_meta, prod_meta)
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
            'product_mask': prod_mask_u8,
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

        applied_config = {
            'tryon_engine': effective_engine,
            'catvton_quality': cfg.catvton_quality,
            'catvton_full_frame': bool(cfg.catvton_full_frame),
            'catvton_steps': cfg.catvton_steps if cfg.catvton_steps is not None else (20 if cfg.catvton_quality == 'fast' else 35),
            'catvton_seed': int(cfg.catvton_seed),
            'catvton_remote_url': remote_url,
            'product_method': 'manual_override' if product_mask_override is not None else cfg.product_method,
            'person_radius': int(cfg.person_radius),
            'wear_mode_requested': cfg.wear_mode,
            'wear_mode_effective': effective_mode,
            'garment_type_requested': cfg.garment_type or 'auto',
            'garment_type_effective': prod_analysis.garment_type,
            'warp_method': cfg.warp_method,
            'inpaint_method': cfg.inpaint_method if effective_engine == 'classic_dip' else 'catvton_inpainting',
            'composite_method': cfg.composite_method if effective_engine == 'classic_dip' else 'catvton_fidelity_postguard',
            'color_preserve_method': cfg.color_preserve_method,
            'preserve_logo_detail': bool(cfg.preserve_logo_detail),
            'width_scale': float(cfg.width_scale),
            'length_scale': float(cfg.length_scale),
            'overrides': {
                'pose': pose_override is not None,
                'person_mask': person_mask_override is not None,
                'product_mask': product_mask_override is not None,
                'user_protect_mask': user_protect_mask is not None,
            },
        }

        meta = {
            'person_input': str(person_path),
            'product_input': str(product_path),
            'tryon_engine': effective_engine,
            'wear_mode': effective_mode,
            'applied_config': applied_config,
            'product_meta': prod_meta,
            'human_meta': human.meta,
            'warp_diagnostics': warp_diag,
            'inpaint_meta': inpaint_meta,
            'composite_meta': comp_meta,
            'ram_mb': ram_mb,
            'vram_mb': vram_mb,
            'timing_s': timings,
            'warnings': list(human.validation.issues) + list(prod_meta.get('warnings', [])) + list(inpaint_meta.get('warnings', [])),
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
