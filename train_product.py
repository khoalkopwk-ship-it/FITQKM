"""Train dedicated Product U-Net from explicit train/val/test CSV. Test is never used for updates or threshold selection."""
from pathlib import Path
import argparse, csv, hashlib, json, random, time
import cv2, numpy as np, torch
from PIL import Image, ImageOps
from torch.nn import functional as F
from product_model import ProductUNet, build_model, letterbox, tensor, choose_device, SIZE
from product_dataset import extended_metrics, dhash

LOSS_CHOICES = ('bce', 'bce_dice', 'bce_dice_boundary', 'focal_tversky')
AUG_CHOICES = ('legacy', 'v2')


def load_data(root, labels, allow_pilot=False):
    root = Path(root).resolve(); labels = Path(labels).resolve()
    data = {s: [] for s in ('train', 'val', 'test')}; groups = {}; hashes = set(); seen_masks = set(); perceptual = []
    with labels.open(encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            if r['quality'] != 'approved' and not allow_pilot: continue
            if r['quality'] not in ('approved', 'pilot_polygon_review_required'): continue
            split = r['split']; group = r['group'].strip()
            if split not in data or not group: raise ValueError('Cần split và group hợp lệ.')
            if group in groups and groups[group] != split: raise ValueError('Group xuất hiện ở nhiều tập.')
            groups[group] = split; p = (root / r['image']).resolve(); m = (labels.parent / r['mask']).resolve()
            if root not in p.parents or labels.parent not in m.parents: raise ValueError('Đường dẫn dữ liệu không hợp lệ.')
            sha = hashlib.sha256(p.read_bytes()).hexdigest(); mh = hashlib.sha256(m.read_bytes()).hexdigest()
            if sha != r['sha256'] or mh != r['mask_sha256']: raise ValueError('Hash ảnh/mask không khớp: ' + str(p))
            if sha in hashes or mh in seen_masks: raise ValueError('Ảnh hoặc mask trùng nhau: ' + str(p))
            h = dhash(p)
            if any(other != split and (h ^ old).bit_count() <= 4 for old, other in perceptual):
                raise ValueError("Ảnh gần trùng giữa các split: " + str(p))
            perceptual.append((h, split)); hashes.add(sha); seen_masks.add(mh)
            with Image.open(p) as im: rgb = np.asarray(ImageOps.exif_transpose(im).convert('RGB')).copy()
            with Image.open(m) as im: gt = np.asarray(ImageOps.exif_transpose(im).convert('L')).copy()
            if gt.shape != rgb.shape[:2] or not np.isin(gt, [0, 255]).all() or not .005 < (gt > 0).mean() < .97:
                raise ValueError('Mask sai kích thước/giá trị: ' + str(m))
            data[split].append((r, rgb, gt > 0))
    if any(not x for x in data.values()):
        raise ValueError('Cần nhãn hợp lệ cho train, val, test; pilot phải bật --allow-pilot.')
    return data


def augment_legacy(img, mask, rng):
    x = img.copy(); y = (mask > 0).astype(np.uint8); h, w = y.shape
    if rng.random() < .5: x = x[:, ::-1].copy(); y = y[:, ::-1].copy()
    if rng.random() < .35:
        bg = np.full_like(x, rng.integers(195, 256)); x = np.where(y[:, :, None] > 0, x, bg)
    a = cv2.getRotationMatrix2D((w / 2, h / 2), float(rng.uniform(-6, 6)), float(rng.uniform(.84, 1.12)))
    a[:, 2] += rng.uniform(-7, 7, 2)
    border_c = tuple(int(k) for k in np.median(np.concatenate([x[0], x[-1], x[:, 0], x[:, -1]]), axis=0))
    x = cv2.warpAffine(x, a, (w, h), borderValue=border_c)
    y = cv2.warpAffine(y, a, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    x = np.clip(x.astype(np.float32) * rng.uniform(.85, 1.15) + rng.uniform(-12, 12), 0, 255).astype(np.uint8)
    return x, (y > 0).astype(np.uint8)


def _synth_gradient_bg(h, w, base_rgb, rng):
    yy, xx = np.mgrid[0:1:complex(h), 0:1:complex(w)].astype(np.float32)
    angle = float(rng.uniform(0, 2 * np.pi))
    proj = (xx - 0.5) * np.cos(angle) + (yy - 0.5) * np.sin(angle)
    strength = float(rng.uniform(6.0, 28.0))
    bg = np.clip(base_rgb.reshape(1, 1, 3) + proj[:, :, None] * strength, 0, 255)
    return bg.astype(np.float32)


def _apply_drop_shadow(bg_f, y_u8, rng):
    h, w = y_u8.shape
    dx = int(rng.integers(-max(2, w // 35), max(3, w // 35) + 1))
    dy = int(rng.integers(1, max(3, h // 28) + 1))
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    shifted = cv2.warpAffine(y_u8.astype(np.float32), M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    k = max(3, (int(round(min(h, w) * rng.uniform(0.015, 0.045))) | 1))
    blur = cv2.GaussianBlur(shifted, (k, k), 0)
    darkness = float(rng.uniform(0.04, 0.18))
    return np.clip(bg_f * (1.0 - darkness * blur[:, :, None]), 0, 255)


def augment(img, mask, rng, mode='v2'):
    """Synchronized train-only augmentation. Never modifies inputs in-place."""
    if mode == 'legacy':
        return augment_legacy(img, mask, rng)
    x = img.copy()
    y = (mask > 0).astype(np.uint8)
    h, w = y.shape

    # 1. Horizontal flip
    if rng.random() < 0.5:
        x = x[:, ::-1].copy()
        y = y[:, ::-1].copy()

    # 2. Calibrated light/white garment photometric synthesis (p=0.18, preserves clean folds & edges)
    fg_pixels = x[y > 0]
    if len(fg_pixels) > 20 and rng.random() < 0.18:
        lab = cv2.cvtColor(x.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
        L = lab[:, :, 0]
        fg_L = L[y > 0]
        med_L = float(np.median(fg_L))
        target_L = float(rng.uniform(88.0, 97.0))
        scale_var = float(rng.uniform(0.45, 0.85))
        new_L = np.clip(target_L + (L - med_L) * scale_var, 0.0, 100.0)
        lab_new = lab.copy()
        lab_new[:, :, 0] = np.where(y > 0, new_L, L)
        desat = float(rng.uniform(0.0, 0.20))
        lab_new[:, :, 1] = np.where(y > 0, lab[:, :, 1] * desat + float(rng.uniform(-1.0, 1.0)), lab[:, :, 1])
        lab_new[:, :, 2] = np.where(y > 0, lab[:, :, 2] * desat + float(rng.uniform(-1.0, 1.0)), lab[:, :, 2])
        x = np.clip(cv2.cvtColor(lab_new, cv2.COLOR_LAB2RGB) * 255.0, 0, 255).astype(np.uint8)
        fg_pixels = x[y > 0]

    # 3. Studio-calibrated background replacement (p=0.50; preserves 50% real studio backgrounds)
    if len(fg_pixels) > 20 and rng.random() < 0.50:
        fg_med = np.median(fg_pixels, axis=0).astype(np.float32)
        u = rng.random()
        if u < 0.40:
            # Bright / light-gray studio background (includes inverted light-gray vs white shirt)
            g = float(rng.uniform(210.0, 255.0))
            base_bg = np.clip(np.array([g, g, g], np.float32) + rng.uniform(-5.0, 5.0, 3), 0, 255)
        elif u < 0.72:
            # Low-contrast near-fabric background (both lighter & darker polarity, keeping min delta >= 6)
            sign = -1.0 if rng.random() < 0.5 else 1.0
            offset = sign * float(rng.uniform(8.0, 26.0))
            tint = rng.uniform(-4.0, 4.0, size=3).astype(np.float32)
            base_bg = np.clip(fg_med + offset + tint, 25.0, 252.0)
        elif u < 0.90:
            # Medium studio gray
            g = float(rng.uniform(140.0, 210.0))
            base_bg = np.clip(np.array([g, g, g], np.float32) + rng.uniform(-8.0, 8.0, 3), 0, 255)
        else:
            # Dark studio background (covers dark-on-dark & light-on-dark)
            g = float(rng.uniform(35.0, 110.0))
            base_bg = np.clip(np.array([g, g, g], np.float32) + rng.uniform(-6.0, 6.0, 3), 0, 255)

        if rng.random() < 0.45:
            bg_f = _synth_gradient_bg(h, w, base_bg, rng)
        else:
            bg_f = np.broadcast_to(base_bg.reshape(1, 1, 3), (h, w, 3)).copy()

        if rng.random() < 0.40:
            bg_f = _apply_drop_shadow(bg_f, y, rng)

        # Crisp boundary preservation with 1-px anti-alias
        alpha_f = cv2.GaussianBlur(y.astype(np.float32), (3, 3), 0.45)[:, :, None]
        eroded = cv2.erode(y, np.ones((3, 3), np.uint8))
        alpha_f = np.where(eroded[:, :, None] > 0, 1.0, alpha_f)
        x = np.clip(x.astype(np.float32) * alpha_f + bg_f * (1.0 - alpha_f), 0, 255).astype(np.uint8)

    # 4. Synchronized geometric transform (rotation, scale, translation)
    angle = float(rng.uniform(-6.0, 6.0))
    scale = float(rng.uniform(0.85, 1.12))
    tx = float(rng.uniform(-0.05 * w, 0.05 * w))
    ty = float(rng.uniform(-0.05 * h, 0.05 * h))
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    M[0, 2] += tx; M[1, 2] += ty
    border_c = tuple(int(k) for k in np.median(np.concatenate([x[0], x[-1], x[:, 0], x[:, -1]]), axis=0))
    x_w = cv2.warpAffine(x, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=border_c)
    y_w = cv2.warpAffine(y, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    if 0.005 < (y_w > 0).mean() < 0.97:
        x, y = x_w, (y_w > 0).astype(np.uint8)

    # 5. Moderate photometric augmentation: gamma, brightness/contrast, mild color jitter
    xf = x.astype(np.float32)
    if rng.random() < 0.35:
        gamma = float(rng.uniform(0.84, 1.20))
        xf = np.power(np.clip(xf / 255.0, 0.0, 1.0), gamma) * 255.0
    if rng.random() < 0.55:
        gain = float(rng.uniform(0.88, 1.12))
        bias = float(rng.uniform(-10.0, 10.0))
        ch_jitter = rng.uniform(0.96, 1.04, size=(1, 1, 3)).astype(np.float32)
        xf = xf * gain * ch_jitter + bias
    if rng.random() < 0.15:
        mean_val = float(xf.mean())
        alpha_c = float(rng.uniform(0.70, 0.92))
        xf = mean_val + (xf - mean_val) * alpha_c

    # 6. Mild blur, sensor noise, JPEG compression artifacts
    if rng.random() < 0.15:
        xf = cv2.GaussianBlur(xf, (3, 3), float(rng.uniform(0.3, 0.8)))
    if rng.random() < 0.20:
        noise = rng.normal(0.0, float(rng.uniform(1.0, 3.5)), size=xf.shape).astype(np.float32)
        xf = xf + noise
    x = np.clip(xf, 0, 255).astype(np.uint8)

    if rng.random() < 0.20:
        q = int(rng.integers(70, 95))
        ok, enc = cv2.imencode('.jpg', cv2.cvtColor(x, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            if dec is not None and dec.shape == x.shape:
                x = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)

    return x, (y > 0).astype(np.uint8)


def loss_fn(logits, y, loss_name='bce_dice'):
    if loss_name == 'bce':
        return F.binary_cross_entropy_with_logits(logits, y)
    p = logits.sigmoid()
    dice = (2.0 * (p * y).sum((1, 2, 3)) + 1.0) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1.0)
    dice_loss = 1.0 - dice.mean()
    if loss_name == 'bce_dice':
        return F.binary_cross_entropy_with_logits(logits, y) + dice_loss
    if loss_name == 'bce_dice_boundary':
        bce = F.binary_cross_entropy_with_logits(logits, y)
        # Morphological gradient band around GT contour (width ~5 px in model space)
        dil = F.max_pool2d(y, kernel_size=5, stride=1, padding=2)
        ero = -F.max_pool2d(-y, kernel_size=5, stride=1, padding=2)
        band = (dil - ero).clamp(0.0, 1.0)
        # Weighted BCE focusing 4x on boundary band
        w_map = 1.0 + 4.0 * band
        bce_b = (F.binary_cross_entropy_with_logits(logits, y, reduction='none') * w_map).mean()
        # Differentiable Sobel edge alignment loss
        kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=p.dtype, device=p.device).view(1, 1, 3, 3) / 4.0
        ky = kx.transpose(2, 3)
        gp = torch.sqrt(F.conv2d(p, kx, padding=1) ** 2 + F.conv2d(p, ky, padding=1) ** 2 + 1e-6)
        gt = torch.sqrt(F.conv2d(y, kx, padding=1) ** 2 + F.conv2d(y, ky, padding=1) ** 2 + 1e-6)
        edge_l1 = F.l1_loss(gp, gt)
        return 0.5 * bce + 0.5 * bce_b + dice_loss + 0.5 * edge_l1
    if loss_name == 'focal_tversky':
        # Focal BCE (gamma=2.0) + Tversky (alpha=0.4 FP, beta=0.6 FN)
        bce_raw = F.binary_cross_entropy_with_logits(logits, y, reduction='none')
        pt = torch.where(y > 0.5, p, 1.0 - p)
        focal = (((1.0 - pt).clamp(min=1e-6)) ** 2.0 * bce_raw).mean()
        tp = (p * y).sum((1, 2, 3))
        fp = (p * (1.0 - y)).sum((1, 2, 3))
        fn = ((1.0 - p) * y).sum((1, 2, 3))
        tversky = (tp + 1.0) / (tp + 0.4 * fp + 0.6 * fn + 1.0)
        return focal + (1.0 - tversky.mean())
    raise ValueError(f'Loss không hỗ trợ: {loss_name}')


def evaluate(model, items, device, size=SIZE, threshold=.5):
    model.eval(); ious = []; dices = []; bf1s = []
    with torch.inference_mode():
        for r, x, t in items:
            z, _, (ox, oy, w, h) = letterbox(x, size=size)
            p = model(tensor(z)[None].to(device)).sigmoid()[0, 0].cpu().numpy()
            p = cv2.resize(p[oy:oy + h, ox:ox + w], (x.shape[1], x.shape[0]), interpolation=cv2.INTER_LINEAR)
            m = extended_metrics(p >= threshold, t)
            ious.append(m['iou']); dices.append(m['dice']); bf1s.append(m['boundary_f1'])
    return {
        'val_iou': float(np.mean(ious)),
        'val_dice': float(np.mean(dices)),
        'val_boundary_f1': float(np.mean(bf1s)),
    }


def train(root, labels, out, epochs=60, device='auto', allow_pilot=False, seed=17, patience=18,
          size=SIZE, batch_size=4, steps_per_epoch=None, lr=1e-3, loss_name='bce_dice',
          aug_mode='v2', architecture='FITQKM-ProductUNet-1', base_channels=12,
          pretrained=False, amp=True, select_metric='combined'):
    if epochs < 1 or patience < 1: raise ValueError("epochs và patience phải >= 1")
    if loss_name not in LOSS_CHOICES: raise ValueError(f"Loss không hợp lệ: {loss_name}")
    if aug_mode not in AUG_CHOICES: raise ValueError(f"Aug mode không hợp lệ: {aug_mode}")
    out = Path(out); out.mkdir(parents=True, exist_ok=False)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(min(4, torch.get_num_threads())); cv2.setNumThreads(2)

    data = load_data(root, labels, allow_pilot)
    device = choose_device(device)
    use_amp = bool(amp and device == 'cuda')
    model = build_model(architecture, base=base_channels, pretrained=pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    rng = np.random.default_rng(seed)

    # Pre-letterbox at target training resolution
    prepared = [letterbox(x, t, size=size)[:2] for _, x, t in data['train']]
    steps = steps_per_epoch if steps_per_epoch is not None else max(8, (4 * len(prepared)) // max(1, batch_size))
    history = []; best_score = -1.; best_val = {}; best_epoch = 0
    if device == 'cuda': torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    print('device', device, 'arch', architecture, 'size', size, 'batch', batch_size, 'steps', steps,
          'loss', loss_name, 'aug', aug_mode, 'counts', {k: len(v) for k, v in data.items()}, flush=True)

    status_tag = 'pilot_not_approved' if any(r['quality'] != 'approved' for items in data.values() for r, _, _ in items) else 'trained_pending_test'
    for epoch in range(epochs):
        model.train(); losses = []
        for _ in range(steps):
            idxs = rng.integers(0, len(prepared), batch_size)
            samples = [augment(*prepared[j], rng, mode=aug_mode) for j in idxs]
            x = torch.stack([tensor(a) for a, b in samples]).to(device, non_blocking=True)
            y = torch.from_numpy(np.stack([b for a, b in samples])[:, None]).float().to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=use_amp):
                logits = model(x)
                loss = loss_fn(logits, y, loss_name=loss_name)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(float(loss.detach()))
        scheduler.step()
        val_m = evaluate(model, data['val'], device, size=size)
        mean_loss = float(np.mean(losses))
        score = val_m['val_iou'] if select_metric == 'val_iou' else 0.5 * val_m['val_iou'] + 0.5 * val_m['val_boundary_f1']
        history.append({'epoch': epoch + 1, 'loss': mean_loss, **val_m, 'select_score': score})
        if score > best_score:
            best_score = score; best_val = dict(val_m); best_epoch = epoch + 1
            torch.save({
                'architecture': architecture,
                'base_channels': base_channels,
                'state_dict': model.state_dict(),
                'size': int(size),
                'threshold': 0.5,
                'status': status_tag,
                'seed': int(seed),
                'best_epoch': int(best_epoch),
                'loss_name': loss_name,
                'aug_mode': aug_mode,
                'best_val_iou': best_val['val_iou'],
                'best_val_dice': best_val['val_dice'],
                'best_val_boundary_f1': best_val['val_boundary_f1'],
            }, out / 'best.pt')
        print(f"ep={epoch+1:03d} loss={mean_loss:.4f} val_iou={val_m['val_iou']:.4f} val_bf1={val_m['val_boundary_f1']:.4f}", flush=True)
        with (out / 'history.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(history[0])); w.writeheader(); w.writerows(history)
        if epoch + 1 - best_epoch >= patience:
            print("Early stop: validation plateau", flush=True); break

    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2) if device == 'cuda' else 0.0
    summary = {
        'architecture': architecture,
        'base_channels': base_channels,
        'pretrained': pretrained,
        'size': int(size),
        'batch_size': int(batch_size),
        'steps_per_epoch': int(steps),
        'lr': lr,
        'loss_name': loss_name,
        'aug_mode': aug_mode,
        'amp': use_amp,
        'seed': int(seed),
        'select_metric': select_metric,
        'counts': {k: len(v) for k, v in data.items()},
        'best_val_iou': best_val.get('val_iou', 0.0),
        'best_val_dice': best_val.get('val_dice', 0.0),
        'best_val_boundary_f1': best_val.get('val_boundary_f1', 0.0),
        'best_select_score': best_score,
        'best_epoch': best_epoch,
        'epochs_completed': len(history),
        'min_train_loss': float(min(h['loss'] for h in history)),
        'peak_vram_mb': peak_vram_mb,
        'seconds': round(time.perf_counter() - start, 3),
        'device': device,
        'labels_sha256': hashlib.sha256(Path(labels).read_bytes()).hexdigest(),
    }
    (out / 'train_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return out / 'best.pt'


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--input', required=True, type=Path)
    p.add_argument('--labels', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--epochs', default=60, type=int)
    p.add_argument('--patience', default=18, type=int)
    p.add_argument('--size', default=SIZE, type=int)
    p.add_argument('--batch-size', default=4, type=int)
    p.add_argument('--steps-per-epoch', default=None, type=int)
    p.add_argument('--lr', default=1e-3, type=float)
    p.add_argument('--seed', default=17, type=int)
    p.add_argument('--loss', choices=LOSS_CHOICES, default='bce_dice')
    p.add_argument('--aug-mode', choices=AUG_CHOICES, default='v2')
    p.add_argument('--arch', choices=['FITQKM-ProductUNet-1', 'FITQKM-ProductUNet-ResNet18'], default='FITQKM-ProductUNet-1')
    p.add_argument('--base-channels', default=12, type=int)
    p.add_argument('--pretrained', action='store_true')
    p.add_argument('--no-amp', action='store_true')
    p.add_argument('--select-metric', choices=['val_iou', 'combined'], default='combined')
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--allow-pilot', action='store_true')
    a = p.parse_args()
    train(
        a.input, a.labels, a.out, epochs=a.epochs, device=a.device, allow_pilot=a.allow_pilot,
        seed=a.seed, patience=a.patience, size=a.size, batch_size=a.batch_size,
        steps_per_epoch=a.steps_per_epoch, lr=a.lr, loss_name=a.loss, aug_mode=a.aug_mode,
        architecture=a.arch, base_channels=a.base_channels, pretrained=a.pretrained,
        amp=not a.no_amp, select_metric=a.select_metric
    )
