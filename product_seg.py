"""Offline product foreground segmentation; no weights or network needed."""
import cv2
import numpy as np
from scipy import ndimage as ndi

METHODS = ('auto', 'flood', 'lab', 'grabcut')

def iou(a,b):
    union=np.count_nonzero(a|b)
    return float(np.count_nonzero(a&b)/union) if union else 1.0

def edge_connected(bg):
    _, labels = cv2.connectedComponents(bg.astype(np.uint8), connectivity=4)
    ids=np.unique(border(labels)); ids=ids[ids!=0]
    flags=np.zeros(int(labels.max())+1,bool);flags[ids]=True
    return flags[labels]

def largest(mask):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype('uint8'),8)
    if n < 2: raise ValueError('Không tìm thấy vùng áo.')
    k=1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]))
    return labels==k, float((stats[1:,cv2.CC_STAT_AREA].sum()-stats[k,cv2.CC_STAT_AREA])/mask.size)

def border(a):
    return np.concatenate((a[0],a[-1],a[:,0],a[:,-1]),axis=0)

def valid(mask): return .005 < float(mask.mean()) < .97

def refine_product_mask(rgb, mask, prob=None, max_hole_frac=0.004):
    """Structure-preserving adaptive boundary refinement (Stage 2C.5).
    Preserves narrow armpit gaps, V-necks, blazer openings, and gile armholes.
    """
    m = np.asarray(mask, dtype=bool)
    h, w = m.shape
    if not m.any() or m.all():
        return m, np.rint(m.astype(np.float32) * 255).astype(np.uint8)

    # 1. Connected-component pruning: keep main garment + any substantial part (>=15% of main)
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
    if n_cc >= 2:
        areas = stats[1:, cv2.CC_STAT_AREA]
        max_area = int(areas.max())
        keep_ids = [1 + i for i, ar in enumerate(areas) if ar >= max(32, 0.15 * max_area)]
        m = np.isin(labels, keep_ids)

    # 2. Conditional small-hole filling (fills tiny interior pinholes, NEVER large armholes/openings)
    fg_area = int(m.sum())
    filled = ndi.binary_fill_holes(m)
    holes = filled & ~m
    if holes.any():
        nh, h_lab, h_stats, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8), 8)
        hole_cap = max(16, int(round(max_hole_frac * fg_area)))
        for hid in range(1, nh):
            if int(h_stats[hid, cv2.CC_STAT_AREA]) <= hole_cap:
                m[h_lab == hid] = True

    # 3. Narrow-band edge-aware guided refinement scaled to resolution
    r = int(np.clip(round(min(h, w) / 480.0), 1, 3))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    lo = cv2.erode(m.astype(np.uint8), kernel) > 0
    hi = cv2.dilate(m.astype(np.uint8), kernel) > 0

    guide = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    src_p = np.clip(prob.astype(np.float32), 0.0, 1.0) if prob is not None else m.astype(np.float32)
    win = 4 * r + 1
    mean_g = cv2.boxFilter(guide, cv2.CV_32F, (win, win), borderType=cv2.BORDER_REFLECT)
    mean_p = cv2.boxFilter(src_p, cv2.CV_32F, (win, win), borderType=cv2.BORDER_REFLECT)
    mean_gp = cv2.boxFilter(guide * src_p, cv2.CV_32F, (win, win), borderType=cv2.BORDER_REFLECT)
    var_g = np.maximum(cv2.boxFilter(guide * guide, cv2.CV_32F, (win, win), borderType=cv2.BORDER_REFLECT) - mean_g * mean_g, 0.0)
    a_coef = (mean_gp - mean_g * mean_p) / (var_g + 0.02 ** 2)
    b_coef = mean_p - a_coef * mean_g
    q = cv2.boxFilter(a_coef, cv2.CV_32F, (win, win), borderType=cv2.BORDER_REFLECT) * guide + cv2.boxFilter(b_coef, cv2.CV_32F, (win, win), borderType=cv2.BORDER_REFLECT)
    # Constrain strictly to [lo, hi] narrow band to protect thin structural details
    q = np.clip(q, lo.astype(np.float32), hi.astype(np.float32))
    refined = q >= 0.5
    if not valid(refined):
        refined = m
        q = cv2.GaussianBlur(m.astype(np.float32), (3, 3), 0.55)
    alpha = np.clip((q - 0.12) / 0.76, 0.0, 1.0)
    alpha = np.rint(255.0 * alpha * alpha * (3.0 - 2.0 * alpha)).astype(np.uint8)
    return refined, alpha


def assess_mask_quality(rgb, mask, prob=None, peer_masks=None):
    """GT-free mask quality & anomaly scoring at inference time (Stage 2C.6)."""
    m = np.asarray(mask, dtype=bool)
    h, w = m.shape
    area = float(m.mean())
    b_touch = float(border(m).mean())
    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
    cc_count = max(0, n_cc - 1)
    if cc_count > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        sec_ratio = float((areas.sum() - areas.max()) / max(1, areas.sum()))
    else:
        sec_ratio = 0.0

    # Edge alignment between mask contour and RGB/Lab image gradient
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    grad_sq = np.zeros((h, w), dtype=np.float32)
    for ch in range(3):
        gx = cv2.Sobel(lab[:, :, ch], cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(lab[:, :, ch], cv2.CV_32F, 0, 1, ksize=3)
        grad_sq += gx * gx + gy * gy
    grad = np.sqrt(grad_sq)
    # Dilate edge support by 2 px to allow small anti-aliasing offsets
    grad_d = cv2.dilate(grad, np.ones((5, 5), np.uint8))
    contour = m ^ ndi.binary_erosion(m)
    if contour.any():
        # Strong edge threshold relative to image background gradient
        edge_thr = max(3.5, float(np.percentile(grad, 70)))
        edge_support = float((grad_d[contour] >= edge_thr).mean())
    else:
        edge_support = 0.0

    uncertain_frac = None
    mean_entropy = None
    if prob is not None:
        pf = np.clip(prob.astype(np.float32), 1e-6, 1.0 - 1e-6)
        uncertain_frac = float(((pf >= 0.2) & (pf <= 0.8)).mean())
        mean_entropy = float((-(pf * np.log2(pf) + (1.0 - pf) * np.log2(1.0 - pf))).mean())

    consensus_iou = None
    if peer_masks:
        ious = [iou(m, pm) for pm in peer_masks if pm is not None and valid(pm)]
        if ious:
            consensus_iou = float(np.median(ious))

    # Composite GT-free quality score in [0, 1]
    score = 1.0
    warnings = []
    anomalous = False

    if not (0.04 <= area <= 0.85):
        score -= 0.40
        anomalous = True
        warnings.append(f'Diện tích mask bất thường ({area:.1%}).')
    elif area < 0.08 or area > 0.80:
        score -= 0.12

    if b_touch > 0.08:
        score -= min(0.45, b_touch * 2.0)
        anomalous = True
        warnings.append(f'Mask chạm biên ảnh quá nhiều ({b_touch:.1%}).')
    elif b_touch > 0.025:
        score -= 0.08
        warnings.append('Áo chạm biên ảnh hoặc nền sót.')

    if cc_count > 3 or sec_ratio > 0.12:
        score -= 0.20
        anomalous = True
        warnings.append(f'Mask bị phân mảnh ({cc_count} vùng liên thông).')

    if edge_support < 0.25:
        score -= 0.28
        anomalous = True
        warnings.append(f'Đường biên mask ít khớp biên ảnh gốc ({edge_support:.0%}).')
    elif edge_support < 0.45:
        score -= 0.06

    if uncertain_frac is not None and uncertain_frac > 0.42:
        score -= min(0.35, (uncertain_frac - 0.35) * 1.4)
        anomalous = True
        warnings.append(f'Độ bất định mô hình cao ({uncertain_frac:.1%} pixel).')
    if mean_entropy is not None and mean_entropy > 0.82:
        score -= 0.15
        anomalous = True

    if consensus_iou is not None and consensus_iou < 0.75:
        score -= 0.10
        warnings.append(f'Các thuật toán phân vùng bất đồng (IoU đồng thuận {consensus_iou:.1%}).')

    score = float(np.clip(score, 0.0, 1.0))
    return {
        'quality_score': round(score, 4),
        'is_anomalous': bool(anomalous or score < 0.60),
        'area_fraction': round(area, 4),
        'border_touch_fraction': round(b_touch, 4),
        'cc_count': int(cc_count),
        'secondary_area_ratio': round(sec_ratio, 4),
        'edge_support': round(edge_support, 4),
        'uncertain_frac': None if uncertain_frac is None else round(uncertain_frac, 4),
        'mean_entropy': None if mean_entropy is None else round(mean_entropy, 4),
        'consensus_iou': None if consensus_iou is None else round(consensus_iou, 4),
        'warnings': warnings,
    }

def flood(rgb):
    rgb=rgb.astype(np.float32); edge=border(rgb)
    center=np.median(edge,axis=0)
    spread=float(np.percentile(np.max(np.abs(edge-center),axis=1),75))
    threshold=float(np.clip(2*spread+8,10,35))
    return largest(~edge_connected(np.max(np.abs(rgb-center),axis=2)<=threshold))[0]

def lab_seed(rgb):
    lab=cv2.cvtColor(rgb.astype(np.float32)/255,cv2.COLOR_RGB2LAB)
    # Fit slowly varying background to the border, robust against a few foreground pixels.
    h,w=lab.shape[:2]; y,x=np.mgrid[-1:1:complex(h),-1:1:complex(w)]
    A=np.stack((np.ones_like(x),x,y),axis=-1).astype(np.float32)
    e=border(A); c=border(lab); keep=np.ones(len(c),bool)
    for _ in range(4):
        coef=np.linalg.lstsq(e[keep],c[keep],rcond=None)[0]
        err=np.linalg.norm(c-e@coef,axis=1)
        keep=err<=max(2,float(np.percentile(err,80)))
        if keep.sum()<10:break
    d=np.linalg.norm(lab-A@coef,axis=-1)
    spread=float(np.percentile(border(d),80))
    # Background-only threshold: dark print must not hide low-contrast white fabric.
    threshold=float(np.clip(2.5*spread+1.5,1.5,18))
    bg=edge_connected(d<=threshold)
    mask,discard=largest(~bg)
    return mask,d,threshold,spread,discard

def graphcut(rgb,seed,d,t):
    h,w=seed.shape
    scale=min(1.,480/max(h,w))
    size=(max(1,round(w*scale)),max(1,round(h*scale)))
    small=cv2.resize(rgb,size,interpolation=cv2.INTER_AREA) if scale<1 else rgb
    ss=cv2.resize(seed.astype('uint8'),size,interpolation=cv2.INTER_NEAREST)>0 if scale<1 else seed
    k=max(1,round(min(ss.shape)*.007)); kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*k+1,2*k+1))
    outer=cv2.dilate(ss.astype('uint8'),kernel)>0
    inner=cv2.erode(ss.astype('uint8'),kernel)>0
    gm=np.full(ss.shape,cv2.GC_PR_BGD,np.uint8)
    gm[~outer]=cv2.GC_BGD; gm[ss]=cv2.GC_PR_FGD;gm[inner]=cv2.GC_FGD
    if not inner.any() or not (~outer).any():raise ValueError('Thiếu vùng mẫu GrabCut.')
    cv2.grabCut(cv2.cvtColor(small,cv2.COLOR_RGB2BGR),gm,None,np.zeros((1,65),np.float64),np.zeros((1,65),np.float64),2,cv2.GC_INIT_WITH_MASK)
    result=(gm==cv2.GC_FGD)|(gm==cv2.GC_PR_FGD)
    if scale<1:
        prob=cv2.resize(result.astype(np.float32),(w,h),interpolation=cv2.INTER_LINEAR)
        # Use full-resolution Lab boundary where the downsampled decision is ambiguous.
        result=(prob>.65)|((prob>=.35)&seed)
        k2=max(1,round(k/scale)); ker=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*k2+1,2*k2+1))
        result=(result| (cv2.erode(seed.astype('uint8'),ker)>0)) & (cv2.dilate(seed.astype('uint8'),ker)>0)
    return largest(result)[0]

def segment(rgba, method='auto'):
    if method not in METHODS:raise ValueError('Phương pháp không hợp lệ.')
    rgb=np.ascontiguousarray(rgba[:,:,:3]); a=rgba[:,:,3].copy(); warnings=[]; scores={}
    if a.min()<128:
        mask=a>=128
        if not valid(mask):raise ValueError('Alpha không hợp lệ.')
        name='PNG alpha'; baseline=mask.copy(); candidate=mask.copy()
        # Preserve supplied alpha exactly, never guess missing pixels.
        _,discard=largest(mask)
        if discard>.005:warnings.append('Alpha có nhiều vùng rời; kiểm tra phụ kiện hoặc nền sót.')
    else:
        try: baseline=flood(rgb); baseline=baseline if valid(baseline) else None
        except ValueError: baseline=None
        try:
            lab,d,t,spread,discard=lab_seed(rgb)
            if not valid(lab):raise ValueError('Mask Lab không hợp lệ.')
        except ValueError:
            if method!='flood' or baseline is None:raise ValueError('Không tách được áo đáng tin cậy; dùng PNG alpha hoặc mask đã kiểm tra.')
            lab=None; spread=None;discard=0
        gc=None
        if lab is not None and method in ('auto','grabcut'):
            try:
                gc=graphcut(rgb,lab,d,t)
                if not valid(gc):gc=None
            except (ValueError,cv2.error):gc=None
        if method=='flood': mask=baseline;name='Flood Fill'
        elif method=='lab':mask=lab;name='Lab + Flood Fill'
        elif method=='grabcut':mask=gc;name='Lab + GrabCut'
        else:
            mask=gc if gc is not None and iou(gc,lab)>=.85 else lab
            name='Lab + GrabCut' if mask is gc else 'Lab + Flood Fill'
            if gc is None or mask is not gc:warnings.append('GrabCut không ổn định; dùng mask Lab.')
        if mask is None or not valid(mask):raise ValueError('Phương pháp không tạo được mask hợp lệ.')
        candidate=lab if lab is not None else mask
        if spread is not None and spread>12:warnings.append('Nền phức tạp hoặc không đồng nhất.')
        if discard>.005:warnings.append('Có vùng rời bị loại; kiểm tra phụ kiện/quần đi kèm.')
        if baseline is None:warnings.append('Flood Fill cơ sở không tạo được mask hợp lệ.')
        if baseline is not None:
            scores['iou_vs_flood']=iou(mask,baseline)
            if scores['iou_vs_flood']<.90:warnings.append('Các thuật toán bất đồng; cần kiểm tra bằng mắt.')
        if gc is not None:scores['iou_lab_grabcut']=iou(lab,gc)
        # Feather only within ~1px of the predicted edge. No semantic reconstruction.
        a=np.rint(cv2.GaussianBlur(mask.astype(np.float32),(3,3),.55)*255).astype(np.uint8)
    if float(border(mask).mean())>.025:warnings.append('Áo chạm biên ảnh hoặc nền sót.')
    if not .04<float(mask.mean())<.85:warnings.append('Diện tích bất thường; kiểm tra ảnh đầu vào.')
    cut=rgba.copy();cut[:,:,3]=a
    overlay=rgb.copy();overlay[mask]=np.rint(rgb[mask]*.65+np.array([30,190,105])*.35).astype(np.uint8)
    diff=(rgb*.55).astype(np.uint8)
    if baseline is not None:
        diff[mask&~baseline]=[30,220,90];diff[baseline&~mask]=[230,55,55]
    return {'product':rgba,'mask':mask.astype(np.uint8)*255,'cutout':cut,'alpha':a,'overlay':overlay,'difference':diff}, {'method':name,'requested_method':method,'area_fraction':float(mask.mean()),'warnings':warnings,'review_required':bool(warnings),**scores}
