"""Single inference path for the original file bytes, CLI and FastAPI."""
from pathlib import Path
from scipy.ndimage import gaussian_filter1d, distance_transform_edt
import hashlib
import io
import threading
import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
MALE_WEIGHTS = ROOT / 'upper_runs/train_upper_male_strictaug/weights/best.pt'
LEGACY_WEIGHTS = ROOT / 'upper_runs/train_upper/weights/best.pt'


def resolve_upper_weights():
    """Prefer the retrained male strict-pose checkpoint; keep legacy baseline as fallback."""
    for candidate in (
        MALE_WEIGHTS,
        ROOT / 'upper_runs/train_upper_male/weights/best.pt',
        LEGACY_WEIGHTS,
    ):
        if candidate.is_file():
            return candidate
    return MALE_WEIGHTS


WEIGHTS = resolve_upper_weights()


class Upper:
    def __init__(self, weights_path=None):
        self.size, self.conf = 512, .35
        self.weights_path = Path(weights_path) if weights_path else None
        self.net = None
        self.lock = threading.RLock()

    def load(self):
        with self.lock:
            if self.net is not None:
                return
            wpath = self.weights_path or resolve_upper_weights()
            if not wpath.is_file():
                raise ValueError(f'Thiếu checkpoint segmentation: {wpath}')
            import torch
            from ultralytics import YOLO
            self.device = 0 if torch.cuda.is_available() else 'cpu'
            self.label = torch.cuda.get_device_name(0) if self.device == 0 else 'CPU'
            self.weights_path = wpath
            self.sha = hashlib.sha256(wpath.read_bytes()).hexdigest()
            net = YOLO(str(wpath))
            if net.task != 'segment' or net.names != {0: 'upper'}:
                raise ValueError('Cần checkpoint segmentation một lớp upper.')
            self.net = net

    def predict(self, bgr):
        with self.lock:
            self.load()
            r = self.net.predict(source=bgr, imgsz=self.size, conf=self.conf,
                                 device=self.device, retina_masks=True, verbose=False)[0]
            n = 0 if r.masks is None else len(r.masks.data)
            if n != 1:
                raise ValueError(f'Phát hiện {n} vùng áo. Chọn ảnh một người chính diện hoặc dùng chế độ thủ công.')
            m = r.masks.data[0].cpu().numpy() > .5
            if m.shape != bgr.shape[:2]:
                m = cv2.resize(m.astype('uint8'), bgr.shape[1::-1], interpolation=cv2.INTER_NEAREST)>0
            return m, float(r.boxes.conf[0])


upper = Upper()


def decode(raw, product=False):
    if len(raw) > 24*1024*1024:
        raise ValueError('Giới hạn mỗi ảnh 24 MB.')
    with Image.open(io.BytesIO(raw)) as im:
        if min(im.size)<32 or max(im.size)>8192 or im.width*im.height>12000000:
            raise ValueError('Dùng ảnh từ 32 px đến 12 megapixel, cạnh tối đa 8192 px.')
        if product:
            from PIL import ImageOps
            return np.asarray(ImageOps.exif_transpose(im).convert('RGBA'))
    bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError('Không đọc được ảnh.')
    return bgr


def previews(bgr, m, score):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    mask = m.astype(np.uint8)*255
    overlay = rgb.copy()
    overlay[m] = rgb[m]*.55 + np.array([80,220,0])*.45
    lines, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, lines, -1, (255,0,0), 2)
    cv2.putText(overlay, f'Upper: {score:.3f}', (20,40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    return dict(overlay=overlay, mask=mask, cutout=np.dstack((rgb,mask)))


def product_mask(rgba):
    alpha = rgba[:,:,3]
    if alpha.min() < 128:
        m = alpha >= 128
    else:
        # Only remove near-white pixels connected to an image boundary.
        bg = rgba[:,:,:3].min(2) >= 240
        _, labels = cv2.connectedComponents(bg.astype('uint8'))
        edge = np.unique(np.r_[labels[0],labels[-1],labels[:,0],labels[:,-1]])
        m = ~np.isin(labels, edge[edge!=0])
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype('uint8'))
    if n < 2:
        raise ValueError('Không tách được áo. Dùng PNG có nền trong suốt.')
    m = lab == 1+np.argmax(stats[1:,4])
    if not .01 < m.mean() < .97:
        raise ValueError('Không xác định được nền. Dùng PNG tách nền, chừa lề quanh áo.')
    return m


def transfer(bgr, mask, rgba):
    """Map visible fabric scanlines onto the existing silhouette. No body synthesis."""
    src = product_mask(rgba)
    person = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    out = person.copy()
    sy = np.flatnonzero(src.any(axis=1))
    ty = np.flatnonzero(mask.any(axis=1))
    if not len(ty):
        raise ValueError('Mask áo rỗng.')
    # Align the sleeve-to-torso transition before interpolating widths.
    def geometry(region, rows):
        sub = region[rows]
        left = sub.argmax(1).astype(float)
        right = sub.shape[1]-1-sub[:,::-1].argmax(1).astype(float)
        h = len(rows)
        if h < 16:
            raise ValueError('Vùng áo quá nhỏ để ghép.')
        smooth = lambda z: gaussian_filter1d(z, max(1,h*.034), mode='nearest')
        width = smooth(right-left)
        lo, hi = int(.27*h), int(.73*h)
        joint = lo + np.argmin(np.gradient(width)[lo:hi])
        if width[max(0,joint-h//12)]-width[min(h-1,joint+h//12)] < .09*width.max():
            joint = h//2
        # Avoid magnifying a narrow strip at shoulder and hem.
        mid = smooth((left+right)*.5)
        for v in [mid,width]:
            v[:h//10] = v[h//10]
            v[-h//10:] = v[-h//10-1]
        return mid,np.maximum(width,1),joint

    sc, sw, sj = geometry(src,sy)
    tc, tw, tj = geometry(mask,ty)
    idx = np.interp(np.arange(len(ty)),[0,tj,len(ty)-1],[0,sj,len(sy)-1])
    mid = np.interp(idx,np.arange(len(sy)),sc)
    ratio = gaussian_filter1d(np.interp(idx,np.arange(len(sy)),sw)/tw, max(1,len(ty)*.025))
    y,x = np.nonzero(mask)
    k = np.searchsorted(ty,y)
    xx = np.clip(np.rint(mid[k]+(x-tc[k])*ratio[k]).astype(int),0,src.shape[1]-1)
    yy = sy[np.rint(idx[k]).astype(int)]
    # Pad boundary samples with the nearest fabric pixel, never the white background.
    missing = ~src[yy,xx]
    if missing.any():
        nearest = distance_transform_edt(~src,return_distances=False,return_indices=True)
        yy[missing],xx[missing] = nearest[:,yy[missing],xx[missing]]
    fabric = rgba[yy,xx,:3].astype('float32')
    # Transfer low-frequency light only. Preserve every pixel outside the mask.
    roi = np.s_[y.min():y.max()+1,x.min():x.max()+1]
    m = mask[roi]
    lum = cv2.cvtColor(person[roi],cv2.COLOR_RGB2GRAY).astype('float32')
    blur = lambda v: cv2.GaussianBlur(v,(0,0),max(2,m.shape[1]/40))
    light = blur(lum*m)/np.maximum(blur(m.astype('float32')),1e-4)
    gain = np.clip(1+(light[m]-np.median(light[m]))/255,.8,1.2)
    out[mask] = np.rint(np.clip(fabric*gain[:,None],0,255))
    return dict(product=src.astype('uint8')*255, result=out)


def inspect_person(raw, radius=0):
    """
    Thực hiện phân đoạn và tinh chỉnh mask.
    Hàm được gọi trực tiếp từ ứng dụng Desktop.
    """

    import time
    from mask_refine import refine_mask

    start = time.perf_counter()

    # Đọc ảnh bằng hàm hiện có
    bgr = decode(raw)

    h, w = bgr.shape[:2]

    # Giới hạn kích thước ảnh xử lý
    if max(h, w) > 1000:

        ratio = 1000 / max(h, w)

        bgr = cv2.resize(
            bgr,
            (
                max(1, round(w * ratio)),
                max(1, round(h * ratio))
            ),
            interpolation=cv2.INTER_AREA
        )

    # Chuyển BGR sang RGB
    rgb = np.ascontiguousarray(
        bgr[:, :, ::-1]
    )

    # YOLO26s-seg
    mask, confidence = upper.predict(bgr)

    # Mask Refinement
    refined, alpha = refine_mask(
        bgr,
        mask,
        radius=None if radius == 0 else radius
    )

    # Tạo ảnh Overlay
    overlay = rgb.copy()

    overlay[refined] = (
        0.55 * rgb[refined]
        + 0.45 * np.array([30, 200, 90])
    ).astype(np.uint8)

    # Các ảnh kết quả trung gian
    views = {
        "person": rgb,

        "raw": mask.astype(np.uint8) * 255,

        "refined": refined.astype(np.uint8) * 255,

        "alpha": alpha,

        "overlay": overlay,

        "cutout": np.dstack([rgb, alpha])
    }

    # Thông tin xử lý
    meta = {
        "confidence": float(confidence),

        "device": upper.label,

        "weights": str(upper.weights_path) if upper.weights_path else str(WEIGHTS),

        "sha256": upper.sha,

        "seconds": round(
            time.perf_counter() - start, 3
        ),

        "width": rgb.shape[1],

        "height": rgb.shape[0],

        "radius": radius
    }

    return views, meta