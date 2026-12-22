"""FITQKM: compare existing upper masks without overwriting any previous output."""
from pathlib import Path
from datetime import datetime
import argparse
import csv
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent


def refine_mask(bgr, mask, radius=None):
    """Return (boolean geometry mask, uint8 alpha). Input: original BGR, binary mask."""
    if mask.ndim != 2 or bgr.shape[:2] != mask.shape:
        raise ValueError("Image/mask dimensions differ")
    m = (mask > 0).astype(np.uint8)
    if m.min() == m.max():
        raise ValueError("Empty or full mask")
    r = int(np.clip(round(min(m.shape)/480), 1, 5)) if radius is None else radius
    if not 1 <= r <= 6:
        raise ValueError("radius must be 1..6")
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*r+1, 2*r+1))
    low = cv2.erode(m, kernel)
    high = cv2.dilate(m, kernel)
    clean = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)
    clean = cv2.morphologyEx(clean, cv2.MORPH_OPEN, kernel)
    # Local linear guided filter; original luminance is the guide.
    guide = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)/255
    p = clean.astype(np.float32)
    def mean(x):
        return cv2.blur(x, (4*r+1, 4*r+1))
    g, f = mean(guide), mean(p)
    a = (mean(guide*p)-g*f)/(np.maximum(mean(guide*guide)-g*g,0)+0.025**2)
    q = mean(a)*guide + mean(f-a*g)
    # Constrain edits to a narrow band around the original boundary.
    q = np.clip(q, low, high)
    refined = q >= .5
    if not refined.any() or refined.all():
        raise ValueError("Degenerate result, inspect original mask")
    alpha = np.clip((q-.15)/.70,0,1)
    alpha = np.rint(255*alpha*alpha*(3-2*alpha)).astype(np.uint8)
    return refined, alpha


def read(path, mode):
    image = cv2.imdecode(np.fromfile(str(path),dtype=np.uint8), mode)
    if image is None:
        raise ValueError("Unreadable file")
    return image


def save(path, data):
    ok, buf = cv2.imencode('.png', data)
    if not ok:
        raise OSError("PNG encoding failed")
    buf.tofile(str(path))


def process(path, masks, output, radius):
    source = masks / (path.name+'_mask.png')
    if not source.is_file():
        return ['NO_MASK','','','','']
    image = read(path, cv2.IMREAD_COLOR)
    raw = read(source, cv2.IMREAD_GRAYSCALE) >= 128
    new, alpha = refine_mask(image, raw, radius)
    plus, minus = new & ~raw, raw & ~new
    changed = int(plus.sum()+minus.sum())
    folder = output / path.name
    folder.mkdir()
    save(folder/'refined.png',new.astype(np.uint8)*255)
    save(folder/'alpha.png',alpha)
    save(folder/'cutout.png',np.dstack((image,alpha)))
    review = (image*.65).astype(np.uint8)
    review[plus] = (0,255,0)
    review[minus] = (0,0,255)
    save(folder/'changes.png',review)
    panels = []
    for label, m in [('YOLO',raw),('REFINED',new)]:
        panel = image.copy()
        contours = cv2.findContours(m.astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]
        cv2.drawContours(panel,contours,-1,(0,255,255),1)
        cv2.putText(panel,label,(10,30),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,0,200),2)
        panels.append(panel)
    save(folder/'compare.png',np.hstack(panels))
    return ['OK',int(plus.sum()),int(minus.sum()),round(100*changed/int(raw.sum()),5),
            round(float((raw&new).sum()/(raw|new).sum()),7)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--name',default='',help='Substring of input filename')
    parser.add_argument('--radius',type=int,choices=range(1,7))
    args = parser.parse_args()
    base = args.root/'real_test'
    files = sorted(p for p in (base/'input').glob('*') if p.suffix.lower() in
                   {'.jpg','.png','.webp','.jpeg'} and args.name.lower() in p.name.lower())
    if not files:
        raise SystemExit('No matching image in '+str(base/'input'))
    out = base/'refinement'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    count = 0
    with (out/'summary.csv').open('w',newline='',encoding='utf-8-sig') as fp:
        writer = csv.writer(fp)
        writer.writerow(['file','status','added_px','removed_px','changed_pct_of_raw','iou_vs_raw'])
        for path in files:
            try:
                row = process(path,base/'masks',out,args.radius)
            except (ValueError,OSError,cv2.error) as e:
                row = ['ERROR '+str(e),'','','','']
            writer.writerow([path.name]+row)
            print(path.name, *row)
            count += int(row[0]=='OK')
    print('Processed',count,'of',len(files))
    print('Output:',out)
    if not count:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
