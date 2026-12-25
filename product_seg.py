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
