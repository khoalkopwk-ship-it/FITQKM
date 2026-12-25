"""Non-destructive product dataset audit, candidate mask generation and evaluation.
python product_dataset.py --input dataset/products --out dataset/product_stage2
Ground truth: optional masks/<relative image path without extension>.png, authored independently.
"""
from pathlib import Path
from collections import Counter, defaultdict
import argparse,csv,hashlib,json,time
import cv2
import numpy as np
from PIL import Image,ImageOps
from scipy import ndimage as ndi
from processing import read_image, analyze_product
from product_seg import iou, METHODS
EXT={'.png','.jpg','.jpeg','.webp','.bmp'}

def dhash(path):
    with Image.open(path) as im:
        im=ImageOps.exif_transpose(im).convert('L').resize((9,8),Image.Resampling.LANCZOS)
        a=np.asarray(im); return int(''.join('1' if b else '0' for b in (a[:,1:]>a[:,:-1]).ravel()),2)

def extended_metrics(p,t):
    p,t=p.astype(bool),t.astype(bool)
    if not t.any() or t.all():raise ValueError('Ground truth rỗng hoặc đầy.')
    tp=int((p&t).sum());fp=int((p&~t).sum());fn=int((~p&t).sum())
    pb=p^ndi.binary_erosion(p);tb=t^ndi.binary_erosion(t)
    tol=max(1,round(.005*np.hypot(*t.shape)))
    b_prec=float((pb & (ndi.distance_transform_edt(~tb)<=tol)).sum()/max(1,pb.sum()))
    b_rec=float((tb & (ndi.distance_transform_edt(~pb)<=tol)).sum()/max(1,tb.sum())) if pb.any() else 0.
    return {
        'iou':iou(p,t),
        'dice':float(2*tp/max(1,2*tp+fp+fn)),
        'precision':float(tp/max(1,tp+fp)),
        'recall':float(tp/max(1,tp+fn)),
        'boundary_precision':b_prec,
        'boundary_recall':b_rec,
        'boundary_f1':2*b_prec*b_rec/max(1e-12,b_prec+b_rec),
        'boundary_tol_px':int(tol),
    }

def metrics(p,t):
    m=extended_metrics(p,t)
    return {'iou':m['iou'],'dice':m['dice'],'boundary_f1':m['boundary_f1']}

def write_csv(path, rows, fields=None):
    fields=fields or list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        if fields:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def run(root,out,gt=None,all_methods=False):
    root,out=root.resolve(),out.resolve()
    if root==out or root in out.parents or out in root.parents:raise ValueError('Thư mục đầu vào/đầu ra phải tách biệt, không lồng nhau.')
    if out.exists() and any(out.iterdir()):raise ValueError('Thư mục kết quả phải mới hoặc trống để tránh ghi đè.')
    paths=sorted(p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in EXT)
    if not paths:raise ValueError('Không tìm thấy ảnh.')
    out.mkdir(parents=True,exist_ok=True)
    sources={}
    if (root/'sources.csv').is_file():
        with (root/'sources.csv').open(encoding='utf-8-sig',newline='') as f:
            for r in csv.DictReader(f):sources[r.get('filename','').replace('\\','/')]=r
    rows=[]; evaluations=[]; seen={}; hashes=[]
    for p in paths:
        rel=p.relative_to(root);category=rel.parts[0] if len(rel.parts)>1 else 'unclassified'
        uid=hashlib.sha256(rel.as_posix().encode()).hexdigest()[:16]
        sha=hashlib.sha256(p.read_bytes()).hexdigest(); source=sources.get(rel.as_posix(),{})
        row={'id':uid,'input':rel.as_posix(),'category':category,'sha256':sha,'source_url':source.get('source_url',''),'source_hash_match':str(source.get('sha256','')==sha) if source.get('sha256') else '', 'review':'pending','duplicate_of':'','near_duplicate_of':'','split':'unassigned'}
        rows.append(row)
        try:
            rgba,orig=read_image(p,'RGBA'); h,w=rgba.shape[:2]
            row.update(original_width=orig[0],original_height=orig[1],width=w,height=h)
            if sha in seen:
                row.update(status='duplicate',duplicate_of=seen[sha]);continue
            seen[sha]=uid; dh=dhash(p)
            near=[old for old,v in hashes if (v^dh).bit_count()<=4];row['near_duplicate_of']=';'.join(near);hashes.append((uid,dh))
            if 'suit' in category.lower() or 'bo_suit' in category.lower():
                row.update(status='excluded_set',warnings='Có thể chứa quần; cần ảnh áo khoác riêng.');continue
            if min(orig)<256: row['quality_flag']='low_resolution'
            r=analyze_product(p,'auto'); row.update(status='candidate',method=r.meta['method'],seconds=r.meta['seconds'],area_fraction=r.meta['area_fraction'],warnings='; '.join(r.meta['warnings']),iou_vs_flood=r.meta.get('iou_vs_flood',''))
            folder=out/'candidates'/uid;folder.mkdir(parents=True)
            for key in ('product','mask','alpha','cutout','overlay','difference'):Image.fromarray(r.images[key]).save(folder/(key+'.png'),compress_level=1)
            row['candidate_mask']=(folder/'mask.png').relative_to(out).as_posix()
            ref=None
            if gt is not None:
                g=gt/rel.with_suffix('.png')
                if g.is_file():
                    with Image.open(g) as im:
                        if im.size not in (orig,(w,h)):raise ValueError('Ground truth sai kích thước.')
                        ref=np.asarray(im.convert('L').resize((w,h),Image.Resampling.NEAREST))>=128
                    if not ref.any() or ref.all():raise ValueError('Ground truth rỗng hoặc đầy.')
            for method in METHODS if all_methods else ('auto',):
                ev={'id':uid,'category':category,'method':method,'ground_truth':ref is not None};evaluations.append(ev)
                try:
                    result=r if method=='auto' else analyze_product(p,method)
                    ev.update(status='ok',seconds=result.meta['seconds'],actual_method=result.meta['method'])
                    if ref is not None:ev.update(metrics(result.images['mask']>0,ref))
                except Exception as e:ev.update(status='failed',error=str(e))
        except Exception as e:row.update(status='failed',warnings=str(e))
        if len(rows)%10==0:print(f'{len(rows)}/{len(paths)}',flush=True)
    write_csv(out/'manifest.csv',rows);write_csv(out/'evaluation.csv',evaluations)
    summary={'total':len(rows),'status':dict(Counter(r['status'] for r in rows)),'categories':dict(Counter(r['category'] for r in rows)),'near_duplicate_flags':sum(bool(r['near_duplicate_of']) for r in rows),'warning_candidates':sum(r['status']=='candidate' and bool(r.get('warnings')) for r in rows),'ground_truth_cases':sum(e['ground_truth'] and e['method']=='auto' for e in evaluations),'methods':{}}
    for method in METHODS:
        e=[r for r in evaluations if r['method']==method];ok=[r for r in e if r['status']=='ok'];scored=[r for r in ok if 'iou' in r]
        if e:summary['methods'][method]={'total':len(e),'ok':len(ok),'scored':len(scored),'mean_iou':float(np.mean([r['iou'] for r in scored])) if scored else None,'mean_dice':float(np.mean([r['dice'] for r in scored])) if scored else None,'mean_boundary_f1':float(np.mean([r['boundary_f1'] for r in scored])) if scored else None,'median_seconds':float(np.median([r['seconds'] for r in ok])) if ok else None}
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8');return summary

if __name__=='__main__':
    cv2.setNumThreads(2)
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--gt',type=Path);p.add_argument('--compare',action='store_true');a=p.parse_args();print(json.dumps(run(a.input,a.out,a.gt,a.compare),ensure_ascii=False,indent=2))
