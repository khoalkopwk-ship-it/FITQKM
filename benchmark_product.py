"""Controlled test using already transparent product images, not independent labels.
Usage: python benchmark_product.py --input alpha_products --out benchmark_results
"""
import argparse,csv,json,time
from pathlib import Path
import cv2
import numpy as np
from processing import read_image
from product_seg import METHODS,segment
from product_dataset import metrics,write_csv,EXT

def run(root,out):
    if out.exists() and any(out.iterdir()):raise ValueError('Chọn thư mục đầu ra mới.')
    out.mkdir(parents=True,exist_ok=True); rows=[]; skipped=[]
    for p in sorted(root.iterdir()):
        if p.suffix.lower() not in EXT:continue
        rgba,_=read_image(p,'RGBA'); a=rgba[:,:,3]/255.;gt=a>=.5
        if not gt.any() or gt.all() or a.min()>=.5:skipped.append(p.name);continue
        h,w=gt.shape;y,x=np.indices((h,w),dtype=np.float32)
        gradient=np.repeat((195+52*x/max(1,w-1)+4*y/max(1,h-1))[:,:,None],3,axis=2)
        backgrounds={'white':np.full((h,w,3),255.),'gray':np.full((h,w,3),188.),'gradient':gradient}
        for name,bg in backgrounds.items():
            sample=np.dstack([np.rint(rgba[:,:,:3]*a[:,:,None]+bg*(1-a[:,:,None])).astype(np.uint8),np.full((h,w),255,np.uint8)])
            for method in METHODS:
                row={'file':p.name,'background':name,'method':method};rows.append(row);start=time.perf_counter()
                try:
                    images,meta=segment(sample,method);row.update(status='ok',actual_method=meta['method'],**metrics(images['mask']>0,gt))
                except Exception as e:row.update(status='failed',error=str(e))
                row['seconds']=round(time.perf_counter()-start,4)
        print(p.name,flush=True)
    if not rows:raise ValueError('Không có ảnh alpha hợp lệ.')
    write_csv(out/'benchmark.csv',rows)
    summary={'reference':'Alpha có sẵn, compositing trên nền nhân tạo; không phải nhãn người gán độc lập.','skipped':skipped,'methods':{}}
    for method in METHODS:
        e=[r for r in rows if r['method']==method];ok=[r for r in e if r['status']=='ok']
        summary['methods'][method]={'total':len(e),'ok':len(ok),'mean_iou_all':float(sum(r.get('iou',0) for r in e)/len(e)),'min_iou_all':float(min(r.get('iou',0) for r in e)),'mean_dice_all':float(sum(r.get('dice',0) for r in e)/len(e)),'mean_boundary_f1_all':float(sum(r.get('boundary_f1',0) for r in e)/len(e)),'median_seconds':float(np.median([r['seconds'] for r in ok])) if ok else None}
    (out/'benchmark_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8');return summary
if __name__=='__main__':
    cv2.setNumThreads(2);p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();print(json.dumps(run(a.input,a.out),ensure_ascii=False,indent=2))
