"""All methods evaluated on identical held-out images; failed predictions score zero."""
import argparse,csv,json,time
from pathlib import Path
import cv2,numpy as np
from PIL import Image
from train_product import load_data
from product_dataset import extended_metrics,write_csv
from processing import analyze_product,read_image
from product_seg import METHODS

def run(root,labels,out,weights=None,allow_pilot=False,split='test',methods_override=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=False);data=load_data(root,labels,allow_pilot);rows=[]
    if split not in data:raise ValueError(f'Split không hợp lệ: {split}')
    methods=list(methods_override) if methods_override else (list(METHODS)+(['unet'] if weights else []))
    for r,rgb,gt in data[split]:
        p=Path(root)/r['image'];rgba,_=read_image(p,'RGBA');h,w=rgba.shape[:2];t=cv2.resize(gt.astype('uint8'),(w,h),interpolation=cv2.INTER_NEAREST)>0
        for method in methods:
            start=time.perf_counter();row={'image':r['image'],'category':r['category'],'method':method,'quality':r['quality'],'split':split};rows.append(row)
            try:
                z=analyze_product(p,method,weights=weights);pred=z.images['mask']>0;row.update(status='ok',actual_method=z.meta['method'],**extended_metrics(pred,t))
                if method in ('auto','unet','hybrid'):
                    target=out/'predictions'/method/Path(r['image']).with_suffix('.png');target.parent.mkdir(parents=True,exist_ok=True);Image.fromarray(pred.astype('uint8')*255).save(target)
            except Exception as e:row.update(status='failed',error=str(e),iou=0.,dice=0.,precision=0.,recall=0.,boundary_precision=0.,boundary_recall=0.,boundary_f1=0.,boundary_tol_px=0)
            row['seconds']=round(time.perf_counter()-start,4)
        print(r['image'],flush=True)
    write_csv(out/'test_metrics.csv',rows)
    failures=[r for r in rows if r.get('status')!='ok' or float(r.get('iou',0))<.85]
    write_csv(out/'failure_cases.csv',failures,fields=list(dict.fromkeys(k for row in rows for k in row)))
    summary={'split':split,'test_count':len(data[split]),'label_status':'pilot_review_required' if any(x[0]['quality']!='approved' for x in data[split]) else 'approved','methods':{}}
    for method in methods:
        z=[r for r in rows if r['method']==method]
        summary['methods'][method]={
            'count':len(z),
            'ok':sum(r['status']=='ok' for r in z),
            'failed_or_low_iou':sum(r['status']!='ok' or r['iou']<.85 for r in z),
            'mean_iou':float(np.mean([r['iou'] for r in z])),
            'median_iou':float(np.median([r['iou'] for r in z])),
            'min_iou':float(min(r['iou'] for r in z)),
            'mean_dice':float(np.mean([r['dice'] for r in z])),
            'mean_precision':float(np.mean([r['precision'] for r in z])),
            'mean_recall':float(np.mean([r['recall'] for r in z])),
            'mean_boundary_f1':float(np.mean([r['boundary_f1'] for r in z])),
            'median_boundary_f1':float(np.median([r['boundary_f1'] for r in z])),
            'min_boundary_f1':float(min(r['boundary_f1'] for r in z)),
            'median_seconds':float(np.median([r['seconds'] for r in z])),
        }
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8');return summary
if __name__=='__main__':
    cv2.setNumThreads(2);p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--labels',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--weights',type=Path);p.add_argument('--allow-pilot',action='store_true');p.add_argument('--split',choices=['train','val','test'],default='test');a=p.parse_args();print(json.dumps(run(a.input,a.labels,a.out,a.weights,a.allow_pilot,a.split),indent=2,ensure_ascii=False))
