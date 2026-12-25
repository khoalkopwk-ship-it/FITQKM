"""All methods evaluated on identical held-out images; failed predictions score zero."""
import argparse,csv,json,time
from pathlib import Path
import cv2,numpy as np
from PIL import Image
from train_product import load_data
from product_dataset import metrics,write_csv
from processing import analyze_product,read_image
from product_seg import METHODS

def run(root,labels,out,weights=None,allow_pilot=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=False);data=load_data(root,labels,allow_pilot);rows=[];methods=list(METHODS)+(['unet'] if weights else [])
    for r,rgb,gt in data['test']:
        p=Path(root)/r['image'];rgba,_=read_image(p,'RGBA');h,w=rgba.shape[:2];t=cv2.resize(gt.astype('uint8'),(w,h),interpolation=cv2.INTER_NEAREST)>0
        for method in methods:
            start=time.perf_counter();row={'image':r['image'],'category':r['category'],'method':method,'quality':r['quality']};rows.append(row)
            try:
                z=analyze_product(p,method,weights=weights);pred=z.images['mask']>0;row.update(status='ok',actual_method=z.meta['method'],**metrics(pred,t))
                if method in ('auto','unet'):
                    target=out/'predictions'/method/Path(r['image']).with_suffix('.png');target.parent.mkdir(parents=True,exist_ok=True);Image.fromarray(pred.astype('uint8')*255).save(target)
            except Exception as e:row.update(status='failed',error=str(e),iou=0.,dice=0.,boundary_f1=0.)
            row['seconds']=round(time.perf_counter()-start,4)
        print(r['image'],flush=True)
    write_csv(out/'test_metrics.csv',rows);summary={'test_count':len(data['test']),'label_status':'pilot_review_required' if any(x[0]['quality']!='approved' for x in data['test']) else 'approved','methods':{}}
    for method in methods:
        z=[r for r in rows if r['method']==method];summary['methods'][method]={'count':len(z),'ok':sum(r['status']=='ok' for r in z),'mean_iou':float(np.mean([r['iou'] for r in z])),'min_iou':min(r['iou'] for r in z),'mean_dice':float(np.mean([r['dice'] for r in z])),'mean_boundary_f1':float(np.mean([r['boundary_f1'] for r in z])),'median_seconds':float(np.median([r['seconds'] for r in z]))}
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8');return summary
if __name__=='__main__':
    cv2.setNumThreads(2);p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--labels',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--weights',type=Path);p.add_argument('--allow-pilot',action='store_true');a=p.parse_args();print(json.dumps(run(a.input,a.labels,a.out,a.weights,a.allow_pilot),indent=2,ensure_ascii=False))
