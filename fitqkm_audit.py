"""Run inside D:/ThuAo. test uses YOLO polygons. web downloads candidate images only.
Run labeled against manually annotated files in audit_v5/labels with matching image stem:
{"group":"polo","sleeve":"short","points":[[x,y],...13],"polygon":[[x,y],...]}
Use original pixel coordinates after EXIF orientation. Only use confirmed frontal views.
"""
from pathlib import Path
import csv,json,io,argparse,hashlib,urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from datetime import datetime
root=Path(__file__).resolve().parent
folder=root/'audit_v5'
def write(name,rows):
    out=folder/(name+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.csv')
    with out.open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=sorted(set().union(*(x.keys() for x in rows))))
        writer.writeheader();writer.writerows(rows)
    print(out)
def get(r):
    p=folder/'images'/(r['id']+'.png')
    try:
        if not p.exists():
            with urllib.request.urlopen(r['url'],timeout=12) as resp:
                raw=resp.read(12000001)
            if len(raw)>12000000:raise ValueError('>12MB')
            with Image.open(io.BytesIO(raw)) as im:
                if max(im.size)>7000 or min(im.size)<100:raise ValueError(im.size)
                a=ImageOps.exif_transpose(im).convert('RGB')
                with p.open('xb') as f:a.save(f,'PNG')
        return dict(r,status='review',sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    except Exception as exc:return dict(r,status=str(exc))
def web():
    with (root/'fitqkm_sources.csv').open(encoding='utf-8-sig') as f:items=list(csv.DictReader(f))
    with ThreadPoolExecutor(4) as e:rows=list(e.map(get,items))
    write('sources',rows)
    print('Downloaded',sum(x['status']=='review' for x in rows),'of',len(rows),'Review poses before use.')
def poly(sz,paths):
    im=Image.new('L',sz)
    for p in paths:
        ImageDraw.Draw(im).polygon(list(map(tuple,np.rint(p).astype(int))),fill=255)
    return np.asarray(im)>0
def iou(a,b):return float((a&b).sum()/max(1,(a|b).sum()))
def run(mode):
    from upper_core import upper
    from mask_refine import refine_mask
    from garment_landmarks_v5 import detect,faces
    labeled=mode=='labeled'
    base=folder if labeled else root/'upper_data'
    source=base/'labels' if labeled else base/'images'/'test'
    paths=sorted(source.glob('*.json') if labeled else (p for p in source.glob('*') if p.suffix.lower() in ('.jpg','.png','.jpeg','.webp','.bmp')))
    if not paths:raise SystemExit(f'No inputs in {source}')
    upper.load()
    rows=[]
    for j,path in enumerate(paths):
        row=dict(file=path.name,passed=0,sha256=upper.sha,group=mode)
        rows.append(row)
        try:
            item=json.loads(path.read_text(encoding='utf8')) if labeled else {}
            if labeled:row['group']=item['group']
            im=ImageOps.exif_transpose(Image.open(base/'images'/(path.stem+'.png') if labeled else path)).convert('RGB')
            if labeled:gt=poly(im.size,[item['polygon']])
            else:
                lines=(base/'labels'/'test'/(path.stem+'.txt')).read_text().splitlines()
                gt=poly(im.size,[np.array(line.split()[1:],float).reshape(-1,2)*im.size for line in lines if line.strip() and line.split()[0]=='0'])
            if not gt.any():raise ValueError('No reference foreground')
            bgr=np.ascontiguousarray(np.asarray(im)[:,:,::-1])
            m,conf=upper.predict(bgr)
            refined,alpha=refine_mask(bgr,m)
            row.update(raw=iou(m,gt),refined=iou(refined,gt),confidence=conf)
            if not labeled:row['passed']=int(row['refined']>=.90)
            else:
                rgba=np.dstack([np.asarray(im),alpha])
                mask,p,k=detect(rgba)
                pts=np.array(item['points'],float)
                if pts.shape!=(13,2):raise ValueError('Need 13 reference points')
                hits=int((np.linalg.norm(p-pts,axis=1)<=.05*np.ptp(pts,axis=0).max()).sum())
                mesh=all(np.linalg.det([p[b]-p[a],p[c]-p[a]])>0 for a,b,c in faces)
                row.update(hits=hits,mesh=mesh,kind=k,final_iou=iou(mask,gt))
                row['passed']=int(row['final_iou']>=.90 and hits>=12 and mesh and k==item['sleeve'])
        except Exception as exc:row['error']=str(exc)
        if j%25==0:print(j+1,len(paths),flush=True)
    write(mode,rows)
    for g in sorted(set(r['group'] for r in rows))+[None]:
        sub=[r for r in rows if g is None or r['group']==g]
        print(g or 'ALL',len(sub),sum(r['passed'] for r in sub)/len(sub),'errors',sum('error' in r for r in sub))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('mode',choices=['test','web','labeled'])
    mode=a.parse_args().mode
    for x in ['images','labels']:(folder/x).mkdir(exist_ok=True,parents=True)
    if mode=='web':web()
    else:run(mode)
