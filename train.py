"""CSV columns: image,label,person,sku,split. Use unique image stems."""
import csv,argparse,math,hashlib,shutil,json
from pathlib import Path
from PIL import Image

def prepare(manifest,dest):
    groups={}
    counts=dict(train=0,val=0,test=0)
    rows=[]
    seen=set()
    with manifest.open(encoding='utf-8-sig',newline='') as f:
        for line,r in enumerate(csv.DictReader(f),2):
            split=r['split'].strip()
            if split not in counts or not r['sku'].strip(): raise ValueError(f'Dòng {line}: split hoặc sku')
            for key in ('person','sku'):
                v=r[key].strip().casefold()
                if v and groups.setdefault((key,v),split)!=split:
                    raise ValueError(f'Trùng {key} giữa các tập ở dòng {line}')
            im,lab=[manifest.parent/r[k] for k in ('image','label')]
            with Image.open(im) as pic: pic.verify()
            digest=hashlib.sha256(im.read_bytes()).digest()
            if digest in seen: raise ValueError(f'Ảnh lặp ở dòng {line}')
            seen.add(digest)
            tok=lab.read_text().strip().splitlines()
            if len(tok)!=1: raise ValueError(f'Cần một polygon ở dòng {line}')
            c,*xy=tok[0].split()
            if c!='0' or len(xy)<6 or len(xy)%2 or not all(0<=float(v)<=1 for v in xy):
                raise ValueError(f'Nhãn sai ở dòng {line}')
            rows.append((im,lab,split))
            counts[split]+=1
    if len(rows)>7000 or min(counts.values())<1: raise ValueError(counts)
    dest.mkdir(parents=True,exist_ok=False)
    for i,(im,lab,split) in enumerate(rows):
        for kind,file in [('images',im),('labels',lab)]:
            folder=dest/kind/split
            folder.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(file,folder/(str(i)+(im.suffix.lower() if kind=='images' else '.txt')))
    config=dict(path=dest.resolve().as_posix(),names=['upper'],**{k:'images/'+k for k in counts})
    (dest/'data.yaml').write_text(json.dumps(config),encoding='utf8')
    print(counts)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--prepare',type=Path)
    ap.add_argument('--data',type=Path,default=Path('dataset'))
    ap.add_argument('--batch',type=int,default=1)
    ap.add_argument('--size',type=int,default=512)
    ap.add_argument('--epochs',type=int,default=45)
    ap.add_argument('--test',type=Path)
    args=ap.parse_args()
    if args.prepare: prepare(args.prepare,args.data)
    else:
        from ultralytics import YOLO
        cfg=str((args.data/'data.yaml').resolve())
        kw=dict(data=cfg,imgsz=args.size,batch=args.batch,workers=0,device=0)
        if args.test: YOLO(str(args.test)).val(split='test',**kw)
        else:
            model=YOLO('yolo26s-seg.pt')
            model.train(**kw,epochs=args.epochs,amp=True,cache=False,mosaic=0.,mixup=0.,
                        degrees=3.,scale=.10,translate=.04,fliplr=0.,patience=10,seed=37)
            print('Checkpoint:',model.trainer.best)
