"""Run next to ThuAo's original app.py. Never overwrite a user's checkpoint."""
from pathlib import Path
from collections import Counter
import csv,hashlib,argparse,shutil
root=Path(__file__).resolve().parent
ds=root/'upper_data'

def verify():
    counts=Counter()
    seen=set()
    with (ds/'manifest.csv').open(encoding='utf8') as fp:
        for r in csv.DictReader(fp):
            sub=r['split']
            counts[sub]+=1
            for folder,ext,key in [('images','.jpg','sha256_jpg'),('labels','.txt','sha256_label')]:
                p=ds/folder/sub/(r['id']+ext)
                if hashlib.sha256(p.read_bytes()).hexdigest()!=r[key]:raise ValueError('File changed: '+str(p))
            if r['sha256_jpg'] in seen:raise ValueError('Duplicate image')
            seen.add(r['sha256_jpg'])
    if counts!={'train':5600,'val':700,'test':700}:raise ValueError(str(counts))
    for sub,n in counts.items():
        for folder in ['images','labels']:
            if len(list((ds/folder/sub).glob('*')))!=n:raise ValueError('Unexpected files in '+sub)
    print('OK',dict(counts))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--train',action='store_true')
    parser.add_argument('--size',type=int,default=512)
    parser.add_argument('--epochs',type=int,default=45)
    parser.add_argument('--batch',type=int,default=1)
    parser.add_argument('--test',type=Path)
    args=parser.parse_args()
    verify()
    if not args.train and not args.test:return
    import torch
    from ultralytics import YOLO
    if not torch.cuda.is_available():raise SystemExit('Please install CUDA-enabled PyTorch.')
    opts=dict(data=str(ds/'data.yaml'),device=0,imgsz=args.size,batch=args.batch,workers=0,project=str(root/'upper_runs'))
    if args.test:
        YOLO(str(args.test)).val(split='test',name='test_upper',**opts)
        return
    net=YOLO(str(root/'upper_pilot.pt'))
    net.train(**opts,name='train_upper',epochs=args.epochs,cache=False,amp=True,
              freeze=0,mosaic=0.,mixup=0.,fliplr=0.,scale=.08,translate=.03,degrees=3.,
              patience=10,seed=37)
    best=Path(net.trainer.best)
    print('Best checkpoint:',best)
    dest=root/'best.pt'
    if not dest.exists():
        with dest.open('xb') as out,best.open('rb') as src:shutil.copyfileobj(src,out)
        print('Installed:',dest)
    else:print('Existing best.pt was preserved. Use the new checkpoint path printed above.')
if __name__=='__main__':main()
