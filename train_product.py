"""Train dedicated Product U-Net from explicit train/val/test CSV. Test is never used for updates or threshold selection."""
from pathlib import Path
import argparse,csv,hashlib,json,random,time
import cv2,numpy as np,torch
from PIL import Image,ImageOps
from torch.nn import functional as F
from product_model import ProductUNet,letterbox,tensor,choose_device,SIZE
from product_dataset import metrics,dhash

def load_data(root,labels,allow_pilot=False):
    root=Path(root).resolve();labels=Path(labels).resolve();data={s:[] for s in ('train','val','test')}; groups={}; hashes=set(); seen_masks=set(); perceptual=[]
    with labels.open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            if r['quality']!='approved' and not allow_pilot:continue
            if r['quality'] not in ('approved','pilot_polygon_review_required'):continue
            split=r['split'];group=r['group'].strip();
            if split not in data or not group:raise ValueError('Cần split và group hợp lệ.')
            if group in groups and groups[group]!=split:raise ValueError('Group xuất hiện ở nhiều tập.')
            groups[group]=split;p=(root/r['image']).resolve();m=(labels.parent/r['mask']).resolve()
            if root not in p.parents or labels.parent not in m.parents:raise ValueError('Đường dẫn dữ liệu không hợp lệ.')
            sha=hashlib.sha256(p.read_bytes()).hexdigest();mh=hashlib.sha256(m.read_bytes()).hexdigest()
            if sha!=r['sha256'] or mh!=r['mask_sha256']:raise ValueError('Hash ảnh/mask không khớp: '+str(p))
            if sha in hashes or mh in seen_masks:raise ValueError('Ảnh hoặc mask trùng nhau: '+str(p))
            h=dhash(p)
            if any(other!=split and (h^old).bit_count()<=4 for old,other in perceptual):raise ValueError("Ảnh gần trùng giữa các split: "+str(p))
            perceptual.append((h,split));hashes.add(sha);seen_masks.add(mh)
            with Image.open(p) as im:rgb=np.asarray(ImageOps.exif_transpose(im).convert('RGB')).copy()
            with Image.open(m) as im:gt=np.asarray(im.convert('L')).copy()
            if gt.shape!=rgb.shape[:2] or not np.isin(gt,[0,255]).all() or not .005<(gt>0).mean()<.97:raise ValueError('Mask sai kích thước/giá trị: '+str(m))
            data[split].append((r,rgb,gt>0))
    if any(not x for x in data.values()):raise ValueError('Cần nhãn hợp lệ cho train, val, test; pilot phải bật --allow-pilot.')
    return data

def augment(img,mask,rng):
    x=img.copy();y=mask.copy();h,w=y.shape
    if rng.random()<.5:x=x[:,::-1].copy();y=y[:,::-1].copy()
    if rng.random()<.35:
        # Preserve garment shape while varying studio background. Training only.
        bg=np.full_like(x,rng.integers(195,256));x=np.where(y[:,:,None]>0,x,bg)
    a=cv2.getRotationMatrix2D((w/2,h/2),float(rng.uniform(-6,6)),float(rng.uniform(.84,1.12)));a[:,2]+=rng.uniform(-7,7,2)
    border=tuple(int(k) for k in np.median(np.concatenate([x[0],x[-1],x[:,0],x[:,-1]]),axis=0));x=cv2.warpAffine(x,a,(w,h),borderValue=border);y=cv2.warpAffine(y,a,(w,h),flags=cv2.INTER_NEAREST,borderValue=0)
    x=np.clip(x.astype(np.float32)*rng.uniform(.85,1.15)+rng.uniform(-12,12),0,255).astype(np.uint8)
    return x,y

def loss_fn(logits,y):
    p=logits.sigmoid();dice=(2*(p*y).sum((1,2,3))+1)/(p.sum((1,2,3))+y.sum((1,2,3))+1)
    return F.binary_cross_entropy_with_logits(logits,y)+1-dice.mean()

def evaluate(model,items,device,threshold=.5):
    model.eval();values=[]
    with torch.inference_mode():
        for r,x,t in items:
            z,_,(ox,oy,w,h)=letterbox(x);p=model(tensor(z)[None].to(device)).sigmoid()[0,0].cpu().numpy();p=cv2.resize(p[oy:oy+h,ox:ox+w],(x.shape[1],x.shape[0]),interpolation=cv2.INTER_LINEAR)
            values.append(metrics(p>=threshold,t)['iou'])
    return float(np.mean(values))

def train(root,labels,out,epochs=35,device='auto',allow_pilot=False,seed=17,patience=12):
    if epochs<1 or patience<1:raise ValueError("epochs và patience phải >= 1")
    out=Path(out);out.mkdir(parents=True,exist_ok=False);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(min(4,torch.get_num_threads()));cv2.setNumThreads(2)
    data=load_data(root,labels,allow_pilot);device=choose_device(device);model=ProductUNet().to(device);opt=torch.optim.AdamW(model.parameters(),lr=.001);rng=np.random.default_rng(seed)
    prepared=[letterbox(x,t)[:2] for _,x,t in data['train']];history=[];best=-1.;best_epoch=0;start=time.perf_counter()
    print('device',device,'counts',{k:len(v) for k,v in data.items()},flush=True)
    for epoch in range(epochs):
        model.train();losses=[]
        for i in range(max(6,2*len(prepared)//4)):
            samples=[augment(*prepared[j],rng) for j in rng.integers(0,len(prepared),4)];x=torch.stack([tensor(a) for a,b in samples]).to(device);y=torch.from_numpy(np.stack([b for a,b in samples])[:,None]).float().to(device);opt.zero_grad(set_to_none=True);loss=loss_fn(model(x),y);loss.backward();opt.step();losses.append(float(loss.detach()))
        val=evaluate(model,data['val'],device);history.append({'epoch':epoch+1,'loss':float(np.mean(losses)),'val_iou':val})
        if val>best:
            best=val;best_epoch=epoch+1;torch.save({'architecture':'FITQKM-ProductUNet-1','state_dict':model.state_dict(),'size':SIZE,'threshold':.5,'status':'pilot_not_approved' if any(r['quality']!='approved' for items in data.values() for r,_,_ in items) else 'trained_pending_test','seed':seed,'best_epoch':epoch+1},out/'best.pt')
        print(epoch+1,round(float(np.mean(losses)),4),round(val,4),flush=True)
        with (out/'history.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(history[0]));w.writeheader();w.writerows(history)
        if epoch+1-best_epoch>=patience:print("Early stop: validation plateau",flush=True);break
    (out/'train_summary.json').write_text(json.dumps({'counts':{k:len(v) for k,v in data.items()},'best_val_iou':best,'best_epoch':best_epoch,'epochs_completed':len(history),'seconds':time.perf_counter()-start,'device':device,'labels_sha256':hashlib.sha256(Path(labels).read_bytes()).hexdigest()},indent=2));return out/'best.pt'
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',required=True,type=Path);p.add_argument('--labels',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--epochs',default=35,type=int);p.add_argument('--patience',default=12,type=int);p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');p.add_argument('--allow-pilot',action='store_true');a=p.parse_args();train(a.input,a.labels,a.out,a.epochs,a.device,a.allow_pilot,patience=a.patience)
