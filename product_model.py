"""FITQKM dedicated binary product U-Net; CPU/CUDA, no network or person weights."""
from pathlib import Path
from functools import lru_cache
import numpy as np
import cv2
import torch
from torch import nn
from torch.nn import functional as F

DEFAULT_WEIGHTS=Path(__file__).resolve().parent/'product_runs'/'best.pt'
SIZE=192
class Block(nn.Sequential):
    def __init__(self,a,b):super().__init__(nn.Conv2d(a,b,3,padding=1),nn.GroupNorm(4,b),nn.ReLU(inplace=True),nn.Conv2d(b,b,3,padding=1),nn.GroupNorm(4,b),nn.ReLU(inplace=True))
class ProductUNet(nn.Module):
    def __init__(self):
        super().__init__();self.e1=Block(3,12);self.e2=Block(12,24);self.e3=Block(24,48);self.mid=Block(48,96);self.d3=Block(96+48,48);self.d2=Block(48+24,24);self.d1=Block(24+12,12);self.out=nn.Conv2d(12,1,1)
    def forward(self,x):
        a=self.e1(x);b=self.e2(F.max_pool2d(a,2));c=self.e3(F.max_pool2d(b,2));d=self.mid(F.max_pool2d(c,2))
        up=lambda x,y:F.interpolate(x,size=y.shape[-2:],mode='bilinear',align_corners=False)
        d=self.d3(torch.cat([up(d,c),c],1));d=self.d2(torch.cat([up(d,b),b],1));d=self.d1(torch.cat([up(d,a),a],1));return self.out(d)

def letterbox(rgb,mask=None,size=SIZE):
    h,w=rgb.shape[:2];scale=min(size/w,size/h);nw,nh=max(1,round(w*scale)),max(1,round(h*scale));x,y=(size-nw)//2,(size-nh)//2
    edges=np.concatenate([rgb[0],rgb[-1],rgb[:,0],rgb[:,-1]]);bg=np.median(edges,axis=0).astype(np.uint8)
    out=np.empty((size,size,3),np.uint8);out[:]=bg;out[y:y+nh,x:x+nw]=cv2.resize(rgb,(nw,nh),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
    m=None
    if mask is not None:
        m=np.zeros((size,size),np.uint8);m[y:y+nh,x:x+nw]=cv2.resize(mask.astype(np.uint8),(nw,nh),interpolation=cv2.INTER_NEAREST)
    return out,m,(x,y,nw,nh)

def tensor(rgb):return torch.from_numpy(np.ascontiguousarray(rgb.transpose(2,0,1))).float()/255.

def choose_device(device='auto'):
    if device=='auto':return 'cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA không khả dụng.')
    return device

@lru_cache(maxsize=2)
def load_model(path,device):
    checkpoint=torch.load(path,map_location=device,weights_only=True)
    if checkpoint.get('architecture')!='FITQKM-ProductUNet-1':raise ValueError('Không đúng checkpoint ProductUNet; không dùng checkpoint YOLO.')
    model=ProductUNet().to(device);model.load_state_dict(checkpoint['state_dict']);model.eval();return model,checkpoint

def predict_product(rgb,weights=None,device='auto'):
    path=Path(weights or DEFAULT_WEIGHTS).resolve()
    if not path.is_file(): raise FileNotFoundError(f'Chưa có checkpoint Product U-Net: {path}. Chạy train_product.py hoặc chọn thuật toán truyền thống.')
    device=choose_device(device)
    if device=='cpu':torch.set_num_threads(min(4,torch.get_num_threads()))
    model,ck=load_model(str(path),device);img,_,(x,y,w,h)=letterbox(rgb,size=int(ck['size']))
    with torch.inference_mode():p=model(tensor(img)[None].to(device)).sigmoid()[0,0].cpu().numpy()
    p=cv2.resize(p[y:y+h,x:x+w],(rgb.shape[1],rgb.shape[0]),interpolation=cv2.INTER_LINEAR)
    threshold=float(ck.get('threshold',.5));m=p>=threshold
    return m,p,{'device':device,'checkpoint':str(path),'threshold':threshold,'model_status':ck.get('status','unverified')}
