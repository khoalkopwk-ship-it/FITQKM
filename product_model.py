"""FITQKM dedicated binary product U-Net; CPU/CUDA, no network or person weights."""
from pathlib import Path
from functools import lru_cache
import numpy as np
import cv2
import torch
from torch import nn
from torch.nn import functional as F

_ROOT=Path(__file__).resolve().parent
_CANDIDATE_WEIGHTS=(
    _ROOT/'product_runs'/'exp_2c8_resnet18_384_boundary'/'best.pt',
    _ROOT/'product_runs'/'pilot_approved'/'best.pt',
    _ROOT/'product_runs'/'best.pt',
)
DEFAULT_WEIGHTS=next((p for p in _CANDIDATE_WEIGHTS if p.is_file()), _CANDIDATE_WEIGHTS[-1])
SIZE=192
class Block(nn.Sequential):
    def __init__(self,a,b):super().__init__(nn.Conv2d(a,b,3,padding=1),nn.GroupNorm(4,b),nn.ReLU(inplace=True),nn.Conv2d(b,b,3,padding=1),nn.GroupNorm(4,b),nn.ReLU(inplace=True))
class ProductUNet(nn.Module):
    def __init__(self,base=12):
        super().__init__()
        self.base=base
        c1,c2,c3,c4=base,base*2,base*4,base*8
        self.e1=Block(3,c1);self.e2=Block(c1,c2);self.e3=Block(c2,c3);self.mid=Block(c3,c4)
        self.d3=Block(c4+c3,c3);self.d2=Block(c3+c2,c2);self.d1=Block(c2+c1,c1);self.out=nn.Conv2d(c1,1,1)
    def forward(self,x):
        a=self.e1(x);b=self.e2(F.max_pool2d(a,2));c=self.e3(F.max_pool2d(b,2));d=self.mid(F.max_pool2d(c,2))
        up=lambda x,y:F.interpolate(x,size=y.shape[-2:],mode='bilinear',align_corners=False)
        d=self.d3(torch.cat([up(d,c),c],1));d=self.d2(torch.cat([up(d,b),b],1));d=self.d1(torch.cat([up(d,a),a],1));return self.out(d)

class PretrainedEncoderUNet(nn.Module):
    """U-Net with torchvision ResNet18 encoder for Stage 2C.8 comparison (offline once cached)."""
    def __init__(self,pretrained=False):
        super().__init__()
        from torchvision.models import resnet18, ResNet18_Weights
        enc=resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.stem=nn.Sequential(enc.conv1,enc.bn1,enc.relu)
        self.pool=enc.maxpool
        self.layer1=enc.layer1 # 64
        self.layer2=enc.layer2 # 128
        self.layer3=enc.layer3 # 256
        self.layer4=enc.layer4 # 512
        self.d4=Block(512+256,192)
        self.d3=Block(192+128,96)
        self.d2=Block(96+64,48)
        self.d1=Block(48+64,32)
        self.d0=Block(32+3,16)
        self.out=nn.Conv2d(16,1,1)
        self.register_buffer('mean',torch.tensor([0.485,0.456,0.406]).view(1,3,1,1))
        self.register_buffer('std',torch.tensor([0.229,0.224,0.225]).view(1,3,1,1))
    def forward(self,x):
        xn=(x-self.mean)/self.std
        s0=self.stem(xn)
        s1=self.layer1(self.pool(s0))
        s2=self.layer2(s1)
        s3=self.layer3(s2)
        s4=self.layer4(s3)
        up=lambda a,b:F.interpolate(a,size=b.shape[-2:],mode='bilinear',align_corners=False)
        u=self.d4(torch.cat([up(s4,s3),s3],1))
        u=self.d3(torch.cat([up(u,s2),s2],1))
        u=self.d2(torch.cat([up(u,s1),s1],1))
        u=self.d1(torch.cat([up(u,s0),s0],1))
        u=self.d0(torch.cat([up(u,x),x],1))
        return self.out(u)

def build_model(architecture='FITQKM-ProductUNet-1',base=12,pretrained=False):
    if architecture=='FITQKM-ProductUNet-1':return ProductUNet(base=int(base))
    if architecture=='FITQKM-ProductUNet-ResNet18':return PretrainedEncoderUNet(pretrained=pretrained)
    raise ValueError(f'Kiến trúc không hỗ trợ: {architecture}')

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

@lru_cache(maxsize=4)
def load_model(path,device):
    checkpoint=torch.load(path,map_location=device,weights_only=True)
    arch=checkpoint.get('architecture')
    if arch not in ('FITQKM-ProductUNet-1','FITQKM-ProductUNet-ResNet18'):
        raise ValueError('Không đúng checkpoint ProductUNet; không dùng checkpoint YOLO.')
    model=build_model(arch,base=checkpoint.get('base_channels',12),pretrained=False).to(device)
    model.load_state_dict(checkpoint['state_dict']);model.eval();return model,checkpoint

def predict_product(rgb,weights=None,device='auto'):
    path=Path(weights or DEFAULT_WEIGHTS).resolve()
    if not path.is_file(): raise FileNotFoundError(f'Chưa có checkpoint Product U-Net: {path}. Chạy train_product.py hoặc chọn thuật toán truyền thống.')
    device=choose_device(device)
    if device=='cpu':torch.set_num_threads(min(4,torch.get_num_threads()))
    model,ck=load_model(str(path),device);img,_,(x,y,w,h)=letterbox(rgb,size=int(ck['size']))
    with torch.inference_mode():p=model(tensor(img)[None].to(device)).sigmoid()[0,0].cpu().numpy()
    p=cv2.resize(p[y:y+h,x:x+w],(rgb.shape[1],rgb.shape[0]),interpolation=cv2.INTER_LINEAR)
    threshold=float(ck.get('threshold',.5));m=p>=threshold
    return m,p,{'device':device,'checkpoint':str(path),'architecture':ck.get('architecture'),'input_size':int(ck['size']),'threshold':threshold,'model_status':ck.get('status','unverified')}
