"""FITQKM benchmark. Run python bench.py --model 5 --seed 82 --count 40."""
from PIL import Image,ImageDraw
import numpy as np, csv, argparse,importlib,json
from pathlib import Path
groups=['short','long','oversize','polo','long_polo','tucked','vneck','sweater']
def fixture(group,rng,idx):
    u=rng.uniform
    long=group in ('long','long_polo','tucked','sweater')
    over=group=='oversize'
    pole='polo' in group or group=='tucked'
    neck=u(21,32);drop=u(21,34) if pole or group=='vneck' else u(9,19)
    shoulder=u(58,78);torso=u(48,65) if not over else u(64,77)
    hem=u(126,152) if group=='tucked' else u(191,215)
    def half(s):
        a=torso+u(-3,3)
        cuff=u(182,221) if long else u(91,116) if over else u(70,95)
        side=a+u(10,23) if long else a+u(5,16)
        width=u(18,30) if long else u(25,40)
        return [[s*neck,u(-2,2)],[s*(shoulder+u(-4,4)),u(12,25)],[s*(side+width),cuff-u(0,6) if long else cuff-u(5,16)],[s*side,cuff],[s*a,u(54,73) if long else cuff-u(14,31)],[s*(torso+u(-4,5)),hem+u(-5,5)]]
    l,r=half(-1),half(1)
    pts=np.array([l[0],[0,drop],*r,*l[:0:-1]],float)
    pts[:,0]+=145
    pts[:,1]+=19+(pts[:,0]-145)*u(-.055,.055)
    pts=np.rint(pts).astype(int)
    im=Image.new('L',(290,260));draw=ImageDraw.Draw(im)
    draw.polygon(list(map(tuple,pts)),fill=255)
    gt=np.asarray(im)>0
    rgb=np.full((*gt.shape,4),0,np.uint8)
    color=rng.integers(15,243,3)
    rgb[gt,:3]=color
    rgb[:,:,3]=gt*255
    if idx%4==1:rgb[~gt,:]=[249,249,249,255]
    if idx%4==2:rgb[rng.integers(0,260,120),rng.integers(0,290,120),3]=255
    if idx%4==3:
        for y in range(38,210,19):rgb[y:y+4,80:208,:3]=240
    return rgb,gt,pts,'long' if long else 'short'

def score(mod,a,m,p,k):
    try:
        q,v,s=mod.detect(a)
        iou=(q&m).sum()/(q|m).sum()
        dist=np.linalg.norm(v-p,axis=1)/np.ptp(p,axis=0).max()
        hits=int((dist<=.05).sum())
        mesh=all(np.linalg.det([v[j]-v[i],v[l]-v[i]])>0 for i,j,l in mod.faces)
        return dict(iou=round(iou,5),hits=hits,kind=int(k==s),mesh=int(mesh),passed=int(hits>=12 and mesh and s==k and iou>=.9),errors=' '.join(map(str,np.where(dist>.05)[0])))
    except Exception as e:
        return dict(iou=0,hits=0,kind=0,mesh=0,passed=0,errors=str(e))
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--seed',type=int,default=82)
    ap.add_argument('--model',choices=['4','5'],default='5')
    ap.add_argument('--count',type=int,default=40)
    opt=ap.parse_args()
    mod=importlib.import_module('garment_landmarks_v'+opt.model)
    rng=np.random.default_rng(opt.seed)
    rows=[]
    for group in groups:
        for i in range(opt.count):
            rows.append(dict(group=group,id=i,**score(mod,*fixture(group,rng,i))))
        part=rows[-opt.count:]
        print(group,*(round(np.mean([row[f] for row in part])/(13 if f=='hits' else 1),3) for f in ('iou','hits','kind','mesh','passed')),flush=True)
    with open(f'fixture_v{opt.model}_{opt.seed}_{opt.count}.csv','w',newline='',encoding='utf8') as stream:
        w=csv.DictWriter(stream,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
