"""FITQKM stage 04: independent TPS garment warp. Pixel coordinates, viewer left/right."""
from pathlib import Path
from collections import OrderedDict
import argparse, io, json, threading, uuid, time
import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage as ndi
from scipy.spatial.distance import cdist
from fastapi import FastAPI, File, Form, HTTPException
from fastapi.responses import FileResponse
from garment_landmarks_v5 import detect, png, outline, NAMES
from engine import faces

ROOT=Path(__file__).resolve().parent
app=FastAPI()
SESSIONS=OrderedDict()
LOCK=threading.RLock()
POSE=None

def image(raw):
    if not raw or len(raw)>32*1024*1024:raise ValueError('File trống hoặc vượt 32 MB.')
    with Image.open(io.BytesIO(raw)) as im:
        if min(im.size)<32 or im.width*im.height>24_000_000:raise ValueError('Kích thước ảnh không hợp lệ.')
        im=ImageOps.exif_transpose(im)
        im.thumbnail((1000,1000),Image.Resampling.LANCZOS)
        return np.array(im.convert('RGBA'))

def pts_ok(p,shape,mesh=True):
    p=np.asarray(p,dtype=float)
    if p.shape!=(13,2) or not np.isfinite(p).all():raise ValueError('Cần 13 mốc hợp lệ.')
    if np.any(p<0) or np.any(p>np.array(shape[::-1])-1):raise ValueError('Mốc nằm ngoài ảnh. Hãy giảm chiều dài hoặc chiều rộng, hoặc chỉnh mốc.')
    if mesh:
        bad=[list(f) for f in faces if np.linalg.det([p[f[1]]-p[f[0]],p[f[2]]-p[f[0]]])<=2]
        if bad:raise ValueError('Lưới bị gập tại các tam giác '+str(bad)+'. Chỉnh lại mốc.')
    return p

def pose_array(info,shape):
    if info.get('people')!=1:raise ValueError('Cần đúng một người mẫu.')
    pts=info['points']
    out=[]
    for side in ('right','left'): # anatomical right = viewer left, if frontal
        arm=[]
        for name in ('shoulder','elbow','wrist','hip'):
            p=pts[side+'_'+name]
            if not p['ok']:raise ValueError('Thiếu mốc Pose '+side+' '+name)
            arm.append([p['x']*shape[1]/info['width'],p['y']*shape[0]/info['height']])
        out.append(arm)
    a=np.asarray(out)
    # Sort by visible left/right, independent of mirrored EXIF/source.
    a=a[np.argsort(a[:,0,0])]
    if np.any(np.diff(a[:,:3,1],axis=1)<=0):raise ValueError('Tay không xuôi xuống. Dùng ảnh chính diện khác.')
    if a[0,2,0]>=a[1,2,0]:raise ValueError('Hai tay giao nhau.')
    return a

def predict_pose(rgb):
    global POSE
    import torch
    from ultralytics import YOLO
    from body_pose import analyze
    if POSE is None:
        path=ROOT/'yolo26n-pose.pt'
        if not path.is_file():raise ValueError('Thiếu yolo26n-pose.pt đã dùng tại bước Body Pose.')
        POSE=YOLO(str(path))
    r=POSE.predict(np.ascontiguousarray(rgb[:,:,::-1]),device=0 if torch.cuda.is_available() else 'cpu',imgsz=640,conf=.35,verbose=False)[0]
    return pose_array(analyze(r,rgb.shape[:2],.45),rgb.shape[:2])

def prepare_arrays(person,shirt,old,arms,kind='auto',mode='auto'):
    if not old.any() or old.all() or old.shape!=person.shape[:2]:raise ValueError('Mask áo cũ không hợp lệ.')
    cut=person.copy();cut[:,:,3]=old.astype('uint8')*255
    _,p,oldkind,_,_,onotes=detect(cut,mode=mode,details=True)
    m,s,newkind,_,_,notes=detect(shirt,mode=kind,details=True)
    a=shirt.copy()
    # Keep input alpha, restrict it to V5's garment support. RGB never warps independently.
    a[:,:,3]=np.where(m,a[:,:,3],0)
    return dict(person=person,shirt=a,old=old,arms=arms,p=p,s=s,kind=newkind,oldkind=oldkind,
                notes=onotes[oldkind]+notes[newkind])

def propose(s,p,arms,kind,width=1.,length=1.,sleeve=1.):
    s=np.asarray(s,float);p=np.asarray(p,float);arms=np.asarray(arms,float)
    span=np.linalg.norm(s[3]-s[12])
    pose_span=np.linalg.norm(arms[1,0]-arms[0,0])
    if span<5 or pose_span<5:raise ValueError('Không xác định được vai.')
    # Use anatomical shoulder span as scale. Preserve source collar/hem ratios.
    scale=pose_span*1.06/span
    neck=(s[0]+s[2])/2
    dst=(p[0]+p[2])/2
    t=(s-neck)*scale*np.array([width,length])+dst
    center=(arms[0,0]+arms[1,0])/2
    # Shift torso across the body rather than align to the old shirt silhouette.
    t[:,0]+=center[0]-(t[12,0]+t[3,0])/2
    for side,sh,outer,inner,pit in [(0,12,11,10,9),(1,3,4,5,6)]:
        sign=2*side-1
        shoulder,elbow,wrist,_=arms[side]
        vec=elbow-shoulder
        u=vec/max(np.linalg.norm(vec),1)
        v=np.array([u[1],-u[0]])*sign  # outward normal
        t[sh]=shoulder+np.array([sign*.025*pose_span,-.055*pose_span])
        source_center=(s[outer]+s[inner])/2
        source_length=np.linalg.norm(source_center-s[sh])*scale*sleeve
        if kind=='long':
            c=shoulder+(wrist-shoulder)*np.clip(sleeve,.72,1.06)
            u=(wrist-elbow)/max(np.linalg.norm(wrist-elbow),1)
            v=np.array([u[1],-u[0]])*sign
        else:
            c=shoulder+u*np.clip(source_length,.19*pose_span,.98*np.linalg.norm(vec))
        half=np.clip(np.linalg.norm(s[outer]-s[inner])*scale*width/2,.055*pose_span,.24*pose_span)
        # Place sleeve ends across the actual arm, not on the old cuff position.
        t[outer],t[inner]=c+v*half,c-v*half
        # Pull armpit inboard of the inner sleeve seam to maintain the triangle orientation.
        q=t[sh];r=t[inner]
        py=np.clip(t[pit,1],q[1]+.08*pose_span,max(q[1]+.09*pose_span,r[1]-.04*pose_span))
        x=q[0]+(r[0]-q[0])*(py-q[1])/max(r[1]-q[1],1)
        t[pit]=[min(t[pit,0],x-.025*pose_span) if sign>0 else max(t[pit,0],x+.025*pose_span),py]
        # Widen the lower body only as specified by product style.
    return t

def tps(src,dst,reg=1e-5):
    src=np.asarray(src,float);dst=np.asarray(dst,float)
    origin=src.mean(0);scale=max(np.ptp(src,axis=0))
    if scale<=0:raise ValueError('Mốc trùng nhau.')
    q=(src-origin)/scale
    def kern(r):
        return r*r*np.log(np.maximum(r,1e-12))
    k=kern(cdist(q,q))
    p=np.column_stack((np.ones(len(q)),q))
    L=np.block([[k+reg*np.eye(len(q)),p],[p.T,np.zeros((3,3))]])
    try:w=np.linalg.solve(L,np.vstack((dst,np.zeros((3,2)))))
    except np.linalg.LinAlgError:raise ValueError('TPS không giải được. Kiểm tra mốc trùng.')
    def f(x):
        x=(np.asarray(x)-origin)/scale
        return kern(cdist(x,q))@w[:len(q)]+np.column_stack((np.ones(len(x)),x))@w[len(q):]
    return f

def warp_tps(shirt,s,t,shape):
    h,w=shape
    s=pts_ok(s,shirt.shape[:2]);t=pts_ok(t,shape)
    # Select a sufficiently stable TPS using sparse diagnostics of alternate
    # control layouts, then evaluate the final dense mapping and report defects.
    edges=sorted({tuple(sorted((i,j))) for f in faces for i,j in zip(f,(*f[1:],f[0]))})
    extra=np.array(edges)
    variants=[('midpoint',[.5],False),('thirds',[.33,.67],False),('thirds_centers',[.33,.67],True),('midpoint_centers',[.5],True)]
    yy,xx=np.mgrid[0:h:5,0:w:5]
    q0=np.column_stack((xx.ravel(),yy.ravel()))
    choices=[]
    for name,weights,centers in variants:
        def aug(p):
            pieces=[p]+[r*p[extra[:,0]]+(1-r)*p[extra[:,1]] for r in weights]
            if centers:pieces.append(p[np.asarray(faces)].mean(1))
            return np.vstack(pieces)
        try:
            ss,tt=aug(s),aug(t)
            f,g=tps(ss,tt),tps(tt,ss)
            z=g(q0)
            valid=ndi.map_coordinates(shirt[:,:,3],[z[:,1],z[:,0]],order=0,mode='constant',cval=0)>128
            if not valid.any():continue
            qq=q0[valid];zz=z[valid]
            dx=g(qq+[1,0])-zz;dy=g(qq+[0,1])-zz
            fold0=np.mean(dx[:,0]*dy[:,1]-dx[:,1]*dy[:,0]<=0)
            bad0=np.mean(np.linalg.norm(f(zz)-qq,axis=1)>max(4,.07*np.ptp(t,axis=0).max()))
            # Favor low distortion; don't count uncovered original-shirt area
            # as an error because sleeve lengths can intentionally differ.
            choices.append((2*fold0+bad0, name,f,g))
        except (ValueError,np.linalg.LinAlgError):continue
    if not choices:raise ValueError('Không tìm được TPS hợp lệ.')
    _,layout,forward,inverse=min(choices,key=lambda u:u[0])
    contour=outline(shirt[:,:,3]>=128)
    edge=forward(contour)
    if not np.isfinite(edge).all():raise ValueError('TPS không ổn định.')
    # Evaluate inverse mapping on the whole frame; filter branches that do not
    # return to the same destination under the independently fitted forward TPS.
    rgba=shirt.astype('float32')/255
    a=rgba[:,:,3]
    premul=np.dstack((rgba[:,:,:3]*a[...,None],a))
    out=np.zeros((h,w,4),np.float32)
    total=fold=bad=0
    # Inverse TPS can map background back into the garment. Use round-trip
    # tolerance for diagnostics only, and reject seriously folded mappings.
    span=np.ptp(t,axis=0).max()
    for y in range(0,h,40):
        yy,xx=np.mgrid[y:min(y+40,h),:w]
        q=np.column_stack((xx.ravel(),yy.ravel()))
        z=inverse(q)
        vals=np.stack([ndi.map_coordinates(premul[:,:,c],[z[:,1],z[:,0]],order=1,mode='constant',cval=0,prefilter=False) for c in range(4)],1)
        active=vals[:,3]>.25
        if active.any():
            zz=z[active];qq=q[active]
            delta=np.linalg.norm(forward(zz)-qq,axis=1)
            dx=inverse(qq+[1,0])-zz;dy=inverse(qq+[0,1])-zz
            jac=dx[:,0]*dy[:,1]-dx[:,1]*dy[:,0]
            total+=len(qq);fold+=int((jac<=0).sum());bad+=int((delta>max(4,.07*span)).sum())
        out[y:y+len(yy)]=vals.reshape(*yy.shape,4)
    if not total:raise ValueError('TPS không tạo được áo.')
    metrics=dict(layout=layout,fold_percent=round(100*fold/total,2),roundtrip_percent=round(100*bad/total,2),
                 control_error_px=round(float(np.max(np.linalg.norm(inverse(t)-s,axis=1))),3),
                 outline_outside=bool(np.any(edge<0) or np.any(edge>np.array([w-1,h-1]))))
    out[:,:,:3]/=np.maximum(out[:,:,3:],1e-6)
    return np.rint(np.clip(out,0,1)*255).astype('uint8'),metrics

def outputs(person,old,warped,metrics):
    a=warped[:,:,3].astype(float)/255
    new=a>=.5
    gap=old&~new
    extra=new&~old
    overlap=new&old
    rgb=person[:,:,:3]
    preview=np.rint(rgb*(1-a[...,None])+warped[:,:,:3]*a[...,None]).astype('uint8')
    diff=(rgb*.38+255*.62).astype('uint8')
    diff[overlap]=[47,154,110];diff[gap]=[241,118,55];diff[extra]=[54,139,222]
    return dict(images={k:png(v) for k,v in dict(warped=warped,new=new.astype('uint8')*255,gap=gap.astype('uint8')*255,extra=extra.astype('uint8')*255,overlap=overlap.astype('uint8')*255,difference=diff,preview=preview).items()},
                metrics=dict(metrics,old_pixels=int(old.sum()),new_pixels=int(new.sum()),gap_pixels=int(gap.sum()),extra_pixels=int(extra.sum()),overlap_pixels=int(overlap.sum())),
                review=metrics['fold_percent']>.5 or metrics['roundtrip_percent']>5 or metrics['outline_outside'])

@app.get('/')
def home():return FileResponse(ROOT/'warp_studio.html',headers={'Cache-Control':'no-store'})

@app.post('/prepare')
def prepare(person:bytes=File(),shirt:bytes=File(),radius:int=Form(0,ge=0,le=3),kind:str=Form('auto'),old_kind:str=Form('auto')):
    try:
        if kind not in ('auto','short','long') or old_kind not in ('auto','short','long'):raise ValueError('Kiểu tay không hợp lệ.')
        a,b=image(person),image(shirt)
        from upper_core import upper
        from mask_refine import refine_mask
        with LOCK:
            bgr=np.ascontiguousarray(a[:,:,:3][:,:,::-1])
            raw,score=upper.predict(bgr)
            refined,alpha=refine_mask(bgr,raw,radius=radius or None)
            arms=predict_pose(a[:,:,:3])
            d=prepare_arrays(a,b,refined,arms,kind,old_kind)
            d['alpha']=alpha
            token=uuid.uuid4().hex
            SESSIONS[token]=d
            while len(SESSIONS)>3:SESSIONS.popitem(last=False)
        t=propose(d['s'],d['p'],arms,d['kind'])
        return dict(token=token,person=png(a),shirt=png(d['shirt']),old=png(refined.astype('uint8')*255),alpha=png(alpha),
                    source=d['s'].tolist(),target=t.tolist(),old_points=d['p'].tolist(),arms=arms.tolist(),kind=d['kind'],old_kind=d['oldkind'],notes=d['notes'],
                    sha=upper.sha,confidence=float(score),names=NAMES)
    except Exception as e:raise HTTPException(422,str(e)) from e

def session(token):
    if token not in SESSIONS:raise ValueError('Phiên đã hết hạn, hãy phân tích ảnh lại.')
    return SESSIONS[token]

@app.post('/target')
def target(d:dict):
    try:
        with LOCK:
            q=session(d['token'])
            s=pts_ok(d['source'],q['shirt'].shape[:2],False)
            factors=[float(d[k]) for k in ('width','length','sleeve')]
            if any(not np.isfinite(f) or not .65<=f<=1.35 for f in factors):raise ValueError('Tỷ lệ không hợp lệ.')
            return {'target':propose(s,q['p'],q['arms'],q['kind'],*factors).tolist()}
    except Exception as e:raise HTTPException(422,str(e)) from e

@app.post('/warp')
def warp(d:dict):
    try:
        with LOCK:
            q=session(d['token'])
            a,m=warp_tps(q['shirt'],d['source'],d['target'],q['old'].shape)
            return outputs(q['person'],q['old'],a,m)
    except Exception as e:raise HTTPException(422,str(e)) from e

if __name__=='__main__':
    import uvicorn
    ap=argparse.ArgumentParser();ap.add_argument('--port',type=int,default=8018)
    uvicorn.run(app,host='127.0.0.1',port=ap.parse_args().port)
