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

def collar(a,p,style):
    """Locate the front opening using the silhouette or a coherent internal seam."""
    p=p.astype(float).copy()
    l,r=p[[0,2]]
    w=r[0]-l[0]
    if w<10: return p,['Cổ quá nhỏ, kéo lại điểm 0, 1, 2.']
    mask=a[:,:,3]>=128
    xs=np.arange(round(l[0]),round(r[0])+1)
    u=(xs-l[0])/w
    base=l[1]+u*(r[1]-l[1])
    top=ndi.median_filter(mask[:,xs].argmax(0),max(1,int(w*.04)))
    mid=np.abs(u-.5)<.24
    depth=np.percentile((top-base)[mid],90)
    if depth>=.17*w or style=='edge':
        idx=np.flatnonzero(mid)
        k=idx[np.argmax((top-base)[idx]-.22*w*abs(u[idx]-.5))]
        p[1]=xs[k],top[k]
        return p,([] if depth>=.17*w else ['Cổ nông, kiểm tra đáy cổ phía trước.'])
    gray=a[:,:,:3].mean(2,dtype=float)
    g=abs(ndi.gaussian_filter1d(gray,max(.85,w*.012),axis=0,order=1))
    valid=ndi.distance_transform_edt(mask)>max(1,w*.025)
    best=(-1,0)
    for d in np.linspace(max(.19,depth/w+.04),.87,48):
        for profile in [1-abs(2*u-1),4*u*(1-u)]:
            y=np.clip(np.rint(base+w*d*profile).astype(int),0,len(g)-1)
            vals=(g[y,xs]*valid[y,xs])[(u>.12)&(u<.88)]
            score=np.percentile(vals,40)+.25*np.median(vals)
            if score>best[0]:best=score,d
    if best[0]>1.25 or style in ('v','round'):
        p[1]=(l+r)/2+[0,w*(best[1] if best[0]>1.25 else .4)]
    return p,['Cổ bị che hoặc có lớp vải phía sau. Kiểm tra điểm 1 ở mép trong phía trước trước khi ghép.']

def opening(a,s,style):
    b=a.copy()
    if style=='edge':return b
    l,c,r=np.asarray(s,float)[:3]
    if not l[0]<c[0]<r[0]:raise ValueError('Đáy cổ phải nằm giữa hai bên cổ.')
    x=np.arange(b.shape[1])
    z=np.where(x<c[0],(x-c[0])/(c[0]-l[0]),(x-c[0])/(r[0]-c[0]))
    base=np.interp(x,[l[0],r[0]],[l[1],r[1]])
    depth=c[1]-np.interp(c[0],x,base)
    line=base+depth*(1-abs(z)**(1 if style=='v' else 2))
    if style=='auto':
        top=(b[:,:,3]>=128).argmax(0)
        if c[1]-top[round(c[0])]<.08*(r[0]-l[0]):return b
    alpha=np.clip(np.arange(len(b))[:,None]-line+.5,0,1)
    b[:,:,3]=np.rint(b[:,:,3]*np.where(abs(z)<=1,alpha,1)).astype('uint8')
    return b

def prepare_arrays(person,shirt,old,arms,kind='auto',mode='auto',style='auto'):
    if not old.any() or old.all() or old.shape!=person.shape[:2]:raise ValueError('Mask áo cũ không hợp lệ.')
    cut=person.copy()
    cut[:,:,3]=old.astype('uint8')*255
    _,p,oldkind,_,_,onotes=detect(cut,mode=mode,details=True)
    m,s,newkind,_,_,notes=detect(shirt,mode=kind,details=True)
    a=shirt.copy()
    a[:,:,3]=np.where(m,a[:,:,3],0)
    p,w1=collar(cut,p,'edge')
    s,w2=collar(a,s,style)
    return dict(person=person,shirt=a,cut=cut,old=old,arms=arms,p=p,s=s,kind=newkind,oldkind=oldkind,
                style=style,notes=onotes[oldkind]+notes[newkind]+w1+w2)

def propose(s,p,arms,kind,width=1.,length=1.,sleeve=1.,oldkind='short'):
    s,p=np.asarray(s,float),np.asarray(p,float)
    t=p.copy()
    cx,cy=p[[0,2]].mean(0)
    span=p[3,0]-p[12,0]
    scale=span/max(1,s[3,0]-s[12,0])
    for k,sh,outer,inner,pit,hem in [(0,12,11,10,9,8),(1,3,4,5,6,7)]:
        sign=2*k-1
        for i in (sh,pit,hem):
            t[i,0]=cx+(p[i,0]-cx)*width
        t[hem,1]=cy+(p[hem,1]-cy)*length
        if kind==oldkind:
            for i in (outer,inner):
                t[i]=t[sh]+(p[i]-p[sh])*[width,sleeve]
        else:
            shoulder,elbow,wrist,_=np.asarray(arms[k],float)
            u=(wrist-elbow if kind=='long' else elbow-shoulder)
            u/=max(1,np.linalg.norm(u))
            if kind=='long':
                center=shoulder+(wrist-shoulder)*sleeve
            else:
                dist=np.linalg.norm(s[[inner,outer]].mean(0)-s[sh])*scale
                center=shoulder+u*np.clip(dist*sleeve,.22*span,.98*np.linalg.norm(elbow-shoulder))
                t[pit,1]=min(center[1]-.1*span,t[sh,1]+.33*span)
            half=np.clip(np.linalg.norm(s[outer]-s[inner])*scale*width/2,.06*span,.21*span)
            v=np.array([u[1],-u[0]])*sign
            t[outer],t[inner]=center+v*half,center-v*half
        if kind=='short' and oldkind=='long':
            edge=max(sign*t[pit,0],sign*t[hem,0])
            shift=max(0,edge+.025*span-sign*t[inner,0])
            t[[inner,outer],0]+=sign*shift
        # Keep the armpit inside the shoulder-to-inner-cuff line.
        q,r=t[sh],t[inner]
        t[pit,1]=min(t[pit,1],r[1]-.035*span)
        x=q[0]+(r[0]-q[0])*(t[pit,1]-q[1])/max(1,r[1]-q[1])
        if sign*(t[pit,0]-x)>-.018*span:t[pit,0]=x-sign*.018*span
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
    for name,weights,centers in variants + [('smooth',[],False),('smooth2',[],False),('smooth3',[],False)]:
        if name=='smooth' and any(v[0]==0 for v in choices):break
        def aug(p):
            pieces=[p]+[r*p[extra[:,0]]+(1-r)*p[extra[:,1]] for r in weights]
            if centers:pieces.append(p[np.asarray(faces)].mean(1))
            return np.vstack(pieces)
        try:
            ss,tt=aug(s),aug(t)
            reg={'smooth':.002,'smooth2':.01,'smooth3':.04}.get(name,1e-5)
            f,g=tps(ss,tt,reg),tps(tt,ss,reg)
            z=g(q0)
            valid=ndi.map_coordinates(shirt[:,:,3],[z[:,1],z[:,0]],order=0,mode='constant',cval=0)>128
            if not valid.any():continue
            qq=q0[valid];zz=z[valid]
            dx=g(qq+[1,0])-zz;dy=g(qq+[0,1])-zz
            fold0=np.mean(dx[:,0]*dy[:,1]-dx[:,1]*dy[:,0]<=0)
            bad0=np.mean(np.linalg.norm(f(zz)-qq,axis=1)>max(4,.07*np.ptp(t,axis=0).max()))
            # Favor low distortion; don't count uncovered original-shirt area
            # as an error because sleeve lengths can intentionally differ.
            choices.append((3*fold0+bad0+.2*np.max(np.linalg.norm(f(s)-t,axis=1))/np.ptp(t,axis=0).max(), name,f,g))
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
    metrics=dict(layout=layout,forward_error_px=round(float(np.max(np.linalg.norm(forward(s)-t,axis=1))),2),fold_percent=round(100*fold/total,2),roundtrip_percent=round(100*bad/total,2),
                 control_error_px=round(float(np.max(np.linalg.norm(inverse(t)-s,axis=1))),3),
                 outline_outside=bool(np.any(edge<0) or np.any(edge>np.array([w-1,h-1]))))
    out[:,:,:3]/=np.maximum(out[:,:,3:],1e-6)
    return np.rint(np.clip(out,0,1)*255).astype('uint8'),metrics

def mesh_warp(shirt,s,t,shape):
    """Piecewise affine fallback limited to validated triangles."""
    out=np.zeros((*shape,4),dtype='uint8')
    src=shirt.astype('float32')
    src[:,:,:3]*=src[:,:,3:]/255
    painted=np.zeros(shape,bool)
    for face in faces:
        q=t[list(face)]
        lo=np.floor(q.min(0)).astype(int)
        hi=np.ceil(q.max(0)).astype(int)
        y,x=np.mgrid[lo[1]:hi[1]+1,lo[0]:hi[0]+1]
        grid=np.stack((x.ravel(),y.ravel(),np.ones(x.size)),axis=1)
        weights=grid@np.linalg.inv(np.column_stack((q,np.ones(3))))
        inside=weights.min(1)>=-1e-7
        yy,xx=y.ravel()[inside],x.ravel()[inside]
        if np.any(painted[yy,xx] & (weights[inside].min(1)>1e-6)):
            raise ValueError('Các tam giác chồng nhau, cần chỉnh lại mốc.')
        painted[yy,xx]=True
        uv=weights[inside]@s[list(face)]
        pix=np.stack([ndi.map_coordinates(src[:,:,j],uv[:,::-1].T,order=1,mode='nearest') for j in range(4)],1)
        pix[:,:3]*=255/np.maximum(pix[:,3:],1)
        out[yy,xx]=np.clip(np.rint(pix),0,255).astype('uint8')
    if not (out[:,:,3]>=128).any():raise ValueError('Lưới không phủ áo.')
    return out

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
def home():return FileResponse(ROOT/'warp_cutout.html',headers={'Cache-Control':'no-store'})

@app.post('/prepare')
def prepare(person:bytes=File(),shirt:bytes=File(),radius:int=Form(0,ge=0,le=3),kind:str=Form('auto'),old_kind:str=Form('auto'),style:str=Form('auto'),product:str=Form('flat')):
    try:
        if kind not in ('auto','short','long') or old_kind not in ('auto','short','long'):raise ValueError('Kiểu tay không hợp lệ.')
        a,b=image(person),image(shirt)
        from upper_core import upper
        from mask_refine import refine_mask
        with LOCK:
            bgr=np.ascontiguousarray(a[:,:,:3][:,:,::-1])
            raw,score=upper.predict(bgr)
            refined,alpha=refine_mask(bgr,raw,radius=radius or None)
            if product=='person':
                other=np.ascontiguousarray(b[:,:,:3][:,:,::-1])
                raw2,_=upper.predict(other)
                mask2,alpha2=refine_mask(other,raw2,radius=radius or None)
                b[:,:,3]=np.where(mask2,255,0)
            arms=[]
            d=prepare_arrays(a,b,refined,arms,kind,old_kind,style)
            if d['kind']!=d['oldkind']:
                arms=predict_pose(a[:,:,:3])
                d['arms']=arms.tolist()
            d['alpha']=alpha
            token=uuid.uuid4().hex
            SESSIONS[token]=d
            while len(SESSIONS)>3:SESSIONS.popitem(last=False)
        t=propose(d['s'],d['p'],arms,d['kind'],oldkind=d['oldkind'])
        return dict(token=token,person=png(a),shirt=png(d['shirt']),old=png(refined.astype('uint8')*255),alpha=png(alpha),
                    source=d['s'].tolist(),target=t.tolist(),old_points=d['p'].tolist(),cut=png(d['cut']),arms=d['arms'],kind=d['kind'],old_kind=d['oldkind'],notes=d['notes'],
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
            return {'target':propose(s,q['p'],q['arms'],q['kind'],*factors,oldkind=q['oldkind']).tolist()}
    except Exception as e:raise HTTPException(422,str(e)) from e

@app.post('/warp')
def warp(d:dict):
    try:
        with LOCK:
            q=session(d['token'])
            s=pts_ok(d['source'],q['shirt'].shape[:2])
            t=pts_ok(d['target'],q['old'].shape)
            a,m=warp_tps(opening(q['shirt'],s,q['style']),s,t,q['old'].shape)
            fallback=m['fold_percent']>.5 or m['roundtrip_percent']>5 or m['forward_error_px']>.025*np.ptp(t,axis=0).max()
            if fallback:
                a=mesh_warp(opening(q['shirt'],s,q['style']),s,t,q['old'].shape)
            m['method']='affine-mesh' if fallback else 'TPS'
            o=outputs(q['person'],q['old'],a,m)
            mm=o['metrics']
            mm['gap_percent']=round(100*mm['gap_pixels']/mm['old_pixels'],2)
            mm['neck_offset_px']=round(float(np.linalg.norm(t[1]-q['p'][1])),2)
            mm['hem_offset_px']=round(float(abs(t[[7,8],1]-q['p'][[7,8],1]).mean()),2)
            o['review']=bool(fallback or o['review'] or mm['gap_percent']>10 or q['notes'] or mm['neck_offset_px']>.04*np.ptp(q['p'][:,0]))
            return o
    except Exception as e:raise HTTPException(422,str(e)) from e

if __name__=='__main__':
    import uvicorn
    ap=argparse.ArgumentParser();ap.add_argument('--port',type=int,default=8019)
    uvicorn.run(app,host='127.0.0.1',port=ap.parse_args().port)
