"""FITQKM 3.2 V5. Inspect flat garment landmarks. All sides are viewer-relative."""
import argparse
import base64
import io
from pathlib import Path


import numpy as np
from PIL import Image, ImageOps
from fastapi import FastAPI, File, HTTPException, Form
from fastapi.responses import HTMLResponse
import logging
from fastapi.responses import Response
from PIL import UnidentifiedImageError
log = logging.getLogger("uvicorn.error")
from engine import faces

ROOT = Path(__file__).resolve().parent
app = FastAPI()
NAMES = ['neck_left','neck_center','neck_right','shoulder_right','cuff_right_outer',
         'cuff_right_inner','armpit_right','hem_right','hem_left','armpit_left',
         'cuff_left_inner','cuff_left_outer','shoulder_left']


def template(long):
    half = [[.64,.01],[.80,.09],[.99,.93] if long else [.99,.32],
            [.87,.94] if long else [.85,.44],[.79,.32],[.80,.99]]
    return np.array([[.36,.01],[.50,.12]] + half +
                    [[1-x,y] for x,y in reversed(half[1:])])


def fit_contour(contour, long):
    # Dynamic programming matches an ordered chain of landmarks to the silhouette.
    c = contour.astype(float)
    q = (c-c.min(0))/np.maximum(np.ptp(c,axis=0),1)
    start = np.argmin(((q-[.36,.0])**2).sum(1))
    n = len(q)
    q = np.roll(q,-start+int(.025*n),axis=0)
    c = np.roll(c,-start+int(.025*n),axis=0)
    shift = max(2,round(n*.016))
    v = q-np.roll(q,shift,axis=0)
    u = np.roll(q,-shift,axis=0)-q
    turn = np.arctan2(v[:,0]*u[:,1]-v[:,1]*u[:,0],(v*u).sum(1))
    delta = q[None,:,:]-template(long)[:,None,:]
    cost = (delta**2).sum(2)
    # Prefer inward corners at the armpits and outward corners at the cuffs/hem.
    for j in [4,5,7,8,10,11]:
        cost[j] -= .027*np.clip(turn/1.45,0,1)
    for j in [6,9]:
        cost[j] -= .065*np.clip(-turn/1.4,0,1)
    cost[1] -= .008*np.clip(-turn,0,1)
    cost -= .011*np.abs(turn)[None,:]
    gaps = [12,12,15,26,28,10,35,60,35,10,28,26]
    back = []
    best = cost[0]
    for row,gap in zip(cost[1:],gaps):
        mins = np.minimum.accumulate(best)
        ids = np.maximum.accumulate(np.where(best==mins,np.arange(n),0))
        back.append(np.r_[np.zeros(gap,int),ids[:-gap]])
        best = row + np.r_[np.full(gap,np.inf),mins[:-gap]]
    i = int(best.argmin())
    path = [i]
    for previous in reversed(back):
        path.append(int(previous[path[-1]]))
    return float(best[i]), c[path[::-1]].astype(int)


from scipy import ndimage as ndi


def product_mask(rgba):
    if rgba[:,:,3].min()<128:
        candidate=rgba[:,:,3]>=128
    else:
        rgb=rgba[:,:,:3]
        edge=np.concatenate((rgb[0],rgb[-1],rgb[:,0],rgb[:,-1])).astype(np.int16)
        med=np.median(edge,axis=0).astype(np.int16)
        spread=np.percentile(np.abs(edge-med).max(1),75)
        if spread>38: raise ValueError('Nền không đồng nhất.')
        bg=np.abs(rgb.astype(np.int16)-med).max(2)<=np.clip(2*spread+6,9,38)
        seed=np.zeros_like(bg)
        seed[[0,-1]]=bg[[0,-1]]
        seed[:,[0,-1]]=bg[:,[0,-1]]
        candidate=~ndi.binary_propagation(seed,mask=bg)
    # Remove pale background bridges on darker garments, preserving isolated prints.
    if candidate.any():
        gray=rgba[:,:,:3].mean(2,dtype=np.float32)
        if np.median(gray[candidate])<165:
            yy,xx=np.where(candidate)
            side=abs(np.arange(candidate.shape[1])-(xx.min()+xx.max())/2)
            bottom=np.arange(candidate.shape[0])[:,None]>yy.min()+.27*np.ptp(yy)
            light=candidate & (gray>198) & (side>.18*np.ptp(xx)) & bottom
            edge=light & ~ndi.binary_erosion(candidate)
            parts,nparts=ndi.label(ndi.binary_propagation(edge,mask=light))
            # Preserve horizontal stripes and small highlights that meet the edge.
            keep=np.zeros(nparts+1,bool)
            for i,(sy,sx) in enumerate(ndi.find_objects(parts),1):
                keep[i]=sy.stop-sy.start>.15*np.ptp(yy) and sy.stop-sy.start>1.5*(sx.stop-sx.start)
            candidate &= ~keep[parts]
        candidate=ndi.median_filter(candidate,size=3,mode='constant')
    lab,n=ndi.label(candidate)
    if not n:raise ValueError('Không tìm thấy áo.')
    mask=lab==1+np.argmax(np.bincount(lab.ravel())[1:])
    if not .005<mask.mean()<.97:raise ValueError('Không xác định được nền.')
    return mask


def outline(m):
    b=np.pad(m,1)
    edges={}
    for neighbor,x0,y0,x1,y1 in [
        (b[:-2,1:-1],0,0,1,0),(b[1:-1,2:],1,0,1,1),
        (b[2:,1:-1],1,1,0,1),(b[1:-1,:-2],0,1,0,0)]:
        y,x=np.where(m & ~neighbor)
        if len(x)>80000: raise ValueError('Mask nhiều nhiễu.')
        for i,j in zip(x.tolist(),y.tolist()):
            edges.setdefault((i+x0,j+y0),[]).append((i+x1,j+y1))
    y,x=np.unravel_index(m.argmax(),m.shape)
    cur=(int(x),int(y))
    pts=[]
    while cur in edges:
        pts.append(cur)
        opts=edges[cur]
        if len(opts)>1 and len(pts)>1:
            dx,dy=cur[0]-pts[-2][0],cur[1]-pts[-2][1]
            turn=(cur[0]-dy,cur[1]+dx)
            nxt=turn if turn in opts else opts[0]
        else:nxt=opts[0]
        opts.remove(nxt)
        if not opts:del edges[cur]
        cur=nxt
        if cur==pts[0]: break
    c=np.array(pts,float)-.5
    if cur!=pts[0]:raise ValueError("Đường bao bị hở.")
    if len(c)<100 or np.ptp(c,axis=0).min()<42:raise ValueError('Ảnh áo quá nhỏ.')
    length=np.r_[0,np.cumsum(np.linalg.norm(np.diff(np.vstack([c,c[0]]),axis=0),axis=1))]
    t=np.linspace(0,length[-1],1200,endpoint=False)
    return ndi.gaussian_filter1d(np.column_stack([np.interp(t,length,np.r_[v,v[0]]) for v in c.T]),1.6,axis=0,mode='wrap')


def improve(c,p,m,gray,long):
    initial=p.copy()
    notes=[]
    lo=c.min(0);w,h=np.ptp(c,axis=0)
    x,y=((c-lo)/[w,h]).T
    for k,side in [(0,x<.5),(2,x>.5)]:
        ids=np.where(side&(x>.22)&(x<.78)&(y<.15))[0]
        if len(ids):p[k]=c[ids[np.argmin(y[ids]+.04*abs(x[ids]-(.36 if k==0 else .64)))]]
    center=(p[0,0]+p[2,0])/2
    ids=np.where((np.abs(c[:,0]-center)<.32*abs(p[2,0]-p[0,0]))&(y<.24))[0]
    if len(ids):p[1]=c[ids[np.argmax(y[ids]-.22*np.abs(c[ids,0]-center)/w)]]
    for label,sgn,sh,outer,inner,pit in [('trái',-1,12,11,10,9),('phải',1,3,4,5,6)]:
        side=(x-.5)*sgn
        ids=np.where((side>.15)&(y<.245))[0]
        if len(ids): p[sh]=c[ids[np.argmax(side[ids]-.96*y[ids])]]
        if long:continue
        ids=np.where((side>.335)&(y>.14)&(y<.60))[0]
        if len(ids)<4:
            notes.append('Kiểm tra cửa tay '+label);continue
        p[outer]=c[ids[np.argmax(side[ids]+.47*y[ids])]]
        ax,ay=p[pit]
        ox,oy=p[outer]
        if abs(ax-ox)<.045*w or ay<oy-.05*h:continue
        yy0=max(0,int(ay-.19*h));yy1=min(m.shape[0],int(ay-.018*h))
        xx0=max(0,int(ax-.069*w));xx1=min(m.shape[1],int(ax+.069*w))
        patch=gray[yy0:yy1,xx0:xx1]
        if patch.size==0:continue
        valid=m[yy0:yy1,xx0:xx1]
        dark=np.where(valid,patch,255)
        xx=np.argmin(dark,axis=1)
        contrast=np.median(dark,axis=1)-np.min(dark,axis=1)
        good=(contrast>25)&(xx>1)&(xx<dark.shape[1]-2)&(valid.mean(1)>.75)
        crease=None
        if good.sum()>.33*len(good):
            ys=np.flatnonzero(good)
            pred=np.polyfit(ys,xx[ys],1)
            if abs(pred[0])<.65 and np.median(abs(np.polyval(pred,ys)-xx[ys]))<.012*w:
                k=round(np.percentile(ys,28))
                crease=[xx0+np.polyval(pred,k),yy0+k]
        if crease is not None:
            ids=np.where((np.abs(c[:,0]-ax)<.055*w)&(c[:,1]>oy-.04*h)&(c[:,1]<ay+.025*h))[0]
            if len(ids):
                target=[ax+sgn*.012*w,ay-.010*h]
                p[inner]=c[ids[np.argmin(np.linalg.norm(c[ids]-target,axis=1))]]
                p[pit]=crease
                notes.append('Nách '+label+' ước lượng theo nếp tối. Kiểm tra lại.')
    for sh,outer,inner,pit,label in [(12,11,10,9,'trái'),(3,4,5,6,'phải')]:
        group=[sh,outer,inner,pit]
        def valid_side():
            for face in faces:
                if outer in face or inner in face:
                    a,b,d=np.rint(p[list(face)])
                    if np.linalg.det([b-a,d-a])<.001*w*h:return False
            return np.linalg.norm(p[outer]-p[inner])>.05*w
        if not valid_side():
            p[group[1:]]=initial[group[1:]]
            if not valid_side():p[sh]=initial[sh]
            notes[:]=[n for n in notes if not n.startswith("Nách "+label)]
            notes.append('Mốc tay '+label+' chưa chắc chắn. Đã quay về đường bao, cần chỉnh tay.')
    return np.clip(np.rint(p).astype(int),0,np.array(m.shape[::-1])-1),notes


def sleeve_tracks(m):
    # Find two outer sleeves separated from the central torso for consecutive rows.
    Y,X=np.where(m)
    top=Y.min(); h=Y.max()-top+1; w=np.ptp(X)+1
    tracks=[[],[]]
    for y in range(top+int(.21*h),top+h):
        runs=np.flatnonzero(np.diff(np.r_[0,m[y],0])).reshape(-1,2)
        runs=[(l,r-1) for l,r in runs if r-l>.04*w]
        if len(runs)<2:continue
        k=int(np.argmax([r-l for l,r in runs]))
        a,b=runs[k]
        if b-a<.25*w:continue
        if k>0:tracks[0].append((y,*runs[k-1],a))
        if k+1<len(runs):tracks[1].append((y,*runs[k+1][::-1],b))
    out=[]
    for t in tracks:
        if len(t)<.13*h or t[-1][0]<top+.70*h:return None
        t=np.array(t)
        # Ignore isolated artifacts above the continuous gap.
        t=max(np.split(t,np.where(np.diff(t[:,0])>.035*h)[0]+1),key=len)
        if len(t)<.13*h or t[-1,0]<top+.70*h:return None
        y,_,i,j=t[0]
        pit=[round((i+j)/2),y]
        y,o,i,j=np.median(t[-max(2,int(.02*h)):],axis=0).astype(int)
        def bottom(x,y):
            ys=np.flatnonzero(m[y:,x])
            if len(ys):
                ys=np.split(ys,np.where(np.diff(ys)>1)[0]+1)[0]
                y+=ys[-1]
            return [x,y]
        out.append([bottom(o,y),bottom(i,y),pit,bottom(j,y)])
    return out


def lower_gap(mask):
    # Two persistent narrow runs at the sides, with a wide empty centre (tucked-in shirt).
    y,x=np.where(mask)
    l,r=x.min(),x.max()
    w=r-l+1
    t,b=y.min(),y.max()
    h=b-t+1
    pairs=[]
    for row in range(t+int(.51*h),b+1):
        runs=np.flatnonzero(np.diff(np.r_[0,mask[row],0])).reshape(-1,2)
        runs=[(a,z-1) for a,z in runs if z-a>.05*w]
        if len(runs)==2:
            (a,d),(e,f)=runs
            if d-a<.29*w and f-e<.29*w and e-d>.29*w and f-a>.65*w:
                pairs.append([row,a,d,e,f])
    if len(pairs)<.14*h:return None
    rows=max(np.split(np.array(pairs),np.where(np.diff(np.array(pairs)[:,0])>.025*h)[0]+1),key=len)
    if len(rows)<.14*h or rows[-1,0]<b-.12*h:return None
    y0=rows[0,0]
    y,a,d,e,f=np.median(rows[-max(2,round(.024*h)):],axis=0).astype(int)
    # Use several rows instead of the first visible gap at the waistband.
    _,_,u,v,_=np.median(rows[:max(3,len(rows)//3)],axis=0).astype(int)
    out=[]
    for outer,inner,edge,sign in ((a,d,u,1),(f,e,v,-1)):
        xx=np.arange(edge,edge+int(sign*.14*w),sign).clip(l,r)
        yy=np.where(mask[t:y0+1,xx],np.arange(t,y0+1)[:,None],0).max(0)
        j=np.argmin(yy+.6*abs(xx-edge))
        out.append([[outer,y],[inner,y],[edge-sign*.02*w,y0-.14*h],[xx[j],max(t+.48*h,yy[j])]])
    return out


def refine_short(c,p,mask,notes):
    lo=c.min(0)
    w,h=np.ptp(c,axis=0)
    top=int(lo[1]);height=int(h)
    rows=mask[top:top+height]
    # Identify sleeve ends from abrupt width changes, independent of collar style.
    for sign,sh,outer,inner,pit in [(-1,12,11,10,9),(1,3,4,5,6)]:
        xx=np.argmax(rows,1) if sign<0 else mask.shape[1]-1-np.argmax(rows[:,::-1],1)
        edge=ndi.median_filter(xx,size=max(3,int(.018*h)|1))
        d=max(2,round(.045*h))
        ys=np.arange(int(.21*h),int(.66*h))
        drop=sign*(edge[ys-d]-edge[ys+d])
        j=drop.argmax()
        if drop[j]<.067*w:continue
        mid=ys[j]
        a=edge[mid-d];b=edge[mid+d]
        # Outer point near the end of the side edge. The inner corner may be occluded.
        xx,yy=c.T
        ids=np.flatnonzero((abs(yy-top-mid)<.12*h)&(abs(xx-a)<.09*w))
        if not len(ids):continue
        o=c[ids[np.argmax(sign*xx[ids]/w+.64*yy[ids]/h)]]
        ix=b+sign*.014*w
        ids=np.flatnonzero((abs(yy-top-mid)<.10*h)&(abs(xx-ix)<.068*w)&(sign*(xx-b)>.008*w))
        if not len(ids):continue
        i=c[ids[np.argmin(abs(xx[ids]-ix)/w+.5*abs(yy[ids]-top-mid-.035*h)/h)]]
        if sign*(o[0]-i[0])<.048*w:continue
        prev=p[[outer,inner,pit]].copy()
        if np.linalg.norm(p[outer]-o)<.043*h and np.linalg.norm(p[inner]-i)<.055*h and p[inner,1]-p[pit,1]>.055*h:continue
        p[outer],p[inner]=np.rint(o),np.rint(i)
        target=np.array([b-sign*.012*w,i[1]-.12*h])
        if np.linalg.norm(p[pit]-target)>.07*h or i[1]-p[pit,1]<.045*h:
            p[pit]=np.rint(target)
        # Positive area on both sleeve triangles is required for warping.
        for f in faces:
            if inner in f:
                a1,b1,c1=p[list(f)]
                if np.linalg.det([b1-a1,c1-a1])<.0006*w*h:
                    p[pit]=np.rint(target)
                    break
        notes.append(f'Kiểm tra mốc {inner} và {pit} theo độ rộng tay áo.')


def sleeve_corners(c):
    # Sharp paired corner sequences: outer cuff, inner cuff, armpit, hem.
    # Ordered assignment works for shorter hems and separated sleeves.
    w,h=np.ptp(c,axis=0)
    q=(c-c.min(0))/[w,h]
    c0=np.roll(c,-np.argmin(np.linalg.norm(q-[.50,.07],axis=1)),axis=0)
    xy=(c0-c.min(0))/[w,h]
    angles=[]
    for step in [7,12,18]:
        a=c0-np.roll(c0,step,axis=0)
        b=np.roll(c0,-step,axis=0)-c0
        angles.append(np.arctan2(a[:,0]*b[:,1]-a[:,1]*b[:,0],(a*b).sum(1)))
    angle=np.median(angles,axis=0)
    sides=[]
    for sign in (1,-1):
        order=np.arange(len(c)) if sign==1 else np.arange(len(c)-1,-1,-1)
        x,y=xy[order].T
        x=(x-.5)*sign
        turn=angle[order]
        scores=[]
        for long in (False,True):
            low=.69 if long else .19
            high=1.01 if long else .66
            costs=[]
            for j,ok in enumerate([
                (x>.32)&(y>low)&(y<high)&(turn>.48),
                (x>.18)&(y>low)&(y<high)&(turn>.42),
                (x>.12)&(x<.45)&(y>.14)&(y<.59)&(turn<-.68),
                (x>.11)&(x<.43)&(y>(.49 if long else .73))&(turn>.42)
            ]):
                costs.append(np.where(ok,np.abs(turn),-1e5))
            score=costs[0]
            back=[]
            for row,gap in zip(costs[1:],[11,9,22]):
                running=np.maximum.accumulate(score)
                ids=np.maximum.accumulate(np.where(score==running,np.arange(len(c)),0))
                back.append(np.r_[np.zeros(gap,int),ids[:-gap]])
                score=row+np.r_[np.full(gap,-1e5),running[:-gap]]
            j=int(score.argmax())
            if score[j]<4.45:continue
            path=[j]
            for prev in reversed(back):path.append(prev[path[-1]])
            pts=c0[order[path[::-1]]]
            o,i,pit,hem=pts
            if not .035*w<sign*(o[0]-i[0])<.29*w or abs(o[1]-i[1])>.17*h:continue
            if i[1]-pit[1]<.036*h or hem[1]-pit[1]<.15*h:continue
            scores.append((score[j],long,pts))
        sides.append(max(scores,key=lambda t:t[0]) if scores else None)
    return sides


def extrapolate_gap(m,p,notes):
    # A thin gap disappears where the distance between the seam lines falls
    # below pixel resolution. Fit both sides over the visible interval.
    h,w=m.shape
    height=np.ptp(p[:,1])
    for side,inner,pit,hem in [(-1,10,9,8),(1,5,6,7)]:
        lo=p[pit,1]
        hi=min(p[inner,1],p[hem,1])-2
        if hi-lo<.11*height:continue
        samples=[]
        for y in range(lo,hi):
            runs=np.flatnonzero(np.diff(np.r_[0,m[y],0])).reshape(-1,2)
            possible=[]
            for j in range(len(runs)-1):
                a,b=runs[j,1]-1,runs[j+1,0]
                if abs((a+b)/2-p[pit,0])<.13*height:possible.append((y,a,b))
            if possible:samples.append(min(possible,key=lambda t:abs((t[1]+t[2])/2-p[pit,0])))
        if len(samples)<max(8,.65*(hi-lo)):continue
        y,a,b=np.array(samples).T
        coeff=np.polyfit(y-lo,np.column_stack((a,b)),1)
        resid=np.column_stack((a,b))-(y-lo)[:,None]*coeff[0]-coeff[1]
        if np.percentile(np.abs(resid),80)>max(1.6,height*.006):continue
        slope=coeff[0,1]-coeff[0,0]
        if not .04<slope<1.5:continue
        dy=(coeff[1,0]-coeff[1,1])/slope
        if not -.245*height<dy<0:continue
        x=np.mean(coeff[1]+dy*coeff[0])
        if lo+dy<min(p[0,1],p[2,1])+.15*height:continue
        p[pit]=np.rint([x,lo+dy])
        if abs(dy)>.045*height:notes.append(f'Nách {pit} ước lượng từ hai mép khe tay.')


def upper_fit(c,p,kind,sides):
    # Locate the change of direction along the shoulder. Weight the tangent
    # over a short neighbourhood so a single staircase pixel cannot dominate.
    lo=c.min(0);w,h=np.ptp(c,axis=0)
    x,y=((c-lo)/[w,h]).T
    for sign,neck,shoulder,outer,inner,pit,side in [(1,2,3,4,5,6,sides[0]),(-1,0,12,11,10,9,sides[1])]:
        dist=sign*(x-.5)
        ids=np.where((dist>.16)&(y<.22)&(sign*(c[:,0]-p[neck,0])>.065*w))[0]
        if len(ids):
            merit=dist[ids]-1.35*y[ids]
            near=ids[merit>merit.max()-.007]
            v=c[near[len(near)//2]]
            if np.linalg.norm(v-p[shoulder])<.13*h:
                p[shoulder]=np.rint(v)
        if kind!='short' or (side and not side[1]):continue
        other=11 if outer==4 else 4
        offset=p[other,1]-p[outer,1]
        if offset>.12*h and p[other,1]<lo[1]+.64*h:
            mid=p[other,1]
            ids=np.where((abs(c[:,1]-mid)<.085*h)&(dist>.34))[0]
            if len(ids):
                o=c[ids[np.argmax(dist[ids]+.36*y[ids])]]
                if abs(o[1]-mid)<.075*h:
                    p[outer]=np.rint(o)
                    pos=np.flatnonzero((abs(c[:,1]-o[1]-.035*h)<.033*h)&(dist>.19)&(dist<.44))
                    if len(pos):p[inner]=np.rint(c[pos[np.argmin(dist[pos])]])
                    p[pit]=p[inner]-np.rint([sign*.01*w,.104*h]).astype(int)
        o,i,a=p[outer],p[inner],p[pit]
        width=abs(o[0]-i[0])
        if not .05*w<width<.31*w:continue
        if i[1]-o[1]>.42*width:
            expected=o[1]+.28*width
            near=np.where((abs(c[:,1]-expected)<.03*h)&(abs(c[:,0]-i[0])<.04*w))[0]
            if len(near):
                i[:]=np.rint(c[near[np.argmin(abs(c[near,1]-expected)+.55*abs(c[near,0]-i[0]))]])
        # A closed sleeve gap supplies no direct pit coordinate. Limit the
        # extrapolation by the width of the cuff for narrowly cut garments.
        depth=np.clip(.47*width,(.095 if i[1]>lo[1]+.46*h else .06)*h,.128*h)
        if i[1]-a[1]>depth+.017*h:
            a[1]=round(i[1]-depth)
        if sign*(i[0]-a[0])<0:
            a[0]=round(i[0]-sign*.015*w)


def detect(rgba,mode='auto',details=False):
    mask=product_mask(rgba)
    c=outline(mask)
    gray=ndi.gaussian_filter(np.mean(rgba[:,:,:3],axis=2,dtype=np.float32),1)
    fits={k:fit_contour(c,k=='long') for k in ['short','long']}
    kind=min(fits,key=lambda k:fits[k][0]) if mode=='auto' else mode
    split=lower_gap(mask)
    strands=sleeve_tracks(mask) if split is None else None
    if split and mode=='auto':kind='long'
    if mode=='auto' and strands:kind='long' 
    results={k:improve(c,p.astype(float),mask,gray,k=='long') for k,(_,p) in fits.items()}
    if strands:
        p,notes=results['long']
        for ids,v in zip([(11,10,9,8),(4,5,6,7)],strands):p[list(ids)]=v
    lo=c.min(0);w,h=np.ptp(c,axis=0)
    for kind0,(p,notes) in results.items():
        # Estimate a hidden junction from the body edge and cuff when RGB is ambiguous.
        for sgn,sh,outer,inner,pit,hem in [(-1,12,11,10,9,8),(1,3,4,5,6,7)]:
            if kind0=="short" and p[inner,1]<p[outer,1]:
                region=np.flatnonzero((abs(c[:,0]-p[inner,0])<.065*w)& (abs(c[:,1]-p[outer,1])<.07*h)& ((c[:,0]-p[pit,0])*sgn>0))
                if len(region):p[inner]=np.rint(c[region[np.argmax(c[region,1]-.24*abs(c[region,0]-p[inner,0]))]])
            if kind0=='short' and p[inner,1]-p[pit,1]<.065*h:
                px,py=p[pit]
                target=int(p[inner,1]-.125*h)
                radius=max(2,round(.047*w))
                a=max(0,int(px)-radius);b=min(gray.shape[1],int(px)+radius+1)
                vals=[]
                for row in range(max(0,target-int(.04*h)),min(gray.shape[0],target+int(.05*h))):
                    band=np.where(mask[row,a:b],gray[row,a:b],255)
                    if band.size and np.median(band)-band.min()>5:
                        vals.append(a+np.argmin(band))
                x0=int(np.median(vals)) if len(vals)>.03*h else px
                p[pit]=[x0,max(target,int(p[sh,1]+.06*h))]
                notes.append('Nách '+('trái' if sgn<0 else 'phải')+' bị khuất, kiểm tra mốc '+str(pit)+'.')
            if kind0=='long' and strands:
                # Keep the body hem separate from cuff edges even when the hem curves.
                left,right=strands[0][1][0],strands[1][1][0]
                ids=np.where((c[:,0]>left+.018*w)&(c[:,0]<right-.018*w)&(c[:,1]>lo[1]+.87*h))[0]
                if len(ids):
                    p[hem]=np.rint(c[ids[np.argmax(sgn*c[ids,0]+.88*c[ids,1])]])
    if split:
        p,notes=results['long']
        for ids,v in zip([(11,10,9,8),(4,5,6,7)],split):p[list(ids)]=np.rint(v)
        notes.append('Gấu ngắn hơn hai tay áo, kiểm tra nách và đường gấu.')
    refine_short(c,results['short'][0],mask,results['short'][1])
    sides=sleeve_corners(c)
    if all(sides) and sides[0][1]==sides[1][1] and mode=='auto':
        kind='long' if sides[0][1] else 'short'
    for side,ids in zip(sides,[(4,5,6,7),(11,10,9,8)]):
        if side is None:continue
        _,islong,pts=side
        p,notes=results['long' if islong else 'short']
        prior=p[list(ids)].copy()
        p[list(ids)]=np.rint(pts)
        if any(np.linalg.det([p[j]-p[i],p[k]-p[i]])<=0 for i,j,k in faces if ids[1] in (i,j,k)):
            p[list(ids)]=prior
    if sum(bool(a and a[1]) for a in sides)==1:
        sign=1 if sides[0] and sides[0][1] else -1
        ref=[4,5,6,7] if sign==1 else [11,10,9,8]
        dest=[11,10,9,8] if sign==1 else [4,5,6,7]
        p,notes=results['long']
        axis=(p[0,0]+p[2,0])/2
        mirrored=p[ref].astype(float)
        mirrored[:,0]=2*axis-mirrored[:,0]
        # Only trust symmetry when the opposite outer cuff is supported by the silhouette.
        if np.min(np.linalg.norm(c-mirrored[0],axis=1))<.07*h and not (sides[0] and sides[1]):
            if mode=='auto':kind='long'
            for j,z in zip(dest,mirrored):
                near=c[np.argmin(np.linalg.norm(c-z,axis=1))]
                p[j]=np.rint(near if j!=dest[2] and np.linalg.norm(near-z)<.065*h else z)
            notes.append('Một bên tay bị che, kiểm tra vị trí suy ra theo đối xứng.')
    extrapolate_gap(mask,*results['long'])
    if sum(bool(a and a[1]) for a in sides)==1:
        p=results['long'][0]
        if abs(p[6,1]-p[9,1])>.08*h:
            p[dest[2],1]=p[ref[2],1]
    for key,(p,notes) in results.items():
        upper_fit(c,p,key,sides)
        # Project a nearly collinear armpit inside the sleeve triangle, bounded
        # by 3% of the object width. Leave large geometric errors flagged.
        for j,k,idx,sgn in [(3,5,6,-1),(12,10,9,1)]:
            if p[k,1]<=p[j,1]:continue
            pivot=p[j,0]+(p[k,0]-p[j,0])*(p[idx,1]-p[j,1])/(p[k,1]-p[j,1])
            gap=sgn*(p[idx,0]-pivot)
            if -.022*w<gap<.006*w:
                p[idx,0]=round(pivot+sgn*max(1.5,.007*w))
                notes.append(f'Đã chỉnh nhẹ mốc {idx} để tránh tam giác suy biến.')
        p[:]=np.clip(p,0,np.array(mask.shape[::-1])-1)
        if any(np.linalg.det([p[j]-p[i],p[k]-p[i]])<=0 for i,j,k in faces):
            notes.append('Lưới bị lật. Cần sửa trước khi ghép.')
    points=results[kind][0]
    if details:
        return mask,points,kind,{k:v[0].tolist() for k,v in results.items()},c.round(2).tolist(),{k:v[1] for k,v in results.items()}
    return mask,points,kind


def png(arr):
    stream=io.BytesIO()
    Image.fromarray(arr).save(stream,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(stream.getvalue()).decode()


@app.get('/favicon.ico')
def favicon():
    return Response(status_code=204)


@app.post('/landmarks')
def landmarks(shirt: bytes=File(), person: bool=Form(False), radius: int=Form(0,ge=0,le=3)):
    try:
        if not shirt:
            raise ValueError('File trống. Hãy chọn lại ảnh.')
        if len(shirt)>32*1024*1024:
            raise ValueError('Ảnh vượt 32 MB. Hãy xuất lại PNG hoặc JPG nhỏ hơn.')
        with Image.open(io.BytesIO(shirt)) as im:
            if im.width*im.height>50000000 or max(im.size)>16000:
                raise ValueError('Ảnh quá lớn. Hãy thu nhỏ trước khi tải lên.')
            if min(im.size)<32:
                raise ValueError('Ảnh quá nhỏ, cạnh ngắn phải từ 32 px.')
            original=im.size
            im=ImageOps.exif_transpose(im)
            oriented=im.size
            im.thumbnail((2400,2400),Image.Resampling.LANCZOS)
            rgba=np.asarray(im.convert('RGBA'))
        if rgba[:,:,3].max()<128:
            raise ValueError('Ảnh trong suốt hoàn toàn hoặc không đủ độ đục.')
    except (OSError,ValueError,Image.DecompressionBombError,SyntaxError) as e:
        message=str(e) if isinstance(e,ValueError) else 'Không đọc được ảnh. Hãy xuất lại JPG, PNG hoặc WebP hợp lệ.'
        log.warning('POST /landmarks | %d bytes | %s | %s',len(shirt),message,e)
        raise HTTPException(400,message) from e

    info=None
    if person:
        try:
            from upper_core import upper
            from mask_refine import refine_mask
            bgr=np.ascontiguousarray(rgba[:,:,:3][:,:,::-1])
            raw,score=upper.predict(bgr)
            refined,alpha=refine_mask(bgr,raw,radius=radius or None)
            rgba=rgba.copy()
            rgba[:,:,3]=alpha
            info=dict(score=round(score,4),weights=upper.sha,radius=radius,refined=png(refined.astype('uint8')*255),alpha=png(alpha))
        except Exception as exc:
            log.exception("Không chạy được phân vùng")
            raise HTTPException(422,'Bước YOLO / refine thất bại. '+str(exc)) from exc
    note=''; contour=[]; advice={}
    try:
        mask,pts,kind,alternatives,contour,advice=detect(rgba,details=True)
        encoded=png(mask.astype(np.uint8)*255)
    except (ValueError,ArithmeticError) as e:
        # Preserve the preview and allow manual correction, without fabricating a mask.
        note=(str(e) if isinstance(e,ValueError) else 'Lỗi xử lý đường bao.')+' Đang dùng mốc mẫu. Chọn kiểu tay rồi kéo chỉnh 13 điểm, hoặc dùng PNG tách nền.'
        log.warning('POST /landmarks | manual | %s | %s',original,e)
        h,w=rgba.shape[:2]
        alternatives={k:np.rint((.07+.86*template(k=='long'))*[w-1,h-1]).astype(int).tolist() for k in ('short','long')}
        kind='short'
        pts=np.array(alternatives[kind])
        encoded=None
    log.info('POST /landmarks | input=%s oriented=%s work=%s | %s',original,oriented,im.size,'manual' if note else kind)
    return dict(seg=info,points=pts.tolist(),kind=kind,names=NAMES,faces=faces,original=oriented,
                alternatives=alternatives,contour=contour,advice=advice,note=note,mask=encoded,image=png(rgba))


@app.get('/',response_class=HTMLResponse)
def home():
    return PAGE


PAGE = """<!doctype html><html lang="vi"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>FITQKM · Mốc áo sản phẩm</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1160px;padding:22px;background:#f4f5ef;color:#143b34;font:16px/1.5 system-ui}
header,nav,.row{display:flex;flex-wrap:wrap;gap:12px;align-items:center;justify-content:space-between}
header{border-bottom:1px solid #cad5cd;padding-bottom:15px;letter-spacing:.08em}
h1{font:normal clamp(32px,4vw,48px) Georgia;margin:18px 0 6px}p{margin:6px 0 15px}
button,select,a{border:0;border-radius:9px;background:#e0f0e9;color:#005747;cursor:pointer;padding:11px 14px;font:600 14px system-ui;text-decoration:none}
.primary{background:#00594a;color:white}button:disabled{opacity:.45;cursor:default}
main{display:grid;grid-template-columns:1.55fr 1fr;gap:16px;margin:16px 0}section,nav{background:white;padding:17px;border-radius:16px;min-width:0}
canvas{display:block;width:100%;height:auto;touch-action:none;cursor:crosshair;background:#edf1ef;border-radius:10px;margin:13px 0}
small{color:#4a655c}#status{font-weight:600}#info{white-space:pre-line;padding:12px;background:#f4f6f4;border-radius:10px;margin:14px 0}
#mask{height:160px;width:100%;object-fit:contain;background:#14201f;border-radius:10px}
#mask:not([src]){display:none}#warn{color:#963919}ol{padding-left:22px;font-size:14px}li{padding:3px;cursor:pointer}li:hover{background:#eee}li.active{background:#ffedcb}
@media(max-width:740px){main{grid-template-columns:1fr}body{padding:12px}}
</style>
<header><b>FITQKM　/　03.2　·　V5</b><small>Phân tích áo sản phẩm</small></header>
<h1>Đánh dấu áo sản phẩm</h1>
<p>Chọn nguồn và radius trước khi tải ảnh. Đổi thiết lập thì tải lại ảnh. Viền xanh theo mask, chấm cam là nách cần kiểm tra. Chọn tên mốc rồi bấm lên ảnh để đặt lại.</p>
<nav><label>Nguồn <select id="src"><option value="person">Người mặc · YOLO</option><option value="cut">Áo đã tách nền</option></select></label>
<label>Radius <select id="radius"><option value="0">Tự động</option><option value="1">Chi tiết (1)</option><option value="2">Cân bằng – mượt (2)</option><option value="3">Khử nhiễu mạnh (3)</option></select></label><button id="choose" class="primary">Tải ảnh</button><input type="file" id="file" accept="image/png,image/jpeg,image/webp" hidden>
<label>Kiểu tay <select id="mode" disabled><option value="auto">Tự động</option><option value="short">Tay ngắn</option><option value="long">Tay dài</option></select></label>
<label><input id="mesh" type="checkbox"> Hiện lưới</label><button id="reset" disabled>Đặt lại mốc</button></nav>
<p role="alert" id="message" style="color:#993c14;font-weight:600;margin:10px 0"></p><main><section><div class="row"><b>13 điểm trên áo</b><small>Trái và phải theo người xem</small></div>
<canvas id="c" width="600" height="480"></canvas>
<p id="status" role="status">Chưa có ảnh.</p><p id="warn"></p>
<div class="row"><button id="save" disabled class="primary">Tải JSON</button><button id="pic" disabled>Tải ảnh mốc</button><a id="dl" hidden>Tải mask</a></div>
</section><section><b>Mask sản phẩm</b><p></p><img id="mask" alt="Mask áo"><div id="info">Kéo các điểm tròn để chỉnh vị trí. Đổi kiểu tay sẽ đặt lại các mốc.</div>
<div id="layers" hidden>Refined và alpha · bấm vào ảnh để tải<div style="display:flex;gap:4px"><a id="rLink" download="refined.png"><img id="ref" style="width:100%"></a><a id="aLink" download="alpha.png"><img id="alp" style="width:100%"></a></div></div><b>Thứ tự mốc</b><ol start="0" id="legend"></ol></section></main>
<script>
const $=id=>document.getElementById(id), c=$('c'), g=c.getContext('2d')
const labels=['Cổ trái','Đáy cổ','Cổ phải','Vai phải','Cửa tay phải · ngoài','Cửa tay phải · trong','Nách phải','Gấu phải','Gấu trái','Nách trái','Cửa tay trái · trong','Cửa tay trái · ngoài','Vai trái']
$('legend').innerHTML=labels.map(x=>'<li>'+x+'</li>').join('')
let armed=-1;
$("legend").onclick=e=>{let i=[...$("legend").children].indexOf(e.target);if(data&&i>=0){armed=active=armed===i?-1:i;draw()}}
let data,points,kind,photo,filename,active=-1,seq=0,edited=false,warnings=[],lengths
const distance=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1])
const mid=(i,j)=>points[i].map((x,k)=>(x+points[j][k])/2)
function draw(){
 if(!data)return
 const scale=c.width/c.getBoundingClientRect().width,r=10*scale
 g.clearRect(0,0,c.width,c.height);g.drawImage(photo,0,0);g.lineWidth=2*scale
 function line(indices,color){g.beginPath();for(const i of indices)g.lineTo(...points[i]);g.closePath();g.strokeStyle=color;g.stroke()}
 if($('mesh').checked)for(const f of data.faces)line(f,'#ffffffbb')
 if(data.contour.length){g.beginPath();for(const xy of data.contour)g.lineTo(...xy);g.closePath();g.strokeStyle='#008e79';g.stroke()}
 points.forEach(([x,y],i)=>{
  g.beginPath();g.arc(x,y,r,0,7);g.fillStyle=i===active?'#992242':[6,9].includes(i)?'#bd5200':'#00594a';g.fill()
  g.strokeStyle='white';g.stroke();g.fillStyle='white';g.font='bold '+(11*scale)+'px sans-serif';g.textAlign='center';g.textBaseline='middle';g.fillText(i,x,y)
  $('legend').children[i].classList.toggle('active',i===active)
 })
 lengths={shoulder_span:distance(points[3],points[12]),left_sleeve:distance(points[12],mid(10,11)),right_sleeve:distance(points[3],mid(4,5)),body:distance(mid(0,2),mid(7,8))}
 warnings=data.note?[data.note]:[...data.advice[kind]]
 for(const [i,j] of [[5,6],[9,10],[4,5],[10,11]])if(distance(points[i],points[j])<.07*lengths.shoulder_span)warnings.push('Hai mốc '+i+' và '+j+' quá gần nhau.')
 for(const f of data.faces){
  let [a,b,d]=f.map(i=>points[i]);let area=(b[0]-a[0])*(d[1]-a[1])-(b[1]-a[1])*(d[0]-a[0])
  if(area<Math.max(2,.001*lengths.shoulder_span**2))warnings.push('Kiểm tra lưới bị gập hoặc suy biến ở tam giác '+f.join(', '))
 }
 if(points[0][0]>=points[2][0]||points[12][0]>=points[3][0]||points[8][0]>=points[7][0])warnings.push('Kiểm tra lại thứ tự trái và phải.')
 if(Math.min(lengths.left_sleeve,lengths.right_sleeve)<.65*Math.max(lengths.left_sleeve,lengths.right_sleeve))warnings.push('Hai tay áo lệch nhiều, hãy kiểm tra cửa tay.')
 $('status').textContent=(kind==='short'?'Tay ngắn':'Tay dài')+(data.note?' · Mốc mẫu':$('mode').value==='auto'?' · Ước lượng tự động':' · Chọn thủ công')+(edited?' · Đã chỉnh mốc':'')
 $('info').innerText='Ngang vai '+Math.round(lengths.shoulder_span)+' px · Dài thân '+Math.round(lengths.body)+' px\\nTay trái '+Math.round(lengths.left_sleeve)+' px · Tay phải '+Math.round(lengths.right_sleeve)+' px'
 $('warn').textContent=warnings.join(' ')
}
function reset(){
 if(!data)return
 kind=$('mode').value==='auto'?data.kind:$('mode').value
 points=data.alternatives[kind].map(p=>p.slice());active=armed=-1;edited=false;draw()
}
$('choose').onclick=()=>$('file').click()
$('file').onchange=async()=>{
 let file=$('file').files[0];if(!file)return
 const id=++seq;data=null;active=armed=-1;filename=file.name;$('dl').removeAttribute('href');$('file').value=''
 for(const k of ['save','pic','mode','reset'])$(k).disabled=true
 $('mask').removeAttribute('src');$('dl').hidden=true;g.clearRect(0,0,c.width,c.height)
 $('message').textContent='Đang đọc ảnh…';$('status').textContent='Đang tìm mốc…';$('warn').textContent='';$('info').textContent=''
 try{
  let f=new FormData();f.append('shirt',file);f.append('person',$('src').value==='person');f.append('radius',$('radius').value);$('layers').hidden=true
  let res=await fetch('/landmarks',{method:'POST',body:f})
  const body=await res.text()
  let d
  try{d=JSON.parse(body)}catch{throw Error('HTTP '+res.status+' · Kiểm tra cửa sổ PowerShell chạy V5.')}
  if(!res.ok)throw Error(typeof d.detail==='string'?d.detail:JSON.stringify(d.detail))
  const img=new Image();img.src=d.image;await img.decode();if(id!==seq)return
  data=d;photo=img;c.width=img.width;c.height=img.height
  if(d.mask){$('mask').src=$('dl').href=d.mask;$('dl').download=filename+'_mask.png';$('dl').hidden=false}
  $('message').textContent=d.note||('Đã nhận ảnh '+c.width+' × '+c.height+' px. Kiểm tra đường viền trước khi lưu.')
  for(const k of ['save','pic','mode','reset'])$(k).disabled=false
  if(d.seg){$('layers').hidden=false;$('ref').src=$('rLink').href=d.seg.refined;$('alp').src=$('aLink').href=d.seg.alpha;$('message').textContent+=' YOLO upper '+d.seg.score+' · SHA '+d.seg.weights.slice(0,10)}
  $('mode').value='auto';reset()
 }catch(e){if(id===seq){$('message').textContent=$('status').textContent=e.message;console.error(e)}}
}
function pos(e){const b=c.getBoundingClientRect();return [Math.min(c.width-1,Math.max(0,Math.round((e.clientX-b.left)*c.width/b.width))),Math.min(c.height-1,Math.max(0,Math.round((e.clientY-b.top)*c.height/b.height)))]}
c.onpointerdown=e=>{
 if(!data)return
 if(armed>=0){active=armed;armed=-1;points[active]=pos(e);edited=true;c.setPointerCapture(e.pointerId);draw();return}
 const ds=points.map(p=>distance(p,pos(e)))
 if(Math.min(...ds)>23*c.width/c.getBoundingClientRect().width)return
 active=ds.indexOf(Math.min(...ds));c.setPointerCapture(e.pointerId);draw()
}
c.onpointermove=e=>{if(active>=0&&armed<0){points[active]=pos(e);edited=true;draw()}}
c.onpointerup=c.onpointercancel=()=>{active=-1;draw()}
$('reset').onclick=$('mode').onchange=reset;$('mesh').onchange=draw;window.onresize=draw
function download(url,name){const a=document.createElement('a');a.href=url;a.download=filename+name;a.click()}
$('pic').onclick=()=>download(c.toDataURL(),'_landmarks.png')
$('save').onclick=()=>{
 const [ow,oh]=data.original
 const originalPoints=points.map(([x,y])=>[Math.round(x*(ow-1)/(c.width-1)),Math.round(y*(oh-1)/(c.height-1))])
 const doc={version:5,source:data.seg?'person':'cut',sha256:data.seg?.weights,radius:data.seg?.radius,mesh_valid:!!data.mask&&!warnings.some(w=>w.includes('suy biến')),image:filename,original_width:ow,original_height:oh,original_points:originalPoints,mask_available:!!data.mask,width:c.width,height:c.height,side_convention:'viewer',sleeve:kind,mode:$('mode').value,edited,names:data.names,s:points,contour:data.contour,lengths_px:lengths,warnings}
 const url=URL.createObjectURL(new Blob([JSON.stringify(doc,null,2)],{type:'application/json'}))
 download(url,'_landmarks.json');setTimeout(()=>URL.revokeObjectURL(url),5000)
}
</script></html>"""


if __name__=='__main__':
    import uvicorn
    parser=argparse.ArgumentParser()
    parser.add_argument('--port',type=int,default=8017)
    args=parser.parse_args()
    uvicorn.run(app,host='127.0.0.1',port=args.port)
