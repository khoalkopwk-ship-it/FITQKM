"""Coordinates are in image pixels. Left/right refer to the viewer."""
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, map_coordinates, binary_erosion

# left neck, collar, right neck, shoulder, outer/inner cuff, armpit,
# right/left hem, armpit, inner/outer cuff, shoulder
faces = [(0,1,12),(1,9,12),(1,6,9),(1,3,6),(1,2,3),
         (3,4,5),(3,5,6),(6,7,8),(6,8,9),(12,9,10),(12,10,11)]

def polygon(size,p):
    im=Image.new('L',size)
    ImageDraw.Draw(im).polygon(list(map(tuple,p)),fill=255)
    return np.asarray(im)>0

def warp(rgb,mask,s,t,shape):
    h,w=shape
    out=np.zeros((h,w,3),np.float32)
    a=np.zeros(shape,np.float32)
    src=np.dstack((rgb*mask[...,None],mask)).astype('f')
    for tri in faces:
        u,v=s[list(tri)],t[list(tri)]
        A=(u[1:]-u[0]).T
        B=(v[1:]-v[0]).T
        if np.linalg.det(A)*np.linalg.det(B)<=0 or abs(np.linalg.det(B))<2:
            raise ValueError('Lưới bị gập. Kiểm tra thứ tự mốc cổ, nách và cửa tay.')
        x,y=np.maximum(0,np.floor(v.min(0)).astype(int))
        r,b=np.minimum([w,h],np.ceil(v.max(0)).astype(int)+1)
        yy,xx=np.mgrid[y:b,x:r]
        q=np.linalg.solve(B,np.array([xx.ravel(),yy.ravel()])-v[0,:,None])
        ok=(q.min(0)>=-1e-6)&(q.sum(0)<=1.000001)
        X,Y=A@q[:,ok]+u[0,:,None]
        z=np.stack([map_coordinates(c,[Y,X],order=1,mode='nearest') for c in src.transpose(2,0,1)],1)
        ix=yy.ravel()[ok],xx.ravel()[ok]
        a[ix]=z[:,3]
        out[ix]=z[:,:3]/np.maximum(z[:,3:],.001)
    return out,a

def compose(person,shirt,p,s,t,light=.55,old=None,product=None,protect=None):
    size=person.size
    w,h=size
    base=np.asarray(person.convert('RGB'),dtype='f')
    rgb=np.asarray(shirt.convert('RGB'),dtype='f')
    if old is None: old=polygon(size,p[:13])
    if product is None: product=polygon(shirt.size,s)
    if protect is None: protect=np.zeros((h,w),bool)
    product=product*(np.asarray(shirt.convert('RGBA'))[:,:,3]/255.)
    cloth,a=warp(rgb,product,s,t,(h,w))
    if a.sum()<.01*h*w: raise ValueError('Vùng áo quá nhỏ. Hãy căn lại các mốc.')
    y,x=np.mgrid[:h,:w].astype('f')
    # Wrist endpoints, and a user-adjustable skin reference
    skinxy=p[15].astype(int)
    skin=np.median(base[max(0,skinxy[1]-3):skinxy[1]+4,max(0,skinxy[0]-3):skinxy[0]+4],axis=(0,1))
    new=a>=.85
    gap=old&~new&~protect
    # Limit synthesis to tapered arm corridors and neckline.
    fill=base.copy()
    arm=np.zeros_like(old)
    for sh,ax,wr in [(12,9,13),(3,6,14)]:
        start=(p[sh]+p[ax])/2
        d=p[wr]-start
        f=((x-start[0])*d[0]+(y-start[1])*d[1])/max(1,d@d)
        radius=abs(p[3,0]-p[12,0])*(.124-.049*f)
        dist=np.hypot(x-start[0]-f*d[0],y-start[1]-f*d[1])/np.maximum(radius,1)
        zone=gap&(dist<1)&(f>=0)&(f<=1.02)
        arm|=zone
        fill[zone]=skin*(.83+.22*np.sqrt(np.maximum(0,1-dist[zone]**2)))[:,None]
    collar=gap&polygon(size,np.array([p[0],p[2],t[2],t[1],t[0]]))
    fill[collar]=skin*.94
    rest=gap&~arm&~collar
    # Side gaps use the backdrop of the same row. Flag central gaps.
    bg=np.where((x<w/2)[...,None],np.median(base[:,:5],axis=1)[:,None,:],
                np.median(base[:,-5:],axis=1)[:,None,:])
    outside=rest&~(a>0.05)
    fill[outside]=bg[outside]
    central=binary_erosion(rest,iterations=2)&(x>t[8,0]+.025*w)&(x<t[7,0]-.025*w)
    # Normalized low-pass luminance; never mix old chroma into new fabric.
    lum=base@np.array([.213,.715,.072],dtype='f')
    sigma=max(2,w/33)
    weights=gaussian_filter(old.astype('f'),sigma)
    mean=np.median(lum[old]) if old.any() else 128
    low=gaussian_filter(lum*old,sigma)/np.maximum(weights,.001)
    gain=1+light*np.clip((low-mean)/max(40,mean),-.30,.25)*np.clip(weights*3,0,1)
    alpha=np.where(protect,0,gaussian_filter(a,.72))
    alpha[alpha<.005]=0
    result=fill*(1-alpha[...,None])+cloth*gain[...,None]*alpha[...,None]
    result[protect]=base[protect]
    masks={'old':old,'new':new&~protect,'gap':gap,'skin':arm|collar,'rest':rest}
    return Image.fromarray(np.clip(result+.5,0,255).astype('uint8')),masks,int(central.sum())
