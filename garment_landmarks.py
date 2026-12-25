"""FITQKM 3.2. Inspect flat garment landmarks. All sides are viewer-relative."""
import argparse
import base64
import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from fastapi import FastAPI, File, HTTPException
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
    if cv2.contourArea(contour,oriented=True)<0:
        c = c[::-1]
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
    # Snap near real outline corners without changing their contour order.
    simplified = cv2.approxPolyDP(c.astype(np.int32),.004*cv2.arcLength(contour,True),True)[:,0,:]
    for corner in simplified:
        cost[:,np.argmin(((c-corner)**2).sum(1))] -= .009
    gap = max(2,round(n*.009))
    back = []
    best = cost[0]
    for row in cost[1:]:
        mins = np.minimum.accumulate(best)
        ids = np.maximum.accumulate(np.where(best==mins,np.arange(n),0))
        back.append(np.r_[np.zeros(gap,int),ids[:-gap]])
        best = row + np.r_[np.full(gap,np.inf),mins[:-gap]]
    i = int(best.argmin())
    path = [i]
    for previous in reversed(back):
        path.append(int(previous[path[-1]]))
    return float(best[i]), c[path[::-1]].astype(int)


def product_mask(rgba):
    alpha=rgba[:,:,3]
    if np.any(alpha<128):
        candidate=alpha>=128
    else:
        # Estimate a solid background from the perimeter, then flood only edge-connected pixels.
        rgb=np.ascontiguousarray(rgba[:,:,:3])
        lab=cv2.cvtColor(cv2.GaussianBlur(rgb,(3,3),0),cv2.COLOR_RGB2LAB)
        edge=np.concatenate((lab[0],lab[-1],lab[:,0],lab[:,-1]))
        median=np.median(edge,axis=0).astype(np.uint8)
        delta=cv2.absdiff(lab,tuple(map(int,median))+(0,)).max(axis=2)
        spread=np.percentile(np.max(np.abs(edge.astype(float)-median),axis=1),75)
        if spread>38:
            raise ValueError('Nền không đồng nhất.')
        limit=int(np.clip(2*spread+5,8,36))
        _,cc=cv2.connectedComponents((delta<=limit).astype(np.uint8))
        outside=np.unique(np.r_[cc[0],cc[-1],cc[:,0],cc[:,-1]])
        candidate=~np.isin(cc,outside[outside!=0])
    n,lab,stats,_=cv2.connectedComponentsWithStats(candidate.astype(np.uint8))
    if n<2:
        raise ValueError('Không tìm thấy vùng áo tách biệt với nền.')
    idx=1+np.argmax(stats[1:,4])
    mask=lab==idx
    if not .005<mask.mean()<.97:
        raise ValueError('Vùng áo quá nhỏ hoặc chiếm gần hết ảnh.')
    return mask


def detect(rgba, mode='auto', return_all=False):
    mask = product_mask(rgba)
    lines = cv2.findContours(mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]
    c = max(lines,key=cv2.contourArea)[:,0,:]
    if len(c)<140 or min(np.ptp(c,axis=0))<48:
        raise ValueError('Ảnh áo quá nhỏ. Chọn ảnh rõ và đủ hai tay áo.')
    if len(c)>6000:
        c=c[np.linspace(0,len(c)-1,6000).astype(int)]
    fits = {k:fit_contour(c,k=='long') for k in ('short','long')}
    chosen = min(fits,key=lambda k:fits[k][0]) if mode=='auto' else mode
    points = fits[chosen][1]
    if return_all:
        return mask,points,chosen,{k:v[1].tolist() for k,v in fits.items()}
    return mask,points,chosen


def png(arr):
    stream=io.BytesIO()
    Image.fromarray(arr).save(stream,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(stream.getvalue()).decode()


@app.get('/favicon.ico')
def favicon():
    return Response(status_code=204)


@app.post('/landmarks')
def landmarks(shirt: bytes=File()):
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

    note=''
    try:
        mask,pts,kind,alternatives=detect(rgba,return_all=True)
        encoded=png(mask.astype(np.uint8)*255)
    except (ValueError,cv2.error) as e:
        # Preserve the preview and allow manual correction, without fabricating a mask.
        note=(str(e) if isinstance(e,ValueError) else 'Lỗi xử lý đường bao.')+' Đang dùng mốc mẫu. Chọn kiểu tay rồi kéo chỉnh 13 điểm, hoặc dùng PNG tách nền.'
        log.warning('POST /landmarks | manual | %s | %s',original,e)
        h,w=rgba.shape[:2]
        alternatives={k:np.rint((.07+.86*template(k=='long'))*[w-1,h-1]).astype(int).tolist() for k in ('short','long')}
        kind='short'
        pts=np.array(alternatives[kind])
        encoded=None
    log.info('POST /landmarks | input=%s oriented=%s work=%s | %s',original,oriented,im.size,'manual' if note else kind)
    return dict(points=pts.tolist(),kind=kind,names=NAMES,faces=faces,original=oriented,
                alternatives=alternatives,note=note,mask=encoded,image=png(rgba))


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
#mask:not([src]){display:none}#warn{color:#963919}ol{padding-left:22px;font-size:14px}li{padding:3px}li.active{background:#ffedcb}
@media(max-width:740px){main{grid-template-columns:1fr}body{padding:12px}}
</style>
<header><b>FITQKM　/　03.2　·　V2</b><small>Phân tích áo sản phẩm</small></header>
<h1>Đánh dấu áo sản phẩm</h1>
<p>Chọn ảnh áo trải phẳng, cổ hướng lên trên, hai tay áo tách khỏi thân. Ưu tiên PNG trong suốt.</p>
<nav><button id="choose" class="primary">Tải ảnh áo</button><input type="file" id="file" accept="image/png,image/jpeg,image/webp" hidden>
<label>Kiểu tay <select id="mode" disabled><option value="auto">Tự động</option><option value="short">Tay ngắn</option><option value="long">Tay dài</option></select></label>
<label><input id="mesh" type="checkbox"> Hiện lưới</label><button id="reset" disabled>Đặt lại mốc</button></nav>
<p role="alert" id="message" style="color:#993c14;font-weight:600;margin:10px 0"></p><main><section><div class="row"><b>13 điểm trên áo</b><small>Trái và phải theo người xem</small></div>
<canvas id="c" width="600" height="480"></canvas>
<p id="status" role="status">Chưa có ảnh.</p><p id="warn"></p>
<div class="row"><button id="save" disabled class="primary">Tải JSON</button><button id="pic" disabled>Tải ảnh mốc</button><a id="dl" hidden>Tải mask</a></div>
</section><section><b>Mask sản phẩm</b><p></p><img id="mask" alt="Mask áo"><div id="info">Kéo các điểm tròn để chỉnh vị trí. Đổi kiểu tay sẽ đặt lại các mốc.</div>
<b>Thứ tự mốc</b><ol start="0" id="legend"></ol></section></main>
<script>
const $=id=>document.getElementById(id), c=$('c'), g=c.getContext('2d')
const labels=['Cổ trái','Đáy cổ','Cổ phải','Vai phải','Cửa tay phải · ngoài','Cửa tay phải · trong','Nách phải','Gấu phải','Gấu trái','Nách trái','Cửa tay trái · trong','Cửa tay trái · ngoài','Vai trái']
$('legend').innerHTML=labels.map(x=>'<li>'+x+'</li>').join('')
let data,points,kind,photo,filename,active=-1,seq=0,edited=false,warnings=[],lengths
const distance=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1])
const mid=(i,j)=>points[i].map((x,k)=>(x+points[j][k])/2)
function draw(){
 if(!data)return
 const scale=c.width/c.getBoundingClientRect().width,r=10*scale
 g.drawImage(photo,0,0);g.lineWidth=2*scale
 function line(indices,color){g.beginPath();for(const i of indices)g.lineTo(...points[i]);g.closePath();g.strokeStyle=color;g.stroke()}
 if($('mesh').checked)for(const f of data.faces)line(f,'#ffffffbb')
 line(points.map((_,i)=>i),'#008e79')
 points.forEach(([x,y],i)=>{
  g.beginPath();g.arc(x,y,r,0,7);g.fillStyle=i===active?'#c04c00':'#00594a';g.fill()
  g.strokeStyle='white';g.stroke();g.fillStyle='white';g.font='bold '+(11*scale)+'px sans-serif';g.textAlign='center';g.textBaseline='middle';g.fillText(i,x,y)
  $('legend').children[i].classList.toggle('active',i===active)
 })
 lengths={shoulder_span:distance(points[3],points[12]),left_sleeve:distance(points[12],mid(10,11)),right_sleeve:distance(points[3],mid(4,5)),body:distance(mid(0,2),mid(7,8))}
 warnings=data.note?[data.note]:[]
 for(const f of data.faces){
  let [a,b,d]=f.map(i=>points[i]);let area=(b[0]-a[0])*(d[1]-a[1])-(b[1]-a[1])*(d[0]-a[0])
  if(area<2)warnings.push('Kiểm tra lưới bị gập hoặc suy biến ở tam giác '+f.join(', '))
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
 points=data.alternatives[kind].map(p=>p.slice());active=-1;edited=false;draw()
}
$('choose').onclick=()=>$('file').click()
$('file').onchange=async()=>{
 let file=$('file').files[0];if(!file)return
 const id=++seq;data=null;active=-1;filename=file.name;$('dl').removeAttribute('href');$('file').value=''
 for(const k of ['save','pic','mode','reset'])$(k).disabled=true
 $('mask').removeAttribute('src');$('dl').hidden=true;g.clearRect(0,0,c.width,c.height)
 $('message').textContent='Đang đọc ảnh…';$('status').textContent='Đang tìm mốc…';$('warn').textContent='';$('info').textContent=''
 try{
  let f=new FormData();f.append('shirt',file)
  let res=await fetch('/landmarks',{method:'POST',body:f})
  const body=await res.text()
  let d
  try{d=JSON.parse(body)}catch{throw Error('HTTP '+res.status+' · Kiểm tra cửa sổ PowerShell chạy V2.')}
  if(!res.ok)throw Error(typeof d.detail==='string'?d.detail:JSON.stringify(d.detail))
  const img=new Image();img.src=d.image;await img.decode();if(id!==seq)return
  data=d;photo=img;c.width=img.width;c.height=img.height
  if(d.mask){$('mask').src=$('dl').href=d.mask;$('dl').download=filename+'_mask.png';$('dl').hidden=false}
  $('message').textContent=d.note||('Đã nhận ảnh '+c.width+' × '+c.height+' px. Kiểm tra đường viền trước khi lưu.')
  for(const k of ['save','pic','mode','reset'])$(k).disabled=false
  $('mode').value='auto';reset()
 }catch(e){if(id===seq){$('message').textContent=$('status').textContent=e.message;console.error(e)}}
}
function pos(e){const b=c.getBoundingClientRect();return [Math.min(c.width-1,Math.max(0,Math.round((e.clientX-b.left)*c.width/b.width))),Math.min(c.height-1,Math.max(0,Math.round((e.clientY-b.top)*c.height/b.height)))]}
c.onpointerdown=e=>{
 if(!data)return
 const ds=points.map(p=>distance(p,pos(e)))
 if(Math.min(...ds)>23*c.width/c.getBoundingClientRect().width)return
 active=ds.indexOf(Math.min(...ds));c.setPointerCapture(e.pointerId);draw()
}
c.onpointermove=e=>{if(active>=0){points[active]=pos(e);edited=true;draw()}}
c.onpointerup=c.onpointercancel=()=>{active=-1;draw()}
$('reset').onclick=$('mode').onchange=reset;$('mesh').onchange=draw;window.onresize=draw
function download(url,name){const a=document.createElement('a');a.href=url;a.download=filename+name;a.click()}
$('pic').onclick=()=>download(c.toDataURL(),'_landmarks.png')
$('save').onclick=()=>{
 const [ow,oh]=data.original
 const originalPoints=points.map(([x,y])=>[Math.round(x*(ow-1)/(c.width-1)),Math.round(y*(oh-1)/(c.height-1))])
 const doc={image:filename,original_width:ow,original_height:oh,original_points:originalPoints,mask_available:!!data.mask,width:c.width,height:c.height,side_convention:'viewer',sleeve:kind,mode:$('mode').value,edited,names:data.names,s:points,lengths_px:lengths,warnings}
 const url=URL.createObjectURL(new Blob([JSON.stringify(doc,null,2)],{type:'application/json'}))
 download(url,'_landmarks.json');setTimeout(()=>URL.revokeObjectURL(url),5000)
}
</script></html>"""


if __name__=='__main__':
    import uvicorn
    parser=argparse.ArgumentParser()
    parser.add_argument('--port',type=int,default=8013)
    args=parser.parse_args()
    uvicorn.run(app,host='127.0.0.1',port=args.port)
