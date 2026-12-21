from pathlib import Path
import io,base64,json,threading,time
from fastapi import FastAPI,Form,File,HTTPException
from fastapi.responses import FileResponse
from engine import *
root=Path(__file__).parent
app=FastAPI()
lock=threading.Lock()
model=None
weights=root/'best.pt'
@app.get('/')
def home(): return FileResponse(root/'index.html')
def encode(im):
    buf=io.BytesIO()
    im.save(buf,'PNG')
    return 'data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode()

def segment(im):
    global model
    from ultralytics import YOLO
    if model is None:
        model=YOLO(str(weights))
    if model.task!='segment' or model.names!={0:'upper'}:
        raise ValueError('Cần checkpoint segmentation một lớp upper.')
    r=model.predict(im.convert('RGB'),imgsz=512,retina_masks=True,verbose=False,conf=.35)[0]
    if r.masks is None or len(r.masks.data)!=1:
        raise ValueError('YOLO cần nhận đúng một áo. Chọn chế độ mốc để chỉnh tay.')
    return r.masks.data[0].cpu().numpy()>.5

@app.post('/fit')
def fit(person:bytes=File(),shirt:bytes=File(),protect:bytes=File(),params:str=Form()):
    with lock:
        start=time.perf_counter()
        try:
            def read(data):
                im=Image.open(io.BytesIO(data))
                if max(im.size)>960 or min(im.size)<32: raise ValueError('Kích thước không hợp lệ.')
                return im
            a,b,c=map(read,[person,shirt,protect])
            d=json.loads(params)
            pts=[]
            for name,n,im in [('p',16,a),('s',13,b),('t',13,a)]:
                v=np.array(d[name],float)
                if v.shape!=(n,2) or not np.isfinite(v).all(): raise ValueError('Thiếu mốc.')
                pts.append(np.clip(v,0,np.array(im.size)-1))
            old=prod=None
            if d['auto']:
                if not weights.exists(): raise ValueError('Chưa có best.pt. Bỏ chọn YOLO để dùng mốc.')
                old=segment(a)
                if b.convert('RGBA').getchannel('A').getextrema()[0]==255: prod=segment(b)
                else: prod=np.ones((b.height,b.width),bool)
            out,masks,warning=compose(a,b,*pts,float(d['light']),old,prod,np.array(c.convert('RGBA'))[:,:,3]>0)
            return dict(result=encode(out),masks={k:encode(Image.fromarray(v)) for k,v in masks.items()},
                        warning=warning,ms=round(1000*(time.perf_counter()-start)))
        except (ValueError,KeyError,OSError,ImportError,RuntimeError) as e:
            raise HTTPException(400,str(e))
