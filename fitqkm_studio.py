from pathlib import Path
import io,base64,json,threading,time
from fastapi import FastAPI,Form,File,HTTPException
from fastapi.responses import FileResponse
from engine import *
root=Path(__file__).parent
app=FastAPI()
lock=threading.Lock()
from upper_core import WEIGHTS, upper, decode, previews, transfer, product_mask
import cv2
weights = WEIGHTS
@app.get('/')
def home(): return FileResponse(root/'studio.html', headers={'Cache-Control':'no-store'})
@app.get('/manual')
def manual(): return FileResponse(root/'index.html')
def encode(im):
    buf=io.BytesIO()
    im.save(buf,'PNG')
    return 'data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode()

def segment(im):
    return upper.predict(cv2.cvtColor(np.asarray(im.convert('RGB')), cv2.COLOR_RGB2BGR))[0]


@app.post('/analyze')
def analyze(person: bytes=File(), shirt: bytes | None=File(None)):
    with lock:
        try:
            bgr = decode(person)
            start = time.perf_counter()
            mask, score = upper.predict(bgr)
            elapsed = round((time.perf_counter()-start)*1000)
            outputs = previews(bgr, mask, score)
            if shirt:
                outputs.update(transfer(bgr, mask, decode(shirt, product=True)))
            return dict(checkpoint=WEIGHTS.relative_to(root.resolve()).as_posix(),
                        sha256=upper.sha, device=upper.label, confidence=score,
                        size=upper.size, conf=upper.conf, ms=elapsed,
                        images={k:encode(Image.fromarray(v)) for k,v in outputs.items()})
        except (ValueError, OSError, RuntimeError, ImportError, cv2.error, Image.DecompressionBombError) as e:
            raise HTTPException(400, str(e)) from e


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
                if b.convert('RGBA').getchannel('A').getextrema()[0]==255: prod=product_mask(np.asarray(b.convert('RGBA')))
                else: prod=np.ones((b.height,b.width),bool)
            out,masks,warning=compose(a,b,*pts,float(d['light']),old,prod,np.array(c.convert('RGBA'))[:,:,3]>0)
            return dict(result=encode(out),masks={k:encode(Image.fromarray(v)) for k,v in masks.items()},
                        warning=warning,ms=round(1000*(time.perf_counter()-start)))
        except (ValueError,KeyError,OSError,ImportError,RuntimeError) as e:
            raise HTTPException(400,str(e))


if __name__ == '__main__':
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8010)
    args = parser.parse_args()
    upper.load()
    print('FITQKM Studio |', WEIGHTS, upper.sha, upper.label, upper.size, upper.conf)
    uvicorn.run(app, host='127.0.0.1', port=args.port)
