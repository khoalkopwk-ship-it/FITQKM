"""Optional local launcher. Uses original ThuAo web app, no file replacement."""
import argparse
from pathlib import Path
import app
import uvicorn

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--size',type=int,default=192)
    p.add_argument('--port',type=int,default=8000)
    args=p.parse_args()
    app.weights=Path(__file__).resolve().with_name('upper_pilot.pt')
    def segment(im):
        from ultralytics import YOLO
        if app.model is None:
            app.model=YOLO(str(app.weights))
        r=app.model.predict(im.convert('RGB'),imgsz=args.size,retina_masks=True,conf=.35,verbose=False)[0]
        if r.masks is None or len(r.masks.data)!=1:
            raise ValueError('Chưa xác định được đúng một áo. Dùng ảnh chính diện và PNG sản phẩm tách nền hoặc chỉnh mốc thủ công.')
        return r.masks.data[0].cpu().numpy()>.5
    app.segment=segment
    uvicorn.run(app.app,host='127.0.0.1',port=args.port)
