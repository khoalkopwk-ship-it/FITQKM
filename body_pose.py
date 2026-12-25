"""FITQKM stage 3.1: inspect COCO upper-body joints on original images."""
import argparse
import csv
from datetime import datetime
from html import escape
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
NAMES = ['left_shoulder','right_shoulder','left_elbow','right_elbow',
         'left_wrist','right_wrist','left_hip','right_hip']
LABELS = ['Vai trái','Vai phải','Khuỷu trái','Khuỷu phải',
          'Cổ tay trái','Cổ tay phải','Hông trái','Hông phải']
EDGES = [(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12)]


def read(path, mode):
    data = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8),mode)
    if data is None:
        raise ValueError('Không đọc được '+path.name)
    return data


def draw(image, points, mask=None):
    out = image.copy()
    width = max(2,round(min(image.shape[:2])/350))
    if mask is not None:
        contours = cv2.findContours(mask.astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]
        cv2.drawContours(out, contours, -1, (0,235,255), width)
    pos = {v['id']:(round(v['x']),round(v['y'])) for v in points.values() if v['ok']}
    for i,j in EDGES:
        if i in pos and j in pos:
            for color,thickness in [((33,33,33),width+2),((100,255,100),width)]:
                cv2.line(out,pos[i],pos[j],color,thickness,cv2.LINE_AA)
    for i,(x,y) in pos.items():
        cv2.circle(out,(x,y),width*3,(255,255,255),-1)
        cv2.circle(out,(x,y),width*2,(255,110,0) if i%2 else (30,75,255),-1)
        pt=(max(0,min(x+4*width,out.shape[1]-14*width)),max(8*width,y-2*width))
        for color,t in [((0,0,0),width+2),((255,255,255),max(1,width-1))]:
            cv2.putText(out,str(i),pt,cv2.FONT_HERSHEY_SIMPLEX,width*.25,color,t,cv2.LINE_AA)
    return out


def analyze(result, size, threshold):
    h,w = size
    n = len(result.boxes)
    info = dict(width=w,height=h,people=n,points={},lengths_px={},issues=[])
    if n != 1:
        info['issues'].append(f'Phát hiện {n} người, cần đúng một người')
        return info
    k = result.keypoints
    if k is None or k.conf is None or k.xy.shape[1]!=17:
        raise ValueError('Cần checkpoint pose COCO 17 điểm có confidence.')
    xy = k.xy[0].cpu().numpy()
    scores = k.conf[0].cpu().numpy()
    info['person_confidence'] = float(result.boxes.conf[0])
    for i,name in enumerate(NAMES,5):
        x,y,c = map(float,(*xy[i],scores[i]))
        valid = bool(0<=x<w and 0<=y<h and (x or y) and threshold<=c<=1)
        info['points'][name] = dict(id=i,x=x,y=y,confidence=c,ok=valid)
        if not valid:
            info['issues'].append(LABELS[i-5]+' thiếu hoặc độ tin cậy thấp')
    if info['issues']:
        return info
    dist = lambda i,j: float(np.linalg.norm(xy[i]-xy[j]))
    span = dist(5,6)
    lengths = info['lengths_px']
    lengths['shoulders'] = span
    if span < 1 or xy[11:13,1].mean()<=xy[5:7,1].mean():
        info['issues'].append('Kiểm tra vị trí vai và hông')
    for side,i in [('left',5),('right',6)]:
        lengths[side+'_upper_arm'] = dist(i,i+2)
        lengths[side+'_forearm'] = dist(i+2,i+4)
        lengths[side+'_arm'] = dist(i,i+2)+dist(i+2,i+4)
        if min(dist(i,i+2),dist(i+2,i+4)) < 1 or not xy[i,1]<xy[i+2,1]<xy[i+4,1]:
            info['issues'].append('Kiểm tra tư thế tay '+('trái' if i==5 else 'phải'))
    if (xy[5,0]-xy[6,0])*(xy[9,0]-xy[10,0])<=0:
        info['issues'].append('Hai tay có thể bắt chéo')
    return info


def overlay_mask(path, image, args):
    if args.refinement:
        p = args.refinement/path.name/'refined.png'
        if not p.is_file():
            return None, 'Thiếu refined.png trong lần chạy đã chọn'
        mask = read(p,0)>=128
        source = str(p)
    else:
        p = ROOT/'real_test'/'masks'/(path.name+'_mask.png')
        if not p.is_file():
            return None, 'Thiếu mask YOLO'
        from mask_refine import refine_mask
        mask,_ = refine_mask(image,read(p,0)>=128,args.radius)
        source = 'mask_refine.py / radius '+str(args.radius or 'auto')
    if image.shape[:2]!=mask.shape or not mask.any() or mask.all():
        raise ValueError('Mask không hợp lệ hoặc sai kích thước')
    return mask,source


def report(out, rows):
    cards=[]
    for folder,d in rows:
        tag=d['status']
        pts=''.join(f"<tr><td>{i+5} · {LABELS[i]}</td><td>{p['x']:.0f}, {p['y']:.0f}</td><td>{p['confidence']:.3f}</td></tr>"
                    for i,p in enumerate(d['points'].values()))
        img=f'<a href="{folder}/pose.png"><img loading="lazy" src="{folder}/pose.png" alt="Các khớp"></a>' if (out/folder/'pose.png').is_file() else ''
        cards.append(f"""<article data-state="{tag}">{img}<section>
        <b>{tag}</b><h3>{escape(d['image'])}</h3>
        <p>{escape(' · '.join(d['issues']) or 'Đủ mốc theo điều kiện ban đầu. Hãy kiểm tra bằng mắt.')}</p>
        <p>{escape(d['mask_source'])}</p>
        <table><tr><th>Khớp</th><th>x, y (px)</th><th>Điểm</th></tr>{pts}</table>
        <p><a href="{folder}/pose.json">Xem tọa độ JSON</a></p></section></article>""")
    (out/'index.html').write_text("""<!doctype html><html lang="vi"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1"><title>FITQKM · Kiểm tra tư thế</title>
    <style>body{font:16px/1.5 system-ui;background:#f4f6f2;color:#133d36;max-width:1060px;margin:24px auto;padding:14px}
    article{display:grid;grid-template-columns:1fr 1fr;gap:20px;background:white;padding:20px;border-radius:16px;margin:18px 0}
    article[hidden]{display:none}article[data-state=REVIEW] b{color:#ba4516}img{width:100%;max-height:660px;object-fit:contain}
    section{min-width:0;overflow-wrap:anywhere}table{width:100%;text-align:left}td{padding:5px;border-bottom:1px solid #ddd}a{color:teal}
    @media(max-width:700px){article{grid-template-columns:1fr}}</style>
    <h1>FITQKM · Kiểm tra tư thế</h1><p>Trái và phải theo người mẫu. Chấm xanh dương là bên trái, đỏ là bên phải.
    Đường vàng là biên áo đã tinh chỉnh nếu có. Nhấn ảnh để xem kích thước gốc.</p>
    <label><input type="checkbox" onchange="document.querySelectorAll('article').forEach(a=>a.hidden=this.checked && a.dataset.state==='OK')"> Chỉ xem ảnh cần kiểm tra</label>
    · <a href="summary.csv">Bảng tổng hợp</a>""" + ''.join(cards)+'</html>',encoding='utf-8')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--name',default='')
    p.add_argument('--weights',type=Path,default=ROOT/'yolo26n-pose.pt')
    p.add_argument('--size',type=int,default=640)
    p.add_argument('--min-kpt',type=float,default=.5)
    g=p.add_mutually_exclusive_group()
    g.add_argument('--radius',type=int,choices=[1,2,3])
    g.add_argument('--refinement',type=Path)
    args=p.parse_args()
    inputs=ROOT/'real_test/input'
    files=sorted(f for f in inputs.glob('*') if f.suffix.lower() in {'.png','.jpg','.jpeg','.webp'} and args.name.lower() in f.name.lower())
    if not files: p.error('Không tìm thấy ảnh phù hợp trong real_test/input.')
    if args.refinement and not args.refinement.is_dir(): p.error('Sai thư mục refinement.')
    if not 0<args.min_kpt<=1 or args.size<=0: p.error('Kiểm tra --min-kpt và --size.')
    import torch
    from ultralytics import YOLO
    import os
    args.weights=args.weights.resolve()
    os.chdir(ROOT)
    if not args.weights.is_file() and args.weights!=ROOT/'yolo26n-pose.pt':
        p.error('Không tìm thấy checkpoint Pose.')
    model=YOLO(str(args.weights) if args.weights.is_file() else 'yolo26n-pose.pt')
    if model.task!='pose': p.error('Cần trọng số Pose. Giữ best.pt riêng cho phân vùng.')
    device=0 if torch.cuda.is_available() else 'cpu'
    print('Device:',torch.cuda.get_device_name(0) if device==0 else 'CPU')
    out=ROOT/'real_test/pose'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    rows=[]
    for number,path in enumerate(files,1):
        folder=out/f'{number:03}'
        folder.mkdir()
        d=dict(points={},issues=[],mask_source='',people=0)
        try:
            image=read(path,cv2.IMREAD_COLOR)
            result=model.predict(image,device=device,imgsz=args.size,conf=.35,verbose=False)[0]
            d=analyze(result,image.shape[:2],args.min_kpt)
            try:
                mask,d['mask_source']=overlay_mask(path,image,args)
                if mask is None: d['issues'].append(d['mask_source'])
            except (OSError,ValueError,cv2.error,ImportError) as e:
                mask=None
                d['issues'].append(str(e))
            ok,png=cv2.imencode('.png',draw(image,d['points'],mask))
            if not ok: raise ValueError('Không tạo được PNG')
            png.tofile(str(folder/'pose.png'))
        except (OSError,RuntimeError,ValueError,cv2.error) as e:
            d['issues'].append(str(e))
        d.update(image=path.name,model=args.weights.name,min_kpt=args.min_kpt,imgsz=args.size,
                 status='REVIEW' if d['issues'] else 'OK')
        (folder/'pose.json').write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')
        print(folder.name,path.name,d['status'],*d['issues'])
        rows.append((folder.name,d))
    with (out/'summary.csv').open('w',newline='',encoding='utf-8-sig') as fp:
        w=csv.writer(fp)
        w.writerow(['folder','image','status','people','valid_points','issues'])
        for f,d in rows:
            w.writerow([f,d['image'],d['status'],d['people'],sum(j['ok'] for j in d['points'].values()),' | '.join(d['issues'])])
    report(out,rows)
    print('OK:',sum(d['status']=='OK' for _,d in rows),'/',len(rows))
    print(out/'index.html')


if __name__=='__main__':
    main()
