"""Compare the live FastAPI inference route against the repository's saved masks."""
import base64
import cv2
import numpy as np
from fastapi.testclient import TestClient
from fitqkm_studio import app
from upper_core import ROOT


def main():
    client = TestClient(app)
    scores = []
    for path in sorted((ROOT/'real_test/input').glob('*')):
        if path.suffix.lower() not in {'.jpg','.jpeg','.png','.webp'}:
            continue
        ref = ROOT/'real_test/masks'/(path.name+'_mask.png')
        res = client.post('/analyze',files={'person':(path.name,path.read_bytes())})
        data = res.json()
        if res.status_code != 200:
            print(path.name, data.get('detail'))
            if ref.exists() or 'Phát hiện' not in str(data.get('detail')):
                res.raise_for_status()
            continue
        print(path.name, round(data['confidence'],5), end=' ')
        if not ref.exists():
            print('Chưa có mask chuẩn so sánh')
            continue
        raw = base64.b64decode(data['images']['mask'].split(',')[1])
        a = cv2.imdecode(np.frombuffer(raw,np.uint8),0)>0
        b = cv2.imdecode(np.frombuffer(ref.read_bytes(),np.uint8),0)>0
        score = (a&b).sum()/(a|b).sum()
        print('IoU',round(score,6))
        scores.append(score)
    if not scores:
        raise SystemExit('Không có cặp mask để so sánh.')
    print('N',len(scores),'Mean IoU',np.mean(scores),'min',min(scores),'exact',scores.count(1))
    if min(scores)<.98:
        raise SystemExit('Kiểm tra lại khác biệt giữa web và mask đã lưu.')


if __name__ == '__main__':
    main()
