# FITQKM - Ứng dụng Desktop Thử Trang Phục Ảo

FITQKM là ứng dụng desktop thử trang phục thân trên cho nam (tư thế đứng thẳng chính diện, hai tay buông tự nhiên), thực hiện cho đồ án môn Xử lý ảnh số (HCMUTE). Ứng dụng kết hợp các kỹ thuật xử lý ảnh số cổ điển với các mô hình học sâu để tách nền sản phẩm, phân tích tư thế người mặc, tổng hợp hình ảnh thử đồ 3D và bảo toàn màu sắc, họa tiết.

Hệ thống chạy offline trên máy có GPU NVIDIA (ví dụ RTX 3060 12 GB). Trên máy chỉ có CPU, người dùng vẫn chạy được nhánh xử lý ảnh cổ điển (Classic DIP) hoặc kết nối tới Kaggle GPU Worker để đẩy riêng bước CatVTON lên GPU Tesla T4 miễn phí mà vẫn giữ nguyên giao diện desktop, webcam và toàn bộ thao tác trên máy cá nhân.

## 1. Công nghệ và mô hình sử dụng

- **Giao diện desktop:** PySide6, QPainter, hệ thống màu Dark Graphite định nghĩa trong `design-system/fitqkm/tokens.json`.
- **Xử lý ảnh cổ điển:** OpenCV, SciPy, NumPy, Pillow.
- **Tách nền sản phẩm:** ResNet18-UNet 384 (tự huấn luyện) kết hợp tinh chỉnh biên Guided Filter và cơ chế dự phòng Flood Fill / LAB / GrabCut.
- **Phân vùng người và khung xương:** YOLO26s-seg huấn luyện lại trên tập dữ liệu nam tư thế chuẩn (370 ảnh) và YOLO26n-pose (17 khớp COCO).
- **Tổng hợp thử đồ 3D:** CatVTON (`mix-48k-1024`) dựa trên SD 1.5 Inpainting UNet (16 khối Self-Attention `attn1`, bỏ Text Encoder) và `sd-vae-ft-mse` chạy ở FP32.
- **Chụp ảnh đầu vào có điều kiện:** OpenCV VideoCapture kết hợp YOLO26n-pose kiểm tra tư thế trực tiếp theo khung người phác họa kiểu FaceID.
- **Kết nối GPU từ xa (tùy chọn):** `ThreadingHTTPServer` (thư viện chuẩn Python) và Cloudflare Quick Tunnel (`trycloudflare.com`), truyền ảnh và mặt nạ bằng PNG không nén mất dữ liệu.

## 2. Quy trình xử lý (Workflow)

### Sơ đồ tổng quát

```text
Ảnh người mẫu (tải lên hoặc chụp webcam có điều kiện) + Ảnh sản phẩm
  |
  +-> 1. Đọc ảnh, sửa hướng EXIF, chuẩn hóa kích thước (<= 1000 px)
  |
  +-> 2. Phân vùng sản phẩm (6 chế độ: Hybrid, U-Net, Auto, Flood, LAB, GrabCut)
  |
  +-> 3. Phân tích ngữ nghĩa áo: nhận diện kiểu áo/tay (gile, ngắn tay, dài tay),
  |      tìm 13 điểm mốc và đường cổ trước (RGB + Mask), chọn chế độ Replace hoặc Layer
  |
  +-> 4. Phân tích người mẫu: lấy 17 khớp xương (YOLO26n-pose), kiểm tra tư thế hợp lệ,
  |      tách áo đang mặc (Male YOLO26s-seg + Guided Filter), lấy mẫu màu da và vùng bảo vệ
  |
  +-> 5. Tổng hợp thử đồ (2 nhánh)
  |      |-- [Luồng mặc định] CatVTON Hybrid (Local GPU hoặc Kaggle GPU Worker)
  |      |     Dựng Smart Agnostic Mask -> CatVTON Full-Frame 768x1024 (DDIM)
  |      |     -> DIP Post-Guard khóa vùng bảo vệ -> Tách lại áo 3D bằng YOLO
  |      |     -> Bảo toàn màu Adaptive CIELAB -> Tăng nét logo 3D tại chỗ
  |      |
  |      |-- [Nhánh đối chứng / CPU] Classic DIP (xử lý ảnh 2D)
  |            Biến dạng 2D (Piecewise Affine / TPS / Affine / Similarity)
  |            -> 10 mặt nạ che khuất -> Inpainting vùng lộ (Skin-Aware Hybrid / Telea / NS)
  |            -> Ghép ảnh và hài hòa sáng CIELAB (Edge-Aware / Multiband / Poisson...)
  |
  +-> 6. Đánh giá độ phù hợp trực quan (Visual Fit 0-100) và hiển thị / lưu kết quả
```

### Luồng tối ưu nhất (mặc định)

Khi người dùng bấm Chạy thử đồ mà không đổi cấu hình, hệ thống chạy theo chuỗi đã cho kết quả ổn định nhất trong thực nghiệm:

1. **Đầu vào:** Ảnh người mẫu chuẩn tư thế (có thể chụp trực tiếp bằng cửa sổ webcam khung phác họa kiểu FaceID, mặc định tự cắt dọc 3:4 và khóa chụp khi tư thế chưa đạt).
2. **Tách nền áo (`hybrid`):** Chạy `ResNet18-UNet 384`, tinh chỉnh biên bằng Guided Filter băng hẹp và kiểm tra chất lượng không cần nhãn (Q-score); chỉ tự chuyển sang Flood Fill/Auto nếu mask bất thường.
3. **Hiểu kiểu áo và chế độ mặc (`wear_mode = auto`):** Tự phân biệt gile/vest/blazer để bật Layer Mode (giữ cổ áo trong và khóa cứng hai cánh tay tránh mọc tay giả); các áo còn lại chạy Replace Mode (tự xóa ống tay dài theo trục tâm cẳng tay khi đổi sang áo ngắn tay).
4. **Sinh ảnh 3D (`catvton`, `fast`):** Chạy CatVTON Full-Frame 768x1024 với 20 bước DDIM, CFG 2.5, `sd-vae-ft-mse` FP32 trên Smart Agnostic Mask.
5. **Hậu xử lý DIP:**
   - DIP Post-Guard hòa trộn mềm bên trong vùng mặt nạ và gán cứng lại pixel gốc ở mặt, tóc, bàn tay, vùng bảo vệ thủ công (`protected_max_abs_diff = 0`).
   - Chạy lại Male YOLO26s-seg (~20 ms) trên ảnh vừa sinh để lấy đúng mặt nạ áo 3D, sau đó chạy `adaptive_cielab` kéo màu vải về đúng màu sản phẩm mà vẫn giữ nguyên nếp gấp.
   - Áp dụng bảo toàn logo/chữ: tăng nét tại chỗ bằng Unsharp Mask trên kênh L* cho logo 3D đã sinh (không dán đè 2D gây bóng ma), chỉ khôi phục emblem nhỏ khi bị xóa hẳn qua 4 cổng kiểm tra; tự bỏ qua áo caro và họa tiết phủ toàn thân.

### Các chức năng chính trên giao diện

- **Studio Thử đồ:** Rèm kéo Trước-Sau (giữ phím Space để xem nhanh ảnh gốc), phóng to/kéo mượt 60 FPS, ghim Bản A để so sánh song song A/B đồng bộ zoom và xuất ảnh ghép `[Gốc | A | B]`.
- **Chụp ảnh người mẫu có điều kiện:** Khung phác họa người đứng thẳng, viền đỏ khi sai tư thế kèm hướng dẫn chỉnh cụ thể, viền xanh chạy đầy khi lọt khung và đúng tư thế; có công tắc chuyển giữa tự động chụp (giữ yên 1,8 giây) và chụp thủ công.
- **Kiểm tra Người mẫu và Sản phẩm:** Hai tab riêng hiển thị 6 khung trung gian đồng bộ zoom để kiểm chứng phân vùng độc lập.
- **Chỉnh tay và tích lũy dữ liệu:** Cọ/đa giác sửa mask người, mask áo, vùng bảo vệ thủ công và kéo thả 17 khớp xương (tinh chỉnh từng 1 px); có thể lưu nhãn chỉnh tay (kèm SHA-256) vào `datasets/human_feedback/` để tái huấn luyện.
- **Chế độ Nghiên cứu:** Mở bảng tham số đầy đủ (bước DDIM, seed, Full-Frame/ROI, 4 thuật toán Warp, 3 Inpaint, 7 Composite, 5 Color Preserve, tỷ lệ rộng/dài) và dải ảnh mặt nạ trung gian.

## 3. Liên kết kiến trúc xử lý ảnh 3 tầng

Toàn bộ các kỹ thuật xử lý ảnh số trong dự án được tổ chức thành 3 tầng rõ ràng:

- **Tầng thấp (Low-level):** Chuẩn hóa EXIF, nội suy ảnh (LANCZOS, Bilinear, Nearest), premultiplied alpha, chuyển đổi không gian màu (RGB, CIELAB, YCrCb, HSV), lọc Gaussian, lọc bảo toàn biên Guided Filter, Unsharp Masking, hài hòa độ sáng CIELAB, Laplacian Pyramid (Multi-band Blending).
- **Tầng trung (Mid-level):** Xử lý hình thái học (Erosion, Dilation, Opening, Closing, Connected Components, Boundary Extraction, Region Filling có điều kiện), Distance Transform, đạo hàm biên Sobel, quy hoạch động tìm đường bao và đáy cổ trước, phân vùng cổ điển (Flood Fill, LAB Thresholding, GrabCut), phân vùng học sâu (ResNet18-UNet, Male YOLO26s-seg), trích xuất đặc trưng hình dạng và đối sánh điểm ORB.
- **Tầng cao (High-level):** Ước lượng khung xương 17 khớp (YOLO26n-pose), kiểm định tư thế đứng thẳng chính diện, phân tích ngữ nghĩa trang phục (Replace Mode và Layer Mode), tổng hợp thử đồ 3D có điều kiện (CatVTON), đánh giá độ phù hợp trực quan (Visual Fit).

## 4. Cấu trúc mã nguồn

```text
FITQKM/
├── desktop.py                       # Khởi chạy PySide6 Studio và CLI (--tryon)
├── kaggle_catvton_server.py         # Server GPU CatVTON chạy trên Kaggle + Cloudflare Tunnel
├── processing.py                    # Đọc ảnh, phân vùng người và sản phẩm
├── upper_core.py                    # Suy luận Male YOLO26s-seg
├── mask_refine.py                   # Tinh chỉnh biên Narrow-band Morphology + Guided Filter
├── product_model.py                 # Kiến trúc và suy luận ResNet18-UNet 384
├── product_seg.py                   # Flood Fill, LAB, GrabCut, refine và chấm điểm Q-score
├── core/
│   ├── controller.py                # Điều phối toàn bộ pipeline thử đồ
│   ├── feedback_dataset.py          # Lưu mẫu chỉnh tay vào datasets/human_feedback/
│   ├── garment_analysis/semantics.py# Phân loại mù kiểu áo/gile và tìm đáy cổ trước
│   ├── human_analysis/
│   │   ├── body.py                  # YOLO26n-pose, kiểm định tư thế, mẫu da và Body Anchors
│   │   └── capture_guide.py         # Khung phác họa đứng thẳng và kiểm định chụp webcam
│   ├── warping/
│   │   ├── align.py                 # 4 thuật toán biến dạng 2D (Similarity, Affine, Piecewise, TPS)
│   │   └── catvton_engine.py        # CatVTON local, client Remote Kaggle, Smart Agnostic Mask
│   ├── occlusion/masks.py           # 10 mặt nạ trung gian cho Replace và Layer Mode
│   ├── inpainting/restore.py        # Telea, Navier-Stokes và Skin-Aware Hybrid
│   ├── compositing/
│   │   ├── blend.py                 # 7 phương pháp ghép ảnh và hài hòa sáng CIELAB
│   │   ├── color_preserve.py        # 5 phương pháp bảo toàn màu theo CIEDE2000
│   │   └── detail_preserve.py       # Bảo toàn logo và hình in không bóng ma
│   ├── evaluation/
│   │   ├── visual_fit.py            # Tính điểm trực quan 0-100 (7 trọng số)
│   │   └── fidelity_metrics.py      # Đo CIEDE2000, SSIM, ORB, Edge Retention, Gile Sleeve Leak
│   └── ui_qt/                       # Giao diện PySide6 (main_window, stage, editors, camera_capture, theme)
├── train_product.py / evaluate_product.py / product_dataset.py / product_labeler.py
├── upper_train.py / prepare_upper_male.py
└── tests/test_tryon_pipeline.py, test_processing.py, test_product.py, test_product_stage2b.py
```

## 5. Kết quả thực nghiệm

### So sánh Classic DIP (xử lý ảnh 2D), CatVTON thuần và CatVTON Hybrid (mặc định)

| Tiêu chí | Classic DIP (2D cổ điển) | CatVTON thuần (chưa tối ưu DIP) | CatVTON Hybrid (luồng mặc định FITQKM) |
|---|---|---|---|
| Nếp gấp vải 3D và đổ bóng | Phẳng 2D, chỉ điều biến sáng L* nhẹ | Tự nhiên, sinh nếp rủ 3D tốt | Tự nhiên, giữ nguyên nếp rủ 3D |
| Đổi áo dài tay sang ngắn tay | Tái tạo da trụ Lambertian + Telea, dễ lộ vết ghép khi vùng hở rộng | Hay sót cổ tay áo cũ hoặc sinh tay lơ lửng | Sạch tay trần 90,3% (28/31 ca) nhờ dò trục tâm cẳng tay |
| Ghép áo Gile (không tay) | Giữ áo trong bằng cắt mặt nạ 2D | 0% đạt (100% bị mọc thêm tay áo giả) | 87,5% đạt (100% trên 7/7 ca Layer Mode, 0% tay giả) |
| Sai lệch màu vải (trung vị $\Delta E_{00}$) | 0,27 (trên 837 cặp thử nghiệm) | 23,04 (áo phông trơn lệch 21,49) | 1,48 (áo phông trơn còn 1,17) |
| Bảo toàn chữ và logo | Phụ thuộc lưới warp 2D, dễ méo | Bị mềm/nhòe chữ do nén VAE 8x (Edge Retention 0,371) | Edge Retention 0,888 (+139%), 0% bóng ma (58/58 ca) |
| Bảo toàn mặt, tóc, bàn tay | Sai khác pixel bằng 0 | Có thể biến đổi nhẹ do qua VAE | Sai khác pixel bằng 0 trên 100% (58/58 ca) |
| Tốc độ xử lý | Khoảng 1,5 giây | Khoảng 19-25 giây (RTX 3060) | 22-30 giây (RTX 3060) / 35-50 giây (Kaggle T4) |
| Yêu cầu phần cứng | Chạy được trên CPU (~155 MB VRAM) | Cần GPU (~4,8 GB VRAM) | Cần GPU local hoặc Kaggle T4 (~4,9 GB VRAM) |

### Một số chỉ số thành phần khác

- **Phân vùng sản phẩm (`ResNet18-UNet 384 + Guided Filter`):** Mean IoU 99,24%, Min IoU 97,93%, Boundary F1 97,00% trên 10 ảnh Pilot (ca áo trắng nền xám `tshirt_011.jpg` tăng từ 26,72% lên 97,93% IoU; trong khi Flood Fill chỉ đạt Min IoU 7,08% và GrabCut 1,57%).
- **Phân vùng người mẫu nam (`Male Strict-Pose YOLO26s-seg`):** Trên 55 ảnh test độc lập, Strict Mean IoU tăng từ 91,43% lên 97,05%, Min IoU từ 0,00% lên 93,30%, Mask mAP50-95 đạt 99,3% với thời gian suy luận 14,1 ms.
- **Biến dạng hình học 2D (nhánh Classic DIP):** `piecewise_affine` đạt NME 0,0065, tỷ lệ gập Jacobian 0,46% (giảm 33 lần so với TPS cũ) và độ kéo giãn 1,027.
- **Kiểm thử tự động:** 43/43 bài kiểm thử đơn vị và tích hợp đạt yêu cầu.

## 6. Hướng dẫn cài đặt và chạy dự án

### 6.1. Cài đặt môi trường trên máy Windows mới (Python 3.11)

```powershell
git clone https://github.com/khoalkopwk-ship-it/FITQKM.git
cd FITQKM
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

Nếu máy có GPU NVIDIA (chạy offline hoàn toàn):

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Nếu máy không có GPU NVIDIA (chạy Classic DIP trên CPU hoặc kết nối Kaggle GPU Worker):

```powershell
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install numpy scipy pillow opencv-python ultralytics psutil diffusers accelerate safetensors huggingface_hub PySide6
```

Trường hợp sao chép nguyên thư mục dự án kèm `.venv` từ máy khác sang, cần cập nhật lại đường dẫn Python 3.11 trong `.venv\pyvenv.cfg` và `VIRTUAL_ENV` trong `.venv\Scripts\activate.bat` theo đúng máy hiện tại.

### 6.2. Chạy offline trên máy local

```powershell
# Mở ứng dụng Desktop Studio
.\.venv\Scripts\python.exe desktop.py

# Chạy thử đồ qua dòng lệnh (luồng mặc định CatVTON Hybrid, cần GPU và models/pretrained/catvton/)
.\.venv\Scripts\python.exe desktop.py --tryon `
    --person datasets\garment_fidelity_test\persons\person_11_MEN-Shirts_Polos-id_00001866-07_4_full.jpg `
    --product datasets\garment_fidelity_test\products\01_vest\01_vest_005.jpg `
    --out evaluation_runs

# Chạy nhánh Classic DIP (~1,5 giây, dùng được trên CPU)
.\.venv\Scripts\python.exe desktop.py --tryon --engine classic_dip `
    --person datasets\garment_fidelity_test\persons\person_11_MEN-Shirts_Polos-id_00001866-07_4_full.jpg `
    --product datasets\garment_fidelity_test\products\01_vest\01_vest_005.jpg `
    --out evaluation_runs

# Chạy toàn bộ 43 bài kiểm thử
.\.venv\Scripts\python.exe -m unittest -v test_product test_processing test_product_stage2b tests.test_tryon_pipeline
```

### 6.3. Chạy kết hợp với Kaggle GPU Worker (dành cho máy không có GPU rời)

Trên **Kaggle Notebook**:
1. Tạo Notebook mới, vào **Settings** chọn Accelerator là `GPU T4 x2` (hoặc `P100`), bật **Internet** và đặt **Persistence** là `Files only` để giữ lại trọng số CatVTON (~3,8 GB) cho các lần chạy sau.
2. Chạy cell sau (dùng chung cho cả lần đầu lẫn mọi lần khởi động lại sau này):

```python
import os
if not os.path.isdir("/kaggle/working/FITQKM/.git"):
    !git clone https://github.com/khoalkopwk-ship-it/FITQKM.git /kaggle/working/FITQKM
%cd /kaggle/working/FITQKM
!git pull
!pip install -q ultralytics diffusers accelerate safetensors huggingface_hub
!python kaggle_catvton_server.py --download-weights --tunnel cloudflare
```

3. Chờ màn hình in ra đường link công khai dạng `https://xxxx.trycloudflare.com` và giữ nguyên tab Kaggle đang chạy.

Trên **máy Windows**:
1. Mở ứng dụng bằng lệnh `.\.venv\Scripts\python.exe desktop.py`.
2. Dán đường link `trycloudflare.com` mới của phiên Kaggle vào ô **Kaggle GPU Worker** ở cột bên phải rồi bấm **Kết nối**. Khi trạng thái chuyển sang `Kết nối OK · Tesla T4`, sử dụng mọi tính năng (kể cả chụp webcam FaceID) như bình thường.
3. Để chạy lại ở các phiên sau, máy Windows không cần cài đặt gì thêm; chỉ cần chạy lại cell trên Kaggle để lấy đường link mới rồi dán vào ứng dụng. Nếu chạy trên máy có GPU rời, để trống ô URL để quay về chế độ offline hoàn toàn.

## 7. Phạm vi và giới hạn

- Hệ thống được tối ưu cho ảnh người mẫu nam đứng thẳng chính diện, hai tay buông xuôi tự nhiên; các tư thế xoay ngang, khoanh tay hoặc nhiều người trong khung sẽ bị bộ kiểm định cảnh báo hoặc từ chối.
- Điểm `Visual Fit (0-100)` chỉ phản ánh mức độ hài hòa trực quan của ảnh ghép 2D, không dùng để kết luận kích cỡ vật lý (S/M/L/XL).
