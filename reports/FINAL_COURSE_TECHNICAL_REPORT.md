# BÁO CÁO KỸ THUẬT TỔNG HỢP ĐỒ ÁN MÔN HỌC XỬ LÝ ẢNH SỐ (HCMUTE)
## DỰ ÁN FITQKM — ỨNG DỤNG DESKTOP THỬ TRANG PHỤC ẢO OFFLINE (VIRTUAL TRY-ON)

- **Trường**: Đại học Sư phạm Kỹ thuật TP.HCM (**HCMUTE**) — Môn học **Xử lý ảnh số (Digital Image Processing)**
- **Kiến trúc sản phẩm**: Ứng dụng **Desktop Native (Tkinter)** hoạt động **100% offline** (không dùng FastAPI/web frontend)
- **Phạm vi bài toán**: Thử trang phục thân trên nam (13 nhóm áo: áo thun cổ tròn/V/oversize/tay ngắn/tay dài, polo, sơ mi, áo len, hoodie, vest/blazer, gile, áo khoác khóa kéo, áo ba lỗ) trên ảnh người mẫu đứng thẳng chính diện, hai tay buông tự nhiên.
- **Môi trường & Phần cứng thực nghiệm**: Windows, Python `3.11.9`, PyTorch CUDA, GPU **NVIDIA GeForce RTX 3060 12 GB VRAM**, RAM ~11 GB, OpenCV, SciPy, Ultralytics, Diffusers (`local_files_only=True`).

---

## CHƯƠNG 1. KIẾN TRÚC TỔNG THỂ VÀ WORKFLOW HỆ THỐNG

### 1.1. Sơ đồ luồng xử lý End-to-End (Hybrid DIP + Deep Learning)

```mermaid
flowchart TD
    A["Ảnh người mẫu (RGB)"] --> B["Stage 4: YOLO26n-pose + Pose Validator"]
    B -->|"Vi phạm tư thế"| B_ERR["Cảnh báo / Từ chối rõ ràng"]
    B -->|"Hợp lệ"| C["Male YOLO26s-seg (97.05% IoU) + Guided Refine"]
    C --> D["Phân tích cơ thể: Skin/Face/Hair/Hands + Body Anchors (width/length)"]

    P["Ảnh sản phẩm phẳng (RGBA)"] --> E["Stage 2C: Product Seg (Hybrid ResNet18-UNet 384 + Refine + Quality Q)"]
    E --> F["Stage 3: Garment Semantics (Nhận diện mù Gile/Short/Long + RGB Front Neckline)"]
    E --> G["Detail Detector (Lõi thân áo: tách Logo cục bộ vs Họa tiết toàn áo)"]

    D --> H{"Chọn Engine thử đồ"}
    F --> H
    G --> H

    H -->|"Luồng TỐI ƯU: CatVTON Offline"| I1["Smart Agnostic Mask (Replace vs Gile Torso Arm-Lock)"]
    I1 --> I2["CatVTON Full-Frame 768x1024 (mix-48k-1024 + SD-VAE-ft-mse FP32)"]
    I2 --> I3["DIP Post-Guard (khóa 0px sai lệch mặt/tóc/tay)"]
    I3 --> I4["Male YOLO26s-seg trên ảnh sinh -> synth_cloth_mask 3D"]
    I4 --> I5["Adaptive CIELAB Color Preserve (neo ΔE2000 theo sản phẩm gốc)"]
    I5 --> I6["Artifact-Free Logo/Detail Preserve (3D Unsharp / Safe Compact Emblem)"]

    H -->|"Luồng BASELINE: Classic DIP (~1.5s)"| J1["Geometric Warping (Piecewise Affine / TPS / Affine / Similarity)"]
    J1 --> J2["10 Intermediate Masks (Replace vs Layer)"]
    J2 --> J3["Inpainting (Skin-Aware Hybrid / Telea / Navier-Stokes)"]
    J3 --> J4["Compositing (Edge-Aware + CIELAB Lighting + Color Preserve)"]

    I6 --> K["Stage 8: Visual Fit Score (0-100) + Lưu kết quả / Hiển thị Desktop"]
    J4 --> K
```

### 1.2. Cấu trúc tổ chức mã nguồn sau tinh gọn
Toàn bộ phần mã legacy web/FastAPI (`app.py`, các hàm `decode/transfer/inspect_person` trong `upper_core.py`, `benchmark_product.py`) đã được loại bỏ hoàn toàn; mã nguồn sạch gồm **36 file Python** chia 4 lớp rõ ràng:
1. **Lớp Giao diện & Điều phối**: `desktop.py` (Tkinter User/Research Mode + CLI `--tryon`), `core/controller.py` (`TryOnController`, `TryOnConfig`).
2. **Lớp Phân vùng (Stage 2C & Person Seg)**: `processing.py`, `product_model.py` (`ResNet18-UNet 384`), `product_seg.py` (Flood/Lab/GrabCut/Refine/Quality `Q`), `upper_core.py` (Male `YOLO26s-seg`), `mask_refine.py` (Guided Filter OpenCV).
3. **Lớp Thị giác & Thử đồ lõi (`core/`)**:
   - `core/garment_analysis/semantics.py`: Nhận diện kiểu áo không cần nhãn & dò cổ trước `RGB+Mask`.
   - `core/human_analysis/body.py`: Pose, Validator, Body Parsing & `Body Anchors`.
   - `core/warping/align.py` & `core/warping/catvton_engine.py`: Biến dạng hình học 2D & động cơ sinh 3D CatVTON Offline.
   - `core/occlusion/masks.py` & `core/inpainting/restore.py`: 10 mặt nạ che khuất & tái tạo vùng lộ.
   - `core/compositing/blend.py`, `color_preserve.py`, `detail_preserve.py`: Ghép ảnh, bảo toàn màu CIEDE2000 & bảo toàn logo/hình in không bóng ma.
   - `core/evaluation/visual_fit.py` & `fidelity_metrics.py`: Đánh giá độ phù hợp trực quan & bộ đo định lượng CIEDE2000/SSIM/ORB.
4. **Lớp Huấn luyện, Dữ liệu & Kiểm thử**: `train_product.py`, `evaluate_product.py`, `product_dataset.py`, `product_labeler.py`, `upper_train.py`, `prepare_upper_male.py`, và **37 bài kiểm thử đơn vị/tích hợp** (`100% PASS` trong `2,24 s`).

---

## CHƯƠNG 2. LUỒNG XỬ LÝ TỐI ƯU NHẤT & SO SÁNH CÁC ENGINE

### 2.1. So sánh 3 tùy chọn Engine trên giao diện `desktop.py`

| Tiêu chí | **`CatVTON AI (Tối ưu ~25s)`** *(Khuyến nghị mặc định)* | `CatVTON AI (Nét cao ~45s)` | `Classic DIP (Baseline ~1.5s)` |
|---|---|---|---|
| **Cơ chế** | Diffusion `mix-48k-1024` Full-Frame `768×1024`, `20 steps`, `CFG=2.5` + `Smart Agnostic Mask` + `YOLO synth_cloth_mask` + `Adaptive CIELAB` + `3D Logo Sharpen` | Tương tự bản Tối ưu nhưng tăng lên `35 steps` DDIM denoising | Biến dạng lưới `Piecewise Affine` → `Skin-Aware Inpainting` → `Edge-Aware CIELAB Compositing` |
| **Độ chân thực 3D (nếp gấp, đổ bóng, đổi tay dài↔ngắn)** | **Rất cao** — sinh nếp vải 3D, cổ áo, tay áo trần tự nhiên (90,3% sạch cẳng tay trên 31 ca dài→ngắn) | **Cao nhất** — bề mặt vải/họa tiết mịn hơn nhẹ ở họa tiết phức tạp | **Trung bình (2D phẳng)** — không tự tạo được nếp gấp 3D hay tái tạo cẳng tay tự nhiên |
| **Bảo toàn màu sắc ($\Delta E_{00}$)** | Trung vị **`1,17`** (áo trơn) / **`1,48`** (40 TCs) | Tương đương (~`1,1–1,5`) | Rất chuẩn (**`0,27`** trên 837 cặp) vì giữ trực tiếp pixel sản phẩm |
| **Áo Gile Layer Mode** | **100% (7/7)** không mọc tay áo giả nhờ `Torso-Only Arm-Lock` | **100%** không mọc tay áo giả | Ghép phẳng, đôi khi hở mép vai với áo trong |
| **Thời gian / Peak VRAM (RTX 3060)** | **~22–30 s** / **`4,83–4,93 GB`** | **~40–48 s** / **`4,93 GB`** | **~1,5 s** / **`0,16 GB`** (chạy được cả trên CPU) |
| **Khi nào nên dùng** | **Mặc định cho người dùng cuối & demo bảo vệ**: cân bằng tối ưu giữa độ chân thực, màu chuẩn, logo sắc nét và tốc độ | Khi cần xuất ảnh báo cáo/in ấn có họa tiết cực mịn (caro nhỏ, chữ mảnh) | Khi máy không có GPU, cần xem trước nhanh `width_scale`/`length_scale`, hoặc làm **Baseline đối chứng** chứng minh vai trò học sâu trong báo cáo môn học |

### 2.2. Cấu hình "Luồng Tối Ưu Nhất" (Champion Configuration)
Để đạt chất lượng đầu ra cao nhất trên toàn bộ 13 loại áo (gile, áo phông trơn, logo, hình in, caro, polo, sơ mi, oversize):
- **Engine**: `CatVTON AI (Tối ưu ~25s)` (`catvton_full_frame=True`)
- **Chế độ mặc**: `Tự động` *(tự chọn `Layer Mode` cho Gile/Blazer/Vest và `Replace Mode` cho áo thun/polo/sơ mi/hoodie)*
- **Loại áo**: `Tự động` *(nhận diện mù bằng hình học + RGB)*
- **Phân vùng sản phẩm**: `Hybrid (Stage 2C)` *(ResNet18-UNet 384 + Boundary Refinement + Quality-Gated Fallback)*
- **Bảo toàn màu sắc**: `adaptive_cielab` *(dùng `synth_cloth_mask` từ Male YOLO26s-seg)*
- **Bảo toàn Logo/Chữ**: `Bật (True)` *(tăng nét 3D tại chỗ + khôi phục an toàn huy hiệu nhỏ)*
- **Thông số phụ (chỉ dùng khi chuyển sang Classic DIP)**: `Warp = piecewise_affine`, `Inpaint = skin_aware_hybrid`, `Composite = edge_aware`, `Rộng = 1.0`, `Dài = 1.0`, `Radius người mẫu = Tự động (0)`.

---

## CHƯƠNG 3. PHÂN TÍCH CHI TIẾT TỪNG TÍNH NĂNG VÀ SỰ KHÁC NHAU GIỮA CÁC THÀNH PHẦN

### 3.1. Chế độ mặc (`Wear Mode`: Tự động / Replace Mode / Layer Mode)
File: [core/occlusion/masks.py](file:///D:/ThuAo/core/occlusion/masks.py), [core/warping/catvton_engine.py](file:///D:/ThuAo/core/warping/catvton_engine.py).
- **`Replace Mode` (Thay thế hoàn toàn)**:
  - Xóa áo đang mặc (`old_garment_visible_mask`), tái tạo da/nền ở các vùng bị lộ (ví dụ đổi áo dài tay sang ngắn tay, áo cổ cao sang cổ chữ V).
  - Trong CatVTON: khi sản phẩm là tay ngắn mà người mẫu mặc tay dài (kiểm tra 3 điểm dọc trục tâm cẳng tay), hệ thống mở vùng xóa cẳng tay bề rộng $0{,}42 \cdot W_{\text{vai}}$ vượt qua cổ tay $0{,}08 \cdot W_{\text{vai}}$ để sinh cẳng tay trần tự nhiên.
- **`Layer Mode` (Mặc khoác ngoài)**:
  - Tuyệt đối **không xóa áo bên trong** (`inpaint_mask = ∅`), mở vùng cổ chữ V (`front_opening` / `inner_garment_keep_mask`) để cổ áo sơ mi/cà vạt bên trong vẫn hiển thị.
  - **Cơ chế đặc biệt cho áo Gile không tay (`Torso-Only Arm-Lock`)**: tạo đa giác thân áo `vest_torso_b` nằm gọn trong hai đường khoét nách ($\pm 0{,}46..0{,}55 \cdot W_{\text{vai}}$) và **khóa cứng 100% hai cánh tay & tay áo bên trong vào `arm_protect_mask`**, triệt tiêu tỷ lệ mọc tay áo giả từ `100% → 0%`.
- **`Tự động`**: Dựa trên nhận diện ngữ nghĩa (`garment_type ∈ {gile, blazer, vest, jacket_zip}` → `layer`; còn lại → `replace`).

### 3.2. Loại áo (`Garment Type`) & Nhận diện mù không cần nhãn
File: [core/garment_analysis/semantics.py](file:///D:/ThuAo/core/garment_analysis/semantics.py).
- **Ý nghĩa**: Xác định cấu trúc giải phẫu của áo (có tay hay không tay, tay ngắn hay dài, cổ tròn/V/sơ mi/gile mở) để không tạo điểm mốc cổ tay giả cho gile/ba lỗ và chọn đúng chế độ mặc.
- **Nguyên lý nhận diện mù (`_infer_geometry_type(mask, rgb)`)**:
  - **Áo tay ngắn**: Chiều rộng nửa trên lớn hơn thân giữa ($W_{\text{upper}} > 1{,}18 W_{\text{mid}}$) và mép ngoài kết thúc sớm ($h_{\text{outer}} < 0{,}74$).
  - **Áo không tay (`sleeveless`) vs Áo dài tay sát thân (`long`)**: Dựa vào **độ dốc khoét nách vật lý** $\Delta W_{\text{armhole}} = W_{25\%} - W_{10\%}$ (áo dài tay có vai dốc rộng ra ngoài nên $\Delta W \in [+0{,}13; +0{,}40]$, còn gile/ba lỗ khoét lõm vào trong nên $\Delta W \le +0{,}065$), kết hợp tỉ lệ khung $W/H \le 0{,}80$ và năng lượng đường may dọc nách bên trong `seam_ratio < 3.0` (đã loại bỏ biên nền).
  - **Phân biệt `gile` (`layer`) vs `tank_top` (`replace`)**: Dựa trên khuyết chữ V ở gấu áo (`bot_notch < 0.72`), đường nẹp nút/khóa kéo giữa ngực (`placket_ratio >= 1.35`), hoặc độ sâu hốc cổ V trong không gian màu Lab (`vneck_depth_frac >= 0.18`).
- **Dò đường cổ trước `RGB+Mask` (`_detect_front_neckline_rgb_mask`)**: Kết hợp biên độ gradient dọc Sobel ($\nabla_y$) và độ lệch màu CIELAB so với vải ngực rồi dùng **Quy hoạch động (Dynamic Programming)** tách phần cổ sau bên trong (`inner_back_collar`) khỏi mép cổ trước thật — khắc phục lỗi lấy đáy đường bao ngoài làm đáy cổ.

---

### 3.3. Tính năng `Warp` — Biến dạng hình học áo (4 thuật toán)
File: [core/warping/align.py](file:///D:/ThuAo/core/warping/align.py).  
**Ý nghĩa**: Biến đổi ảnh sản phẩm phẳng (trong hệ tọa độ sản phẩm) khớp chính xác vào các điểm neo cơ thể (`Body Anchors`) của người mẫu. Dùng ánh xạ ngược (`cv2.remap`) với **RGB nhân trước alpha (Premultiplied Alpha)** để không tạo quầng viền trắng quanh mép áo.

| Thuật toán | Mô hình toán học | Ưu điểm | Nhược điểm | NME | Fold Rate ($\det J \le 0$) | Stretch | Thời gian |
|---|---|---|---|---:|---:|---:|---:|
| **`similarity`** | Biến đổi đồng dạng 4 bậc tự do (quay $\theta$, tỉ lệ đều $s$, tịnh tiến $t_x, t_y$) | Giữ nguyên tuyệt đối góc & hình dạng, không bao giờ méo vải (`stretch = 1.000`, `fold = 0%`) | Không chỉnh riêng được chiều rộng vai và chiều dài thân/tay → lệch mốc rất lớn | `0,1497` | `0,00%` | `1,000` | `0,078 s` |
| **`affine`** | Biến đổi tuyến tính toàn cục 6 bậc tự do (thêm co giãn khác hướng & cắt nghiêng) | Khớp tỷ lệ dài/rộng tổng thể tốt hơn `similarity`, không gập lưới | Toàn bộ thân và 2 tay dùng chung 1 ma trận → tay áo không bẻ theo góc khuỷu tay người mẫu | `0,1263` | `0,00%` | `1,015` | `0,078 s` |
| **`piecewise_affine`** *(Mặc định tối ưu)* | Chia áo thành **11 tam giác giải phẫu** (áo có tay) hoặc **7 tam giác** (gile/ba lỗ); mỗi tam giác tính 1 ma trận Affine riêng, kiểm tra dấu diện tích chống lật | **Khớp mốc chính xác nhất**, thân áo và từng tay áo biến dạng độc lập, không kéo méo họa tiết, không sinh bóng ma ngoài lưới, **nhanh nhất** | Có thể hơi gãy nhẹ tại cạnh chung giữa 2 tam giác nếu dáng vai người mẫu quá gắt | **`0,0065`** | **`0,46%`** | **`1,027`** | **`0,066 s`** |
| **`tps`** | Thin Plate Spline chuẩn hóa tọa độ $[0,1]$ với điều chuẩn $\lambda = 0{,}12$: $f(x) = P a + \sum w_i r_i^2 \ln(r_i^2)$ | Đường cong chuyển tiếp trơn mượt toàn cục ($C^1$) | Dễ tạo gập lưới ở nách/tay dài nếu biên dạng lệch nhiều (`1,79%`, trước chuẩn hóa từng gập tới `15,45%`), kéo giãn họa tiết nhiều hơn | `0,0289` | `1,79%` | `1,174` | `0,084 s` |

> **Lưu ý tác động theo Engine**: Trong `Classic DIP`, `Warp` trực tiếp tạo ra hình ảnh áo ghép lên người. Trong `CatVTON AI`, `piecewise_affine` vẫn chạy ngầm (~60 ms) để tạo **ảnh tham chiếu đã căn chỉnh không gian (`warped_ref`)** phục vụ đo độ lệch màu CIEDE2000, xác định vùng logo và kiểm thử độ phù hợp trực quan.

---

### 3.4. Tính năng `Inpaint` — Tái tạo vùng áo cũ bị lộ (3 thuật toán)
File: [core/inpainting/restore.py](file:///D:/ThuAo/core/inpainting/restore.py).  
**Ý nghĩa**: Chỉ hoạt động trong **`Replace Mode` của `Classic DIP`** khi áo mới ngắn hoặc hẹp hơn áo cũ (ví dụ áo dài tay → ngắn tay, cổ cao → cổ rộng). Hệ thống tách `inpaint_mask` thành 2 vùng độc lập: `inpaint_skin_mask` (vùng cổ & hành lang cánh tay theo khung xương Pose) và `inpaint_bg_mask` (vùng nền studio/ngoại cảnh), đồng thời khóa cứng `protected_region_mask` (mặt, tóc, bàn tay: sai lệch = `0 px`).

| Thuật toán | Nguyên lý Xử lý ảnh số | Ưu điểm | Nhược điểm | Seam Grad | Thời gian |
|---|---|---|---|---:|---:|
| **`telea`** | Fast Marching Method (Alexandru Telea, 2004): lan truyền giá trị pixel từ biên vào tâm theo trọng số khoảng cách và hướng gradient | Nhanh nhất, tốt cho vùng nền hẹp đơn giản | Khi áp lên vùng da cánh tay lớn thường kéo màu áo cũ hoặc màu nền loang vào cánh tay | `120,22` | `0,061 s` |
| **`navier_stokes`** | Phương trình vi phân dòng chảy Navier-Stokes (Bertalmio et al., 2001): bảo toàn đường đẳng sáng (isophote) nối liên tục biên | Mượt đường thẳng của nền kiến trúc hơn `telea` một chút | Tương tự `telea`, không phân biệt được đâu là da cánh tay và đâu là nền | `119,52` | `0,068 s` |
| **`skin_aware_hybrid`** *(Mặc định tối ưu)* | **Xử lý tách đôi**: dùng `Telea` riêng cho `inpaint_bg_mask`; với `inpaint_skin_mask` lấy mẫu màu da thật của chính người mẫu trong CIELAB rồi tổng hợp **đổ bóng hình trụ Lambertian** dọc trục xương vai–khuỷu–cổ tay (sáng ở trục giữa, tối dịu ở mép trụ $0{,}86 + 0{,}16\sqrt{1-r^2}$), hòa mượt biên bằng Distance Transform | Không tô màu da phẳng lì; không bị loang màu áo cũ vào tay; tự động cảnh báo khi vùng da tái tạo $> 18\%$ diện tích áo cũ | Chậm hơn ~0,1 s so với Telea thuần; vẫn kém chân thực hơn Diffusion của CatVTON khi cần tái tạo cả bắp tay lẫn lông/cơ bắp | `123,19` | `0,167 s` |

---

### 3.5. Tính năng `Composite` — Ghép ảnh & Hòa trộn biên (7 thuật toán)
File: [core/compositing/blend.py](file:///D:/ThuAo/core/compositing/blend.py).  
**Ý nghĩa**: Hòa trộn áo đã biến dạng (`fg`) lên nền người đã tái tạo (`bg`) sao cho biên áo tự nhiên, ánh sáng đồng nhất với môi trường ảnh người mẫu nhưng **không làm đổi màu sắc sản phẩm** và **không xâm phạm vùng bảo vệ**.

| Thuật toán | Cơ chế xử lý ảnh số | Garment $\Delta E$ | Chroma $\Delta E_{ab}$ | Seam Grad | Loang ngoại cảnh | Nhận xét |
|---|---|---:|---:|---:|---:|---|
| **`hard`** | Gán nhị phân `out[mask] = fg[mask]` | `0,00` | `0,00` | `204,82` | `0,00%` | Răng cưa rất gắt, lộ rõ vết cắt dán |
| **`alpha`** | Hòa trộn tuyến tính $I = \alpha F + (1-\alpha) B$ theo alpha sau warp | `0,00` | `0,00` | `183,63` | `0,00%` | Giảm răng cưa nhẹ nhưng vẫn cứng ở mép |
| **`feather`** | Làm mềm alpha theo khoảng cách tới biên (`cv2.distanceTransform` trong 3 px) | `0,01` | `0,01` | **`88,86`** | `0,00%` | Êm biên rất tốt nhưng chưa hài hòa ánh sáng & bóng đổ tiếp xúc |
| **`gaussian`** | Làm mờ mặt nạ bằng Gaussian $7\times 7$ ($\sigma=1{,}6$) | `0,23` | `0,08` | `158,40` | `0,00%` | Hơi tạo quầng mờ đều quanh viền |
| **`multiband`** | Kim tự tháp Laplacian 4 tầng (Burt & Adelson, 1983): trộn tần số thấp rộng, tần số cao hẹp | `2,06` | `0,70` | `187,53` | `12,67%` | Gây loang hào quang màu áo ra nền trắng studio (`12,67%` pixel ngoại cảnh bị đổi) |
| **`poisson`** | OpenCV `seamlessClone` giải phương trình Poisson giữ gradient áo và khớp biên nền | **`25,14`** | **`13,05`** | `54,91` | `6,86%` | **Lệch màu nghiêm trọng** (áo bị nhuộm theo màu da/nền xung quanh — vi phạm yêu cầu thử đồ) |
| **`edge_aware`** *(Mặc định tối ưu)* | Kết hợp: (1) Hài hòa chiếu sáng tần số thấp **chỉ trên kênh $L^*$ CIELAB** trong $[0{,}84; 1{,}16]$ giữ nguyên $(a^*, b^*)$; (2) Bóng tiếp xúc hẹp dọc mép áo (`_add_contact_shadow`); (3) Chuyển tiếp Distance Transform 2 px trong lõi biên | **`1,80`** | **`0,15`** | **`114,93`** | **`0,00%`** | **Tối ưu nhất**: giảm 44% độ gắt biên so với `hard`, giữ chuẩn tuyệt đối sắc độ áo ($\Delta E_{ab}=0{,}15$) và `0,00%` loang nền |

---

### 3.6. Tính năng `Màu sắc` — Bảo toàn màu sản phẩm (5 thuật toán, Ablation Study)
File: [core/compositing/color_preserve.py](file:///D:/ThuAo/core/compositing/color_preserve.py).  
**Ý nghĩa**: Ngăn chặn hiện tượng mô hình sinh ảnh (CatVTON) hoặc bước hòa sáng làm trôi màu sản phẩm gốc (đặc biệt lỗi áo đen biến thành màu be/xám, hoặc áo trắng bị ám màu áo tối bên dưới). **Tuyệt đối không dùng màu áo cũ làm mục tiêu**; luôn lấy màu vải lõi của sản phẩm gốc làm tham chiếu và chuẩn hóa đánh giá bằng công thức **CIEDE2000 ($\Delta E_{00}$, Sharma et al. 2005)**.

**Cải tiến mấu chốt**: Dùng **Male YOLO26s-seg** chạy trực tiếp trên ảnh CatVTON vừa sinh (~20 ms) để trích **mặt nạ áo 3D thực tế (`synth_cloth_mask`)** thay vì dùng mặt nạ warp 2D → triệt tiêu 100% hiện tượng viền halo gấu áo và mảng tam giác tô nhầm nền trắng.

| Phương pháp | Cơ chế toán học | $\Delta E_{00}$ Med (`dev`) | $\Delta E_{00}$ P90 (`dev`) | Fold $L^*$ Std | Ưu & Nhược điểm |
|---|---|---:|---:|---:|---|
| **`none`** | Tắt bảo toàn màu (giữ nguyên đầu ra thô của CatVTON) | `11,08` | `34,66` | `17,66` | Nếp gấp tự nhiên nhưng màu áo trơn (đen/trắng/đỏ) trôi rất mạnh |
| **`alpha_border_only`** | Ghi đè trực tiếp màu sản phẩm gốc đã warp vào lõi áo, chỉ hòa alpha tại viền | `0,03` | `1,14` | `15,32` | $\Delta E$ thấp nhất nhưng **đè phẳng 2D**, làm mất nếp gấp 3D tự nhiên của CatVTON |
| **`lab_l_bounded`** | Khóa kênh sắc độ $(a^*, b^*)$ theo ảnh warp và chỉ lấy độ chênh sáng bị chặn $\Delta L \in [-12, +12]$ | `4,21` | `6,69` | `13,50` | Giữ sắc độ tốt nhưng vẫn phụ thuộc biên warp 2D nên dễ lộ viền khi dáng áo 3D khác warp |
| **`chromaticity_illumination_split`** | Tách thành phần bóng đổ 3D tương đối $L_{\text{rel}} = L_{\text{gen}} - \text{med}(L_{\text{gen}})$ ghép với nền màu gốc $(\text{med}(L_{\text{src}}), a^*_{\text{src}}, b^*_{\text{src}})$ | `0,42` | `1,02` | `14,51` | Đạt màu cực sát và giữ nếp gấp 3D rất tốt trên áo trơn, nhưng dịch màu hơi mạnh trên áo nhiều họa tiết/caro |
| **`adaptive_cielab`** *(Mặc định tối ưu)* | **Thích nghi kép**: (1) Tự phân biệt vải trơn (`is_solid_like`) vs vải đa sắc/caro; (2) Với vải trơn/vô sắc (đen/trắng/xám): neo chắc $(L^*, a^*, b^*)$ về màu gốc đồng thời giữ nguyên bóng nếp gấp $L_{\text{rel}}$ và khử ám sắc giả; (3) Với áo caro/họa tiết: chỉ cân bằng trắng nhẹ khi lệch lớn ($\Delta E > 5$), bảo vệ tuyệt đối vùng `logo_mask` | **`3,50`** *(trên 40 TCs v1: **`1,17`** áo trơn / **`1,48`** toàn bộ)* | **`5,32`** | **`15,40`** | **Tối ưu nhất**: giữ cả màu chuẩn lẫn nếp gấp 3D trên áo trơn, không làm hỏng họa tiết caro/logo |

---

### 3.7. Tính năng `Bảo toàn Logo/Chữ` (`Detail & Logo Preservation`)
File: [core/compositing/detail_preserve.py](file:///D:/ThuAo/core/compositing/detail_preserve.py).
- **Ý nghĩa**: Bảo vệ và làm sắc nét chữ in, thương hiệu, đồ họa ngực (`DAVIES`, `ONTOP`, `Burberry`, `BOSS`, `GAP`, `USA`, `MONTANA`, huy hiệu nhỏ) mà **không cần mô hình nhận diện tên thương hiệu**.
- **Cơ chế phiên bản v2 (chống rách tam giác & chống bóng ma nhân đôi chữ)**:
  1. **Tự động loại trừ họa tiết toàn áo**: Nếu độ phân tán màu vải lõi `MAD >= 16.0` hoặc diện tích khác biệt `> 45%` (caro, sọc, hoa) → trả về `is_allover_pattern = True` và bỏ qua hoàn toàn (0% regression).
  2. **Chỉ tìm trong lõi thân áo sâu**: Co mặt nạ `7.5%` kết hợp hộp trung tâm `[13%..86% y, 16%..84% x]`, loại bỏ hoàn toàn đường may, nẹp nút, túi hông và bóng cổ/gấu.
  3. **2 chế độ hậu xử lý thông minh**:
     - **Regime A (`sharpen_3d_in_place`)**: Khi CatVTON Full-Frame đã tự sinh chữ/đồ họa 3D rõ nét → **tuyệt đối không dán đè lớp 2D**, chỉ áp dụng Unsharp Mask cục bộ không dịch chuyển ($\sigma=1{,}2$, cường độ $0{,}45$) → **0% bóng ma 2 chữ** (`58/58 ca` kiểm chứng sạch bóng ma).
     - **Regime B (`restore_compact_emblem`)**: Chỉ kích hoạt khôi phục pixel gốc (có điều biến bóng đổ 3D `L_rel`) khi đồng thời thỏa 4 cổng an toàn: huy hiệu nhỏ ($\le 6{,}5\%$ diện tích), bị diffusion xóa sạch ($<30\%$ độ tương phản & gradient), nằm lọt 100% trong `synth_cloth_mask` đã co biên, và có `warped_alpha >= 245` trên toàn vành $9\times 9$ (0% loang nền trắng).

---

### 3.8. Thông số `Rộng` (`width_scale`), `Dài` (`length_scale`) & Đánh giá phù hợp trực quan
File: [core/human_analysis/body.py](file:///D:/ThuAo/core/human_analysis/body.py) (`compute_body_anchors`), [core/evaluation/visual_fit.py](file:///D:/ThuAo/core/evaluation/visual_fit.py).
- **Ý nghĩa toán học của `Rộng` & `Dài` (dải giá trị `0.85` – `1.25`, mặc định `1.0`)**:
  - Nhân trực tiếp vào hệ số phom dáng khi tính 13 điểm neo cơ thể `Body Anchors`:
    - `style_w = width_scale × (1.14 nếu oversize/hoodie/blazer, ngược lại 1.04)` → điều chỉnh độ mở rộng vai (`shoulder_left/right`), độ rộng nách (`armpit_left/right`), độ rộng gấu áo (`hem_left/right`) và bề rộng ống tay (`cuff_half`).
    - `style_l = length_scale × (1.08 nếu blazer/hoodie, ngược lại 1.00)` → điều chỉnh chiều dài thân áo tính từ vai xuống gấu (`target_len ∈ [0.92..1.32] × torso_h`).
  - **Khác biệt giữa 2 Engine**: Trên `Classic DIP`, thay đổi `Rộng`/`Dài` làm thay đổi **trực tiếp** kích thước áo hiển thị sau warp (giúp thử dáng ôm `0.90` hay dáng rộng `1.15`). Trên `CatVTON AI`, thông số này cập nhật `Body Anchors` và **điểm `Visual Fit Score`** (còn hình dạng 3D chủ yếu do `Smart Agnostic Mask` và kiểu dáng thật của sản phẩm quyết định).
- **Đánh giá mức độ phù hợp trực quan (`visual_fit_score`, thang 0–100)**:
  - Tổng có trọng số của 7 tiêu chí định lượng: **Khớp vai (20%)**, **Khớp cổ (16%)**, **Chiều dài thân (14%)**, **Khớp tay áo (14%)**, **Tỷ lệ dáng rộng/hẹp (12%)**, **Độ tự nhiên biến dạng Jacobian (12%)**, **Độ tin cậy pipeline (12%)**.
  - **Giới hạn khoa học bắt buộc**: Từ một ảnh tĩnh 2D không có vật chuẩn hiệu chuẩn tỷ lệ thực, điểm số này **chỉ phản ánh độ phù hợp trực quan**, tuyệt đối **không khẳng định size vật lý (S/M/L/XL)** hay số đo vòng ngực thực tế.

---

### 3.9. Tab `Kiểm tra người mẫu` — Các thành phần & `Radius (0..3)`
File: [processing.py](file:///D:/ThuAo/processing.py), [upper_core.py](file:///D:/ThuAo/upper_core.py), [mask_refine.py](file:///D:/ThuAo/mask_refine.py), [core/human_analysis/body.py](file:///D:/ThuAo/core/human_analysis/body.py).
- **Nguồn mask**:
  - `Dùng YOLO` (mặc định): Chạy **Male Strict-Pose YOLO26s-seg** (`upper_runs/train_upper_male_strictaug/weights/best.pt`, `imgsz=512`, `conf=0.35`, đạt **97,05% Strict Mean IoU** và **99,3% mAP50-95** trên 55 ảnh nam độc lập).
  - `Mask đã lưu`: Cho phép nạp mask nhị phân bên ngoài (phục vụ kiểm thử hoặc chỉnh tay khi YOLO gặp ca quá khó).
- **Ý nghĩa thông số `Radius` (Bán kính tinh chỉnh biên Narrow-band Morphology + Guided Filter)**:
  - Thuật toán: đóng/mở hình thái bán kính $r$ → **Guided Filter** dùng ảnh độ sáng gốc làm ảnh dẫn hướng (cửa sổ $4r+1$, $\epsilon = 0{,}025^2$) → kẹp chặt kết quả trong băng hẹp $[\text{erode}_r(M), \text{dilate}_r(M)]$ để không bao giờ phá dáng áo → biến đổi Smoothstep thành kênh Alpha mượt.
  - **Sự khác nhau giữa 4 mức `Radius`**:
    - `Tự động (0)`: Tự tính $r = \text{clip}(\text{round}(\min(H,W)/480), 1, 5)$ (thường $r=1..2$ với ảnh $\le 1000\text{ px}$). **Khuyến nghị dùng mặc định.**
    - `Chi tiết (1)`: Cửa sổ lọc nhỏ ($5\times 5$), bám rất sát biên góc cạnh (cổ áo sơ mi, đường viền mỏng), ít khử nhiễu.
    - `Cân bằng (2)`: Cửa sổ $9\times 9$, cân bằng giữa khử răng cưa YOLO và giữ nếp vải.
    - `Khử nhiễu mạnh (3)`: Cửa sổ $13\times 13$, làm mượt mạnh các vết lẹm răng cưa trên nền phức tạp, nhưng có thể làm tròn góc nhọn cổ áo.
- **Bộ kiểm tra tư thế đầu vào (`validate_person_input`)**: Kiểm tra đúng 1 người, đủ 6 khớp chính (`vai/khuỷu/hông`), độ nghiêng vai $\le 14^\circ$ (cảnh báo $> 7{,}5^\circ$), độ nghiêng trục cột sống $\le 12^\circ$, không quay ngang mặt, không khoanh tay/giơ tay/đút tay vào túi.
- **6 khung ảnh hiển thị**: `Ảnh gốc` | `Mask ban đầu` (thô từ YOLO) | `Refined` (sau Guided Filter) | `Overlay` (phủ xanh lá kiểm tra lệch biên) | `Alpha` (mặt nạ biên mềm 0–255) | `Áo tách nền` (RGBA cutout).

---

### 3.10. Tab `Kiểm tra sản phẩm` — Phân tích & So sánh 6 chế độ phân vùng
File: [product_seg.py](file:///D:/ThuAo/product_seg.py), [product_model.py](file:///D:/ThuAo/product_model.py), [processing.py](file:///D:/ThuAo/processing.py).

| Chế độ trên giao diện | Bản chất thuật toán | Mean IoU (Pilot 10) | Min IoU | Boundary F1 | Median Time | Khi nào dùng & Ưu/Nhược điểm |
|---|---|---:|---:|---:|---:|---|
| **`Hybrid (Stage 2C)`** *(Mặc định tối ưu)* | Chạy **ResNet18-UNet 384** + **Boundary Refinement bảo toàn cấu trúc** (lọc CC phụ $<15\%$, chỉ lấp lỗ nhiễu $\le 0{,}4\%$ để **giữ nguyên lỗ tay gile & khe nách**, Guided Filter băng hẹp) → chấm điểm chất lượng **không dùng GT** (`assess_mask_quality`: diện tích, chạm biên, phân mảnh, khớp biên Sobel-Lab, độ bất định entropy $p\in[0.2, 0.8]$). Nếu phát hiện bất thường (`is_anomalous=True`), tự chạy dự phòng `Flood`/`Auto` và chọn ứng viên điểm $Q$ cao hơn hẳn ($\ge +0{,}08$) | **`99,06%`** *(Val: **`99,29%`**)* | **`97,93%`** | **`97,08%`** | `0,50 s` | **An toàn & tối ưu nhất cho ứng dụng thật**: vừa đạt độ chính xác học sâu trên áo trắng/nền sáng (`tshirt_011`: `97,93% IoU`), vừa có cơ chế dự phòng tự động khi gặp ảnh ngoài phân bố |
| **`Product U-Net (Stage 2C)`** | Chạy trực tiếp mạng **ResNet18-UNet 384** (encoder ResNet18 pretrained ImageNet + 5 tầng giải mã, train bằng `Aug v2` + `BCE + Dice + Sobel/Morph Boundary Loss`) + `Boundary Refinement`, **không** kích hoạt fallback cổ điển | **`99,24%`** *(Val: **`99,28%`**)* | **`97,93%`** | **`97,00%`** | **`0,25 s`** | **Nhanh nhất trong nhóm học sâu & điểm IoU cao nhất** trên ảnh catalog chuẩn; phù hợp đánh giá sức mạnh thuần túy của mô hình U-Net |
| **`Tự động (Truyền thống)`** | Chạy `Lab + Flood Fill` và `Lab + GrabCut`; nếu hai mask đồng thuận ($\text{IoU} \ge 0{,}85$) chọn GrabCut, ngược lại giữ `Lab` và phát cảnh báo | `82,88%` | `2,05%` | `71,38%` | `0,32 s` | Baseline truyền thống không dùng trọng số AI; tốt trên nền đơn sắc tương phản cao nhưng thất bại trên áo trắng/nền xám nhạt (`tshirt_011`) |
| **`Flood Fill`** | Lấy trung vị màu 4 viền ảnh làm nền, tính ngưỡng biên độ $T = \text{clip}(2\cdot P_{75}+8, 10, 35)$ trong không gian RGB và loang 4 hướng từ viền vào (`edge_connected`) | `86,96%` | `7,08%` | `71,56%` | `0,18 s` | Nhanh nhất, giữ nguyên hình in trắng bên trong áo nhờ chỉ loang từ biên; dễ bị "tràn nước" vào trong áo nếu màu áo trắng gần trùng nền trắng |
| **`Lab + Flood Fill`** | Chuyển sang không gian **CIELAB**, khớp **mặt phẳng nền biến thiên tuyến tính** $c(x,y) = a_0 + a_1 x + a_2 y$ bằng bình phương tối thiểu lặp loại ngoại lai (IRLS 4 vòng) để xử lý nền có gradient sáng/bóng đổ nhẹ, rồi loang từ biên | `81,21%` | `2,05%` | `59,59%` | `0,18 s` | Xử lý tốt nền có dải sáng gradient hơn `Flood Fill` RGB, nhưng vẫn yếu khi áo trắng trên nền xám nhạt đồng màu ($\Delta E = 2{,}59$) |
| **`Lab + GrabCut`** | Dùng mask của `Lab + Flood Fill` làm vùng khởi tạo `GC_FGD / GC_PR_FGD / GC_BGD` (erode/dilate theo kích thước ảnh) rồi chạy mô hình hỗn hợp Gaussian + cắt đồ thị cực tiểu **GrabCut** (thu nhỏ 480 px rồi khôi phục biên full-res) | `80,97%` | `1,57%` | `68,84%` | `0,32 s` | Biên mượt hơn trên nền hơi nhiễu, nhưng phụ thuộc hoàn toàn vào chất lượng hạt giống `Lab` ban đầu |

- **Xử lý đặc biệt cho ảnh PNG trong suốt**: Nếu ảnh sản phẩm đầu vào đã có kênh Alpha thực (`min(alpha) < 128`), mọi chế độ đều **giữ nguyên chính xác kênh Alpha có sẵn** (`method = "PNG alpha"`), không chạy đè làm hỏng mask chuẩn.
- **Ý nghĩa 6 khung ảnh hiển thị**: `Ảnh sản phẩm` | `Mask sản phẩm` (nhị phân 0/255) | `Sản phẩm tách nền` (RGBA cutout) | `Alpha` (biên mềm) | `Overlay` (phủ xanh lá lên vùng áo) | `So với Flood Fill` (**xanh lá** = vùng phương pháp đang chọn thêm vào so với Flood Fill; **đỏ** = vùng bị loại so với Flood Fill — trực quan hóa ngay điểm hơn/kém của AI so với cổ điển).

---

## CHƯƠNG 4. TỔNG HỢP KẾT QUẢ THỰC NGHIỆM TOÀN DỰ ÁN

| Giai đoạn / Hạng mục | Tập đánh giá thực tế | Baseline (Trước) | Sau cải tiến (Cuối) | Mức cải thiện / Ghi chú |
|---|---|---:|---:|---|
| **Person Seg (Mẫu Nam)** | 55 ảnh Test nam độc lập | Mean IoU `91,43%`, Min `0,00%`, BF1 `59,72%` | **Mean IoU `97,05%`**, Min **`93,30%`**, BF1 **`77,32%`**, mAP50-95 **`99,3%`** | +5,62% IoU, 0/55 lỗi đơn mask, `14,1 ms` |
| **Product Seg (Stage 2C)** | 10 ảnh Observed Pilot (gồm `tshirt_011`) | Mean IoU `88,73%`, Min `26,72%`, BF1 `66,44%` | **Mean IoU `99,24%`**, Min **`97,93%`**, BF1 **`97,00%`** | `tshirt_011`: `26,72% → 97,93% IoU`; Gile GT: **`99,41% IoU`** |
| **Nhận diện mù áo Gile** | Pilot GT Gile (3) & External `01_vest` (19) | `0,0%` (0/19 — tất cả thành `tshirt_long`) | **`100%` (3/3 Pilot & 6/6 gile nam chuẩn)** / **`63,2%`** (12/19) | `non_vest_fp = 1,9%` |
| **Ghép Gile Layer Mode** | 8 TCs Gile (7 Layer + 1 Replace) | PASS `0,0%`, Fake Sleeve **`100%`** | PASS **`87,5%`** (**`100%` 7/7 Layer Mode**), Fake Sleeve **`0%` (Layer)** | Triệt tiêu hoàn toàn tay áo giả trên gile khoác ngoài |
| **Bảo toàn màu sắc ($\Delta E_{00}$)** | 40 TCs CatVTON + 837 cặp DIP | Plain Med **`21,49`**, All Med **`23,04`** | Plain Med **`1,17`**, All Med **`1,48`**, DIP Med **`0,27`** | Giảm >93% sai lệch màu, đạt vượt mục tiêu `≤ 3,0` |
| **Chất lượng trực quan v2 (8 gốc + 50 mới)** | 58 ca độc lập (`TC-15..22` + `EXT-01..50`) | v1: `25%` sạch vết rách, có bóng ma 2 chữ (`TC-18`) | **`100%` (58/58) không bóng ma**, **`96,6%` (56/58) sạch vết rách**, **`90,3%` (28/31) sạch tay trần dài→ngắn** | `100%` (58/58) `protected_max_abs_diff == 0` |
| **Kiểm thử tự động & Hiệu năng** | 37 Unit/Integration Tests + RTX 3060 | — | **37/37 PASS (`2,24 s`)** · Peak VRAM **`4,83–4,93 GB / 12 GB`** | Chạy 100% offline trên Windows |

---

## CHƯƠNG 5. ÁNH XẠ KIẾN THỨC MÔN XỬ LÝ ẢNH SỐ & CÂU HỎI VẤN ĐÁP DỰ KIẾN

### 5.1. Ánh xạ trực tiếp tới kiến thức giáo trình Xử lý ảnh số (HCMUTE)
- **Không gian màu & Biến đổi màu**: RGB ↔ BGR ↔ HSV ↔ **CIELAB** (tách độ sáng $L^*$ và sắc độ $a^*, b^*$), tính khoảng cách cảm nhận màu **CIEDE2000 ($\Delta E_{00}$)**, chuẩn hóa ánh sáng tần số thấp.
- **Lọc không gian & Biên ảnh**: Bộ lọc **Sobel** ($\nabla_x, \nabla_y$), **Gaussian Blur**, **Guided Filter** (lọc bảo toàn cạnh dẫn hướng theo ảnh độ sáng gốc), **Unsharp Masking** tăng nét tần số cao cục bộ, **Laplacian Pyramid** (`multiband`).
- **Xử lý hình thái học (Morphological Image Processing)**: Erosion, Dilation, Opening, Closing, **Distance Transform**, **Connected Components**, **Conditional Hole Filling**, **Morphological Gradient** (trong hàm mất mát biên).
- **Biến đổi hình học & Nội suy**: Similarity, Affine, **Piecewise Affine Triangulation**, **Thin Plate Spline (TPS)**, ánh xạ ngược (`cv2.remap`), nội suy song tuyến/láng giềng gần nhất, **định thức Jacobian ($\det J$)** kiểm soát gập/đảo lưới.
- **Phân vùng & Tái tạo ảnh**: Flood Fill, IRLS Plane Fitting trong Lab, **GrabCut** (GMM + Min-Cut), **Telea Fast Marching** & **Navier-Stokes Inpainting**, kết hợp Học sâu (**YOLO26s-seg**, **YOLO26n-pose**, **ResNet18-UNet**, **CatVTON Latent Diffusion**).

### 5.2. Một số câu hỏi vấn đáp thường gặp & Gợi ý trả lời ngắn gọn
1. **Tại sao không chỉ gọi 1 mô hình AI (CatVTON) là xong, vai trò của Xử lý ảnh số ở đâu?**
   - *Trả lời*: Nếu chỉ gọi CatVTON thuần (như ở giai đoạn Baseline), tỷ lệ PASS chỉ đạt **2,5% (1/40)** do gile mọc tay áo giả (`100%`), áo đen biến thành màu nâu (`ΔE = 21–44`) và mất logo (`DAVIES`). Chỉ khi kết hợp toàn chuỗi DIP (**ResNet18-UNet + Guided Filter**, **nhận diện hình học nách $\Delta W_{\text{armhole}}$**, **Smart Agnostic Mask khóa tay**, **YOLO `synth_cloth_mask`**, **Adaptive CIELAB**, **Unsharp Mask 3D**, **DIP Post-Guard khóa 0px mặt/tóc/bàn tay**) thì chất lượng mới đạt chuẩn (`100%` gile Layer Mode, $\Delta E_{00} = 1{,}17$, `100%` không bóng ma).
2. **Tại sao không dùng Poisson Blending (`seamlessClone`) dù biên rất mượt?**
   - *Trả lời*: Vì Poisson giải phương trình đạo hàm bậc 2 ép giá trị biên khớp với màu nền/da xung quanh, làm đổi màu sản phẩm tới $\Delta E = 25{,}14$ (sai lệch màu áo nghiêm trọng). `edge_aware` + `adaptive_cielab` giữ $\Delta E_{ab} = 0{,}15$ mà vẫn giảm 44% độ gắt biên.
3. **Tại sao chọn `Piecewise Affine` thay vì `TPS` mặc định cho Classic DIP?**
   - *Trả lời*: `Piecewise Affine` chia 11 tam giác giải phẫu nên khớp mốc sát hơn (`NME 0,0065` vs `0,0289`), giảm tỷ lệ gập lưới `fold_rate` xuống `0,46%` (vs `1,79%`), ít méo họa tiết (`stretch 1,027` vs `1,174`) và nhanh hơn (`0,066 s`).
4. **Hệ thống có đo được size thật (S/M/L/XL) từ ảnh không?**
   - *Trả lời*: **Không**, vì ảnh tĩnh 2D đơn không có thông tin hiệu chuẩn tỷ lệ mét/pixel và số đo 3D cơ thể. Do đó ứng dụng chỉ đưa ra **điểm phù hợp trực quan** có trọng số và luôn kèm cảnh báo minh bạch.

---

## CHƯƠNG 6. HẠN CHẾ CÒN TỒN TẠI & HƯỚNG PHÁT TRIỂN
1. **Giới hạn dữ liệu Gile nam phẳng**: Nhóm `01_vest` mới có `19/40` ảnh sạch từ kho công khai; cần bổ sung ảnh gile nam có khóa kéo/len/công sở khi mở rộng.
2. **Chuyển áo khoác/áo bó dài tay đậm sang áo ngắn tay**: Đạt `90,3%` (28/31 ca) sạch tay trần, còn 3 ca (`TC-16`, `EXT-03`, `EXT-34`) giữ ống tay dài; hướng cải thiện là tích hợp **Human Parsing** đa lớp (tách riêng da tay/cổ/quần) để cắt sạch hoàn toàn tay áo cũ.
3. **Đuôi áo cũ quá dài (`TC-20`)**: Khi người mẫu mặc áo lót dài hơn nhiều so với áo mới và áo mới có hình in lớn đa sắc, cần xử lý riêng vùng lộ gấu phía dưới bằng inpainting quần/nền trước khi chạy CatVTON.
4. **Duyệt mở rộng 65 ảnh GT sản phẩm (Stage 2C.7)**: Sử dụng sẵn `product_labeler.py` để hoàn thiện tập Final Test độc lập lớn hơn cho phân vùng sản phẩm.
