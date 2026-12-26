# BÁO CÁO ĐỐI CHIẾU GIÁO TRÌNH XỬ LÝ ẢNH SỐ, PHÂN TÍCH CATVTON & CẨM NANG VẤN ĐÁP HỆ THỐNG FITQKM

- **Môn học:** Xử lý ảnh số (*Digital Image Processing*) — Khoa Công nghệ Thông tin, Trường Đại học Sư phạm Kỹ thuật TP.HCM (HCMUTE).
- **Giáo trình đối chiếu:** Bộ 7 slide bài giảng chính thức của **PGS.TS. Hoàng Văn Dũng** trong thư mục `Docs/` (`C1` → `C7`).
- **Dự án:** **FITQKM — Desktop Virtual Try-On** (Ứng dụng Desktop Offline thử trang phục thân trên cho nam tư thế đứng thẳng chính diện).
- **Phần cứng kiểm chứng:** NVIDIA GeForce RTX 3060 12 GB VRAM, ~11 GB RAM, Windows 11, Python 3.11 (`.venv`), hoạt động **100% offline**.
- **Trạng thái kiểm thử:** 37/37 unit & integration tests PASS (`2.24s`), đã nghiệm thu định lượng và trực quan trên bộ kiểm thử khóa cứng (279 sản phẩm ngoài, 837 cặp Classic DIP, 40 Test Case `TC-01..40`, 58 ca kiểm định trực quan v2 `TC-15..22` + `EXT-01..50`).

---

## MỤC LỤC

1. [Tổng quan Cấu hình Mặc định FITQKM & Bản đồ Ánh xạ Giáo trình C1–C7](#1-tổng-quan-cấu-hình-mặc-định-fitqkm--bản-đồ-ánh-xạ-giáo-trình-c1c7)
2. [So sánh Chi tiết Cấu hình Mặc định với từng Chương Giáo trình (C1 → C7)](#2-so-sánh-chi-tiết-cấu-hình-mặc-định-với-từng-chương-giáo-trình-c1--c7)
3. [Đánh giá Toàn bộ Thông số & Tính năng Ngoài Cấu hình Mặc định](#3-đánh-giá-toàn-bộ-thông-số--tính-năng-ngoài-cấu-hình-mặc-định)
4. [Giải phẫu Chuyên sâu Mô hình CatVTON (`mix-48k-1024`)](#4-giải-phẫu-chuyên-sâu-mô-hình-catvton-mix-48k-1024)
   - [4.1. Các thuật toán bên trong CatVTON & Các lớp DIP bao bọc của FITQKM](#41-các-thuật-toán-bên-trong-catvton--các-lớp-dip-bao-bọc-của-fitqkm)
   - [4.2. So sánh trực diện CatVTON với Giáo trình Xử lý ảnh số (C1–C7)](#42-so-sánh-trực-diện-catvton-với-giáo-trình-xử-lý-ảnh-số-c1c7)
   - [4.3. Dữ liệu CatVTON đã học & Vấn đề Domain Gap](#43-dữ-liệu-catvton-đã-học--vấn-đề-domain-gap)
   - [4.4. Quy trình xử lý từng bước lúc Inference (kèm kích thước Tensor)](#44-quy-trình-xử-lý-từng-bước-lúc-inference-kèm-kích-thước-tensor)
   - [4.5. Quy trình Train – Validation – Test (Phân tách Tầng Upstream vs Tầng FITQKM)](#45-quy-trình-train--validation--test-phân-tách-tầng-upstream-vs-tầng-fitqkm)
5. [Cẩm nang Vấn đáp Thực chiến với Giảng viên (15 Câu hỏi Trọng tâm)](#5-cẩm-nang-vấn-đáp-thực-chiến-với-giảng-viên-15-câu-hỏi-trọng-tâm)

---

## 1. TỔNG QUAN CẤU HÌNH MẶC ĐỊNH FITQKM & BẢN ĐỒ ÁNH XẠ GIÁO TRÌNH C1–C7

### 1.1. Cấu hình mặc định khi người dùng bấm "Thử đồ ngay" (`TryOnConfig` trong `core/controller.py`)

| Thành phần pipeline | Giá trị mặc định | File mã nguồn chịu trách nhiệm |
|---|---|---|
| **Đọc ảnh & Chuẩn hóa** | `read_image(path, 'RGB')` sửa EXIF Orientation, đảm bảo dải `[0, 255]` | `processing.py` |
| **Phân vùng sản phẩm** | `product_method = "hybrid"` (`ResNet18-UNet 384` + `refine_product_mask` Guided Filter + chấm điểm chất lượng không cần GT `Q-score` fallback Flood/Auto) | `product_model.py`, `product_seg.py` |
| **Phân tích ngữ nghĩa áo** | Blind `_infer_geometry_type(mask, rgb)` (phân biệt `gile`, `vest`, `hoodie`, `blazer`, `polo`, `shirt`, `tshirt`, `tank`) + DP Front Neckline (RGB+Mask) | `core/garment_analysis/semantics.py`, `core/garment_analysis/landmarks.py` |
| **Phân vùng người & Pose** | `Male Strict-Pose YOLO26s-seg` (`imgsz=512`, `conf=0.35`) + `person_radius = 0` (Auto Narrow-band Morphology + Guided Filter) + `YOLO26n-pose` (`imgsz=512`) + `validate_person_input` | `upper_core.py`, `core/human_analysis/analyzer.py` |
| **Chế độ mặc** | `wear_mode = "auto"` (`layer` cho `gile/vest/blazer/jacket_zip` với Torso-Only Arm-Lock; `replace` cho các áo còn lại kèm phát hiện tâm cẳng tay) | `core/controller.py`, `core/warping/catvton_engine.py` |
| **Engine ghép thử đồ** | `tryon_engine = "catvton"` (`quality="fast"`, Full-frame `768×1024`, `steps=20`, `CFG=2.5`, `eta=1.0`, `seed=42`, `sd-vae-ft-mse` FP32) | `core/warping/catvton_engine.py` |
| **Khóa bảo vệ hậu xử lý** | DIP Post-Guard (`erode 5×5` + `GaussianBlur 11×11` chỉ trong `agnostic_mask`, khóa cứng pixel gốc mặt/tóc/bàn tay/vùng ngoài `protected_max_abs_diff = 0`) | `core/warping/catvton_engine.py` |
| **Bảo toàn màu sắc** | `color_preserve_method = "adaptive_cielab"` dùng `Male YOLO26s-seg` tách `synth_cloth_mask` trên ảnh đầu ra + nối gấu xám trung tính + kiểm soát $\Delta E_{00}$ (CIEDE2000) | `core/compositing/color_preserve.py` |
| **Bảo toàn Logo & Chi tiết** | `preserve_logo_detail = True` (quét lõi thân áo bằng khoảng cách Lab, bỏ qua áo caro/sọc khi `MAD >= 16.0` hoặc `area > 45%`; Chế độ A: `sharpen_3d_in_place` Unsharp Mask 0 dịch chuyển; Chế độ B: khôi phục emblem nhỏ qua 4 cổng an toàn) | `core/compositing/detail_preserve.py` |
| **Đánh giá độ vừa vặn** | `assess_visual_fit` (điểm trực quan 0–100 theo 7 trọng số giải thích được, có cảnh báo không thay thế size vật lý S/M/L/XL) | `core/evaluation/visual_fit.py` |

### 1.2. Bản đồ Ánh xạ 1-1 giữa 7 Chương Giáo trình (`Docs/`) và FITQKM

| Chương giáo trình (`Docs/`) | Nội dung cốt lõi trong slide PGS.TS. Hoàng Văn Dũng | Hiện diện trong cấu hình mặc định FITQKM | Hiện diện trong Classic DIP / Tab Kiểm tra |
|---|---|---|---|
| **C1 — Introduction** (`C1-Introduction.pdf`, 60 tr.) | 3 mức xử lý ảnh (Low/Mid/High-level), 9 giai đoạn DIP (Acquisition → Enhancement → Color → Morphology → Segmentation → Description → Recognition), OpenCV | Chuỗi kiến trúc phân tầng đúng 3 mức Low → Mid → High; đọc ảnh EXIF & chuẩn hóa không gian màu RGB/LAB/HSV qua OpenCV | Toàn bộ pipeline Classic DIP là bản cài đặt tường minh đầy đủ 9 giai đoạn DIP |
| **C2 — Spatial Domain Filter** (`C2-Spatial Domain Filter.pdf`, 102 tr.) | Biến đổi cường độ (Gamma, Contrast Stretching), Histogram (Equalization, Matching, Local), Lọc không gian (Box, Gaussian, Median), Shading Correction, **Làm nét (Laplacian, Unsharp Masking & High-Boost, Sobel)** | `GaussianBlur` làm mềm biên `agnostic_mask`, **Unsharp Masking (`sharpen_3d_in_place`)** cho logo 3D, **Adaptive CIELAB** (nâng cấp vượt trội Histogram Matching), lọc cạnh bảo toàn biên **Guided Filter** | Data Augmentation (Gamma, Brightness/Contrast, Gaussian Blur/Noise), `edge_aware` luminance harmonization, `sobel` tính góc/độ nét, `feather`/`gaussian` compositing |
| **C3 — Frequency Domain** (`C3_Imagenhencement_FrequenyeDomain.pdf`, 70 tr.) | 2D DFT/IDFT, Định lý tích chập ($f * h \Leftrightarrow F \cdot H$), Lọc thông thấp (Ideal/Butterworth/Gaussian), Lọc thông cao (Ideal/Butterworth/Gaussian) | Khái niệm **tách tần số cao/thấp** áp dụng qua **Unsharp Masking** (chỉ tăng cường chi tiết tần số cao của logo, giữ nguyên nền chiếu sáng tần số thấp) & **Chromaticity/Illumination Split** | **Multi-band Blending** (`Laplacian Pyramid` 4 tầng — phân tách băng tần đa tỉ lệ tương đương hệ lọc thông dải tần số) |
| **C4 — Morphological Image Processing** (`C4_Morphological Image Processing.pdf`, 55 tr.) | Structuring Element $B$, Erosion, Dilation, Opening, Closing, Hit-or-Miss, **7 thuật toán cơ bản**: Boundary Extraction, Region Filling, Connected Components, Convex Hull, Thinning, Thickening, Skeletons | Trực tiếp dùng: `Erosion` (lõi thân tìm logo, co biên an toàn), `Dilation` (nới `agnostic_mask`, giải phóng cổ cũ), `Opening/Closing` (khử nhiễu, hàn lỗ hổng, đóng `agnostic_mask` thích nghi theo `gile`), **Boundary Extraction** (`Boundary F1`), **Connected Components** (`refine_product_mask`, nối gấu xám, lọc đảo logo), **Region Filling** (có điều kiện) | `Convex Hull / Convexity Defects` phân tích khe nách/đường bao, `Distance Transform` làm mềm biên, `Radius 0..3` trong Tab Kiểm tra Người mẫu |
| **C5 — Segmentation** (`C5_Segmentation.pdf`, 74 tr.) | Edge Detection (Sobel, Laplacian, LoG, Canny), Thresholding (Global, Otsu, Adaptive), Region-Based (Region Growing, Split & Merge), **New Approaches (Watershed, Semantic Segmentation)** | **Hybrid Segmentation** (kết hợp **Semantic Segmentation** bằng `ResNet18-UNet 384` + `YOLO26s-seg` với **Thresholding** xác suất, **Region Growing/Flood Fill** dự phòng & **Guided Filter** tinh chỉnh biên); phân tách cổ áo bằng quy hoạch động trên biên ảnh + màu | Tab Kiểm tra Sản phẩm giữ đủ 6 chế độ: `Flood Fill` (Region Growing), `LAB Thresholding` (Otsu/Adaptive), `GrabCut` (Graph-cut/GMM), `Auto traditional`, `U-Net`, `Hybrid` |
| **C6 — Feature Extraction** (`C6_FeatureExtraction.pdf`, 114 tr.) | Shape Moments & TRS invariants, Haar-like & Integral Image, PCA/LDA/LBPH, SIFT (DoG, 128-D), SURF, HOG + Linear SVM + NMS | Phân tích hình dạng (Shape Descriptors: `armhole_slope`, `seam_ratio`, `bot_notch`, `placket_ratio`, `vneck_depth_frac`) nhận diện mù áo gile; trích xuất đặc trưng sâu qua Backbone `ResNet18` / `CSPDarknet (YOLO)` / `Self-Attention` của CatVTON | Đánh giá bảo toàn logo bằng đối sánh điểm đặc trưng (**ORB/Feature Matching** tương tự SIFT/SURF) & SSIM; NMS trong phát hiện bounding box YOLO |
| **C7 — Pattern Recognition** (`C7_PatternRecognition.pdf`, 91 tr.) | SVM (Hard/Soft margin, Lagrange, KKT), ANN (Backpropagation), **Deep CNN** (LeNet, AlexNet, VGG, GoogLeNet, Faster R-CNN, EfficientNet, Conv2D, MaxPooling, Dense, Train/Test split) | Ứng dụng trực tiếp tiến hóa Deep CNN hiện đại: **ResNet18-UNet** (Skip Connection + Residual Block), **YOLO26s-seg** & **YOLO26n-pose** (One-stage CNN thời gian thực nâng cấp từ R-CNN/Faster R-CNN), **CatVTON** (Latent Diffusion UNet + Self-Attention) | Baseline phân loại & đánh giá định lượng theo chuẩn chia tập `Train / Val / Test` khóa cứng, chống rò rỉ dữ liệu |

---

## 2. SO SÁNH CHI TIẾT CẤU HÌNH MẶC ĐỊNH VỚI TỪNG CHƯƠNG GIÁO TRÌNH (C1 → C7)

### Chương 1: Giới thiệu Xử lý ảnh số (`C1-Introduction.pdf`)
- **Lý thuyết giáo trình:** Chia bài toán thành 3 tầng: **Low-level** (Ảnh → Ảnh: khử nhiễu, lọc sắc nét), **Mid-level** (Ảnh → Thuộc tính: phân vùng, trích xuất đường biên, nhận diện đối tượng), **High-level** (Hiểu ngữ cảnh hình ảnh).
- **Áp dụng & Nâng cấp trong FITQKM:**
  - *Low-level:* Đọc ảnh chuẩn hóa EXIF, chuyển đổi không gian màu RGB ↔ CIELAB D65 ↔ HSV, Guided Filter, Unsharp Masking.
  - *Mid-level:* Phân vùng sản phẩm (`ResNet18-UNet + Hybrid`), phân vùng người (`Male YOLO26s-seg`), trích xuất 17 khớp xương (`YOLO26n-pose`), trích xuất đặc trưng hình dạng áo gile & vùng logo.
  - *High-level:* Hiểu ngữ nghĩa mặc đồ (**Replace Mode** vs **Layer Mode**), kiểm tra tư thế hợp lệ, sinh nếp gấp vải 3D khớp vật lý qua CatVTON, và đánh giá độ vừa vặn trực quan (`Visual Fit`).
- **Điểm mạnh / Điểm yếu:** Cấu trúc mô-đun theo đúng 3 tầng giúp dễ gỡ lỗi từng bước (lưu 13 ảnh trung gian để chẩn đoán lỗi), không biến đồ án thành "hộp đen gọi 1 API AI duy nhất". Điểm yếu: nhiều tầng nối tiếp nên sai số ở tầng Mid-level (ví dụ phân vùng sai cổ áo hoặc xác định sai kiểu tay áo) có thể lan truyền xuống tầng High-level — vì vậy FITQKM phải bổ sung các chốt kiểm định (Pose Validation, Q-score fallback, DIP Post-Guard).

### Chương 2: Lọc trong Miền Không gian (`C2-Spatial Domain Filter.pdf`)
- **Lý thuyết giáo trình:**
  1. *Histogram Equalization & Histogram Matching* (khớp phân bố mức xám/màu giữa ảnh nguồn và ảnh đích).
  2. *Lọc làm mượt tuyến tính (Box, Gaussian)* & phi tuyến (*Median*).
  3. *Làm nét không gian:* Laplacian, **Unsharp Masking & High-Boost Filtering** ($g_{\text{mask}} = f - \bar{f}$, $g = f + k \cdot g_{\text{mask}}$), Gradient bậc 1 (Sobel/Prewitt).
  4. *Shading Correction:* chia ảnh cho thành phần chiếu sáng tần số thấp ước lượng bằng lọc thông thấp.
- **Phần nào là nâng cấp của phần nào trong FITQKM?**
  1. **`Adaptive CIELAB Color Preservation` (`color_preserve.py`) là bản nâng cấp trực tiếp của *Histogram Matching* & *Shading Correction* (C2):**
     - *Tại sao không dùng Histogram Matching của C2?* Histogram Matching khớp toàn bộ phân bố RGB của áo mới sang áo cũ hoặc ảnh người mẫu → **làm biến màu sản phẩm nghiêm trọng** (áo đỏ thành nâu, áo đen thành xám be nếu mẫu mặc áo sáng). Trong thử đồ thương mại điện tử, màu sản phẩm là chân lý (Ground Truth).
     - *Cách FITQKM nâng cấp:* Chuyển sang không gian cảm nhận đồng đều **CIELAB D65** (tách riêng độ sáng $L^*$ và sắc độ $a^*, b^*$). Chỉ khi đo được độ lệch màu $\Delta E_{00}$ thực sự vượt ngưỡng mới neo sắc độ $(a^*, b^*)$ về màu thật của sản phẩm, đồng thời chỉ cho phép độ sáng $L^*$ biến thiên có biên độ giới hạn ($\pm 12$ đơn vị) để **giữ nguyên nếp gấp và đổ bóng 3D** do CatVTON tạo ra.
     - *Minh chứng thực nghiệm:* Giảm trung vị $\Delta E_{00}$ trên áo phông trơn từ **`21.49` → `1.17`** (vượt xa chuẩn mắt người phân biệt $\le 3.0$), và trên toàn bộ 40 Test Case từ **`23.04` → `1.48`**.
  2. **`OpenCV Guided Filter` (`refine_product_mask` & `refine_person_mask`) là bản nâng cấp của *Box / Gaussian Smoothing* (C2):**
     - *Nhược điểm Box/Gaussian C2:* Lọc đẳng hướng (isotropic) — làm mờ cả nhiễu lẫn **đường biên áo**, khiến viền cổ/tay bị nhòe và dính nền.
     - *Nâng cấp Guided Filter:* Dùng chính ảnh màu gốc $I$ làm ảnh dẫn hướng (*guidance image*), thực hiện hồi quy tuyến tính cục bộ $q_i = a_k I_i + b_k$ trong cửa sổ $\omega_k$ nên chỉ làm mịn vùng phẳng và **bám chặt biên thật của vải**.
     - *Minh chứng:* Nâng Boundary F1 phân vùng sản phẩm từ `66.44%` (U-Net 192 cũ) lên **`97.00%`–`97.08%`** (ResNet18-UNet 384 + Guided Filter).
  3. **`sharpen_3d_in_place` (`detail_preserve.py`) ứng dụng trực tiếp & nâng cấp *Unsharp Masking* (C2):**
     - *Ứng dụng đúng công thức giáo trình:* $g = f + k \cdot (f - G_\sigma * f)$ trên kênh độ sáng $L^*$ của không gian CIELAB.
     - *Nâng cấp có kiểm soát:* Chỉ áp dụng **cục bộ đúng trên vùng pixel logo 3D đã được CatVTON sinh ra** (không làm nét cả vùng da hay nền gây nhiễu hạt), với độ lệch tọa độ $= 0$ nên loại bỏ 100% lỗi bóng ma 2D (*double-vision ghosting*) khi dán đè logo kiểu cổ điển.

### Chương 3: Tăng cường Ảnh trong Miền Tần số (`C3_Imagenhencement_FrequenyeDomain.pdf`)
- **Lý thuyết giáo trình:** Biến đổi Fourier 2D (DFT/IDFT), Định lý tích chập ($f * h \Leftrightarrow F \cdot H$), phân tách thành phần **tần số thấp** (chiếu sáng biến đổi chậm, màu nền tổng thể) và **tần số cao** (cạnh sắc, chữ in, họa tiết caro, nhiễu).
- **Áp dụng & Nâng cấp trong FITQKM:**
  - Cấu hình mặc định **không cần chạy trực tiếp `cv2.dft()` toàn ảnh** vì DFT toàn cục thiếu định vị không gian (lọc thông cao toàn ảnh sẽ gây hiện tượng gợn sóng *ringing effect* quanh biên áo và phóng đại nhiễu nén JPEG trên nền tường).
  - Thay vào đó, tư tưởng cốt lõi của Chương 3 (tách dải tần thấp – cao) được hiện thực hóa theo hướng **định vị không gian – tần số (spatial-frequency localized)**:
    1. **Tách nền sáng tần số thấp vs chi tiết tần số cao** trong `chromaticity_illumination_split` và `sharpen_3d_in_place` (dùng Gaussian tương đương lọc thông thấp miền tần số vì biến đổi Fourier của hàm Gauss vẫn là hàm Gauss — không gây ringing như Ideal Filter trong slide C3!).
    2. **Multi-band Blending (Laplacian Pyramid 4 tầng)** trong Classic DIP (`core/compositing/blending.py`): phân rã ảnh thành 4 dải tần số (từ thô đến mịn), trộn rộng ở dải tần thấp (chuyển ánh sáng êm) và trộn hẹp ở dải tần cao (giữ họa tiết caro không bị mờ).
- **Điểm mạnh / Điểm yếu:** Không gây hiệu ứng gợn sóng *ringing* như Ideal LPF/HPF của C3, tính toán nhanh $O(N)$ theo không gian thay vì $O(N \log N)$ trên số phức.

### Chương 4: Xử lý Ảnh Hình thái học (`C4_Morphological Image Processing.pdf`)
- **Lý thuyết giáo trình:** Structuring Element $B$, Erosion ($A \ominus B$), Dilation ($A \oplus B$), Opening ($A \circ B$), Closing ($A \bullet B$), Hit-or-Miss, và **7 thuật toán cơ bản** (Slide 30): *Boundary Extraction*, *Region Filling*, *Extraction of Connected Components*, *Convex Hull*, *Thinning*, *Thickening*, *Skeletons*.
- **Vai trò xương sống trong cấu hình mặc định FITQKM (không thể thiếu dù dùng AI!):**
  1. **Erosion & Dilation thích nghi theo kích thước cơ thể ($sh\_w$ = chiều rộng vai):**
     - Không dùng kernel cố định $5\times 5$ hay $15\times 15$ cho mọi ảnh (vì ảnh 500px khác ảnh 2000px). Mọi bán kính structuring element hình elip (`MORPH_ELLIPSE`) đều tự co giãn theo tỉ lệ `sh_w` hoặc `min(bh, bw)`.
     - *Ví dụ thực tế:* `build_smart_agnostic_mask` dùng `Dilation` bán kính $0.10 \cdot sh\_w$ để xóa sạch đường viền cổ/gấu áo cũ; nhưng **chuyển từ `Closing 21×21` xuống `Closing 7×7`** riêng cho áo gile không tay để không làm lấp khe khoét nách!
  2. **Extraction of Connected Components (`cv2.connectedComponentsWithStats`):**
     - Loại bỏ các đốm nhiễu nền rời rạc trong `refine_product_mask` (chỉ giữ thành phần liên thông lớn hợp lệ, không ép cứng 1 thành phần duy nhất để tránh mất dây hoodie).
     - **Nối phần gấu áo xám trung tính** (`color_preserve.py`): khi mặc áo ngắn thay áo dài, CatVTON đôi khi sinh dải xám mờ dưới gấu; FITQKM dùng `Connected Components` 8-lân cận để chỉ hấp thụ đúng vùng xám dính liền với `synth_cloth_mask`, tuyệt đối không chạm vào tường hay quần.
     - Lọc bỏ vệt nẹp cúc áo, đường may dài hẹp và giữ lại đảo logo thật trong `detect_graphic_logo_regions`.
  3. **Region Filling có điều kiện (nâng cấp thuật toán Slide 33):**
     - Nếu chạy Region Filling mù quáng như giáo trình, mọi lỗ bên trong đường bao sẽ bị tô đặc → **phá hỏng khe hở giữa tay áo và thân áo dài tay, phá hỏng lỗ tay gile/áo ba lỗ**.
     - *Nâng cấp FITQKM:* Chỉ lấp các lỗ nhỏ hơn ngưỡng diện tích an toàn (`area_ratio`) nằm sâu bên trong vải (lỗ do chữ trắng/họa tiết sáng màu bị cắt nhầm), bảo toàn 100% khe tay và cổ chữ V.
  4. **Boundary Extraction (`A - (A ⊖ B)`, Slide 31):**
     - Dùng trực tiếp để tính thước đo định lượng **Boundary F1-score (BF1)** đánh giá độ sắc nét đường viền áo (điều mà chỉ số IoU vùng không nhìn thấy được).
- **Điểm mạnh / Điểm yếu:** Cực nhanh (<5 ms), hoàn toàn giải thích được bằng toán học tập hợp, sửa dứt điểm các lỗi biên và lỗi tô nhầm của mạng nơ-ron. Điểm yếu: nếu tham số structuring element không thích nghi với hình dạng loại áo (ví dụ dùng chung Closing lớn cho cả áo thun và gile) sẽ làm mất chi tiết lõm — điều FITQKM đã khắc phục bằng nhánh hình thái học thích nghi theo `sleeve_type`.

### Chương 5: Phân vùng Ảnh (`C5_Segmentation.pdf`)
- **Lý thuyết giáo trình:**
  1. Dựa trên gián đoạn: Point, Line, Edge Detection (*Sobel, Prewitt, Laplacian, LoG, Canny*).
  2. Phân ngưỡng (*Global Thresholding, Otsu, Adaptive Thresholding*).
  3. Dựa trên vùng (*Region Growing, Split & Merge / Quadtree*).
  4. Hướng tiếp cận mới (Slide 63–68): *Morphological Watersheds* và **Semantic Segmentation** (Slide 68!).
- **Phần nào là nâng cấp của phần nào trong FITQKM?**
  - **Thất bại của phương pháp cổ điển C5 trên bài toán thực tế:** Trên 10 ảnh Pilot Test của dự án (nhất là `tshirt_011.jpg` — áo trắng nền xám nhạt có họa tiết ngực, và `shirt_short_009.jpg`):
    - *Flood Fill (Region Growing C5)* đạt Mean IoU `86.96%`, nhưng **Min IoU tụt xuống `7.08%`** (nước tràn vào trong áo trắng vì ngưỡng màu không phân biệt được áo trắng với nền xám).
    - *LAB Thresholding (Thresholding C5)* đạt Mean IoU `81.21%`, **Min IoU `2.05%`**.
    - *GrabCut* đạt Mean IoU `80.98%`, **Min IoU `1.57%`**.
  - **Nâng cấp của FITQKM — `Hybrid Product Segmentation` & `Male Strict-Pose YOLO26s-seg`:**
    - Đưa mục **"Semantic Segmentation"** ở cuối Chương 5 thành bộ lõi chính: dùng **ResNet18-UNet 384** (cho sản phẩm) và **YOLO26s-seg** (cho người mặc) để hiểu *ngữ nghĩa hình dáng chiếc áo* bất kể tương phản thấp.
    - Nhưng **không vứt bỏ thuật toán cổ điển C5**: kết hợp thành cơ chế **Hybrid có kiểm soát** — chấm điểm chất lượng mask không cần Ground Truth (`assess_mask_quality` dựa trên diện tích, chạm viền, số thành phần liên thông, tương quan biên ảnh gốc); chỉ khi mạng nơ-ron bị suy biến bất thường mới kích hoạt dự phòng Flood Fill/Auto, đồng thời dùng Guided Filter để tinh chỉnh đường biên.
  - **Minh chứng thực nghiệm (trên đúng 10 ảnh Pilot Test):**
    - `ResNet18-UNet 384 + Refine`: Mean IoU **`99.24%`**, Dice **`99.62%`**, Boundary F1 **`97.00%`**, Min IoU **`97.93%`** (cứu `tshirt_011.jpg` từ `26.72%` → `97.93%`!).
    - `Male YOLO26s-seg` (55 ảnh test nam): Strict Mean IoU **`97.05%`** (baseline cũ `91.43%`), Min IoU **`93.30%`** (baseline cũ `0.00%`), thời gian chỉ **`14.1 ms`**.

### Chương 6: Trích xuất Đặc trưng (`C6_FeatureExtraction.pdf`)
- **Lý thuyết giáo trình:** Hình dạng bằng Moments & bất biến TRS, Haar-like & Integral Image, PCA/LDA/LBPH, **SIFT** (DoG + 128-D), **SURF**, **HOG** (Histogram of Oriented Gradients + Linear SVM + NMS).
- **Áp dụng & Nâng cấp trong FITQKM:**
  1. **Đặc trưng hình học thủ công (*Handcrafted Shape Descriptors*, tinh thần mục 2 Chương 6):**
     - Trong `core/garment_analysis/semantics.py`, bộ nhận diện mù áo gile (`_infer_geometry_type`) trích xuất 5 đặc trưng hình dạng bất biến tỉ lệ: `armhole_slope = w25 - w10` (độ loe nách), `seam_ratio` (tỷ lệ đường nách/vai), `bot_notch` (vết xẻ gấu vest/gile), `placket_ratio` (trục hàng cúc/khóa kéo giữa ngực), và `vneck_depth_frac` (độ sâu cổ chữ V).
     - *Kết quả:* Đưa độ nhạy nhận diện áo gile mù từ **`0%` → `100%`** trên Pilot GT (3/3) và clean men's gile (6/6), chỉ `1.9%` báo động giả trên áo không phải gile — **không cần train thêm bất kỳ mạng phân loại nào**.
  2. **Nâng cấp từ SIFT/HOG sang Đặc trưng học sâu (*Deep Learned Features*):**
     - SIFT/HOG dựa trên gradient cục bộ cố định, rất dễ gãy khi quần áo bị nhăn, đổi góc sáng hoặc áo trơn không có góc cạnh (không tìm được keypoint SIFT trên áo thun trơn!).
     - FITQKM sử dụng đặc trưng đa tỉ lệ học từ dữ liệu của **ResNet18** (Product U-Net), **YOLO26** (Person Seg + 17 Pose Keypoints thay thế HOG+SVM phát hiện người), và **Self-Attention** trong CatVTON (tự học sự tương ứng điểm-điểm giữa ảnh áo phẳng và cơ thể người).
     - Đặc trưng điểm tương đồng kiểu SIFT/ORB vẫn được dùng làm **thước đo đánh giá khách quan** (`Feature Matching`) để kiểm chứng khả năng bảo toàn logo/họa tiết trong `fidelity_metrics.py`.

### Chương 7: Nhận dạng Mẫu & Học sâu (`C7_PatternRecognition.pdf`)
- **Lý thuyết giáo trình:** SVM, ANN (Backpropagation, hàm kích hoạt), **Deep CNN** (LeNet → AlexNet → VGG → GoogLeNet → R-CNN/Faster R-CNN → EfficientNet; các lớp `Conv2D`, `MaxPooling`, `Flatten`, `Dense`; chia tập Train/Test 70/30).
- **Áp dụng & Nâng cấp trong FITQKM:**
  1. **Từ VGG/ResNet (C7) → `ResNet18-UNet`:** Mở rộng CNN phân loại ảnh sang kiến trúc Encoder–Decoder có *Skip Connection* để phân vùng đến từng điểm ảnh (*pixel-wise classification*), dùng hàm mất mát `BCE + Dice + Boundary Loss` và Mixed Precision.
  2. **Từ R-CNN / Faster R-CNN (C7) → `YOLO26s-seg` & `YOLO26n-pose`:** Chuyển từ kiến trúc 2 giai đoạn chậm chạp (Region Proposal + Classify) sang 1 giai đoạn (One-stage) vừa định vị, vừa sinh mask phân vùng và 17 khớp xương chỉ trong `~14–20 ms`.
  3. **Từ Discriminative CNN (C7) → Generative Latent Diffusion (`CatVTON`):** Các mạng ở Chương 7 chỉ làm bài toán *phân biệt/phân loại* (Discriminative: ảnh → nhãn/mask), chưa thể *tổng hợp pixel mới* (như nếp gấp vải 3D, đổ bóng cơ thể, tái tạo da cẳng tay khi đổi từ áo dài tay sang ngắn tay). CatVTON là bước nâng cấp sang mô hình **sinh ảnh có điều kiện (Conditional Generative Model)** để giải quyết giới hạn vật lý mà phép biến dạng 2D (Affine/TPS) không thể làm được.
  4. **Kỷ luật dữ liệu nâng cấp từ 70/30 của C7:** Áp dụng chia tập chuẩn khoa học 3–4 tầng (`Train / Validation / Dev Benchmark / Locked Independent Final Test`), kiểm tra trùng lặp bằng `SHA-256`, nhóm theo SKU, **tuyệt đối không dùng ảnh Test để chọn tham số hay huấn luyện**.

---

## 3. ĐÁNH GIÁ TOÀN BỘ THÔNG SỐ & TÍNH NĂNG NGOÀI CẤU HÌNH MẶC ĐỊNH

Trong giao diện `desktop.py` và `core/controller.py`, bên cạnh cấu hình mặc định tối ưu nhất, dự án vẫn giữ một hệ sinh thái các thông số và chế độ phụ trợ. Bảng dưới đây giải thích rõ **ý nghĩa từng tính năng**, **tại sao vẫn giữ lại trong mã nguồn**, và **mức độ phù hợp khi trình bày trong báo cáo môn Xử lý ảnh số**.

| Nhóm tính năng ngoài mặc định | Các lựa chọn / Thông số cụ thể | Ý nghĩa kỹ thuật | Tại sao vẫn giữ trong dự án? | Đánh giá độ phù hợp cho Báo cáo môn DIP |
|---|---|---|---|---|
| **1. Engine thay thế** | `Classic DIP Baseline (~1.5s)` và `CatVTON High (35 steps)` | - **Classic DIP:** 100% xử lý ảnh truyền thống (Piecewise Affine Warp + Skin-aware Inpaint + Edge-aware Compositing), chạy CPU được, chỉ ~155 MB VRAM.<br>- **CatVTON High:** Tăng bước khử nhiễu DDIM từ 20 → 35 bước (~40s) cho chi tiết vải mịn hơn nhẹ. | 1. **Đối chứng khoa học (Baseline):** Chứng minh trực tiếp trước giảng viên CatVTON giải quyết được lỗi nào của ghép hình học 2D (nếp gấp, che khuất, đổi tay dài→ngắn).<br>2. **Dự phòng phần cứng:** Máy không có GPU vẫn chạy được app 100% offline. | **RẤT PHÙ HỢP — NÊN NHẤN MẠNH.** Thể hiện đúng tinh thần đồ án môn học: không lệ thuộc mù quáng vào 1 model AI, có baseline DIP tự cài đặt để so sánh định lượng. |
| **2. Thuật toán Biến dạng (`Warp`, 4 loại)** | `similarity`, `affine`, `piecewise_affine` (mặc định DIP), `tps` (Thin Plate Spline $\lambda=0.12$) | - `similarity` (4 bậc tự do: tịnh tiến, xoay, tỉ lệ đều) → cứng, lệch vai.<br>- `affine` (6 bậc tự do) → kéo toàn cục, méo tay.<br>- `piecewise_affine` (lưới tam giác Delaunay) → biến dạng cục bộ tốt (`NME=0.0065`, `fold=0.46%`).<br>- `tps` → nội suy trơn nhưng dễ gập méo (`fold=1.79%`) nếu điểm đích lệch. | Phục vụ **Ablation Study Giai đoạn 5** và minh họa trực quan trong *Research Mode* sự đánh đổi giữa độ khớp điểm mốc và độ méo hình học (Jacobian Determinant). | **RẤT PHÙ HỢP (Mục Thực nghiệm / So sánh).** Chỉ lưu ý giải thích rõ với giảng viên: 4 bộ Warp này chạy trong nhánh *Classic DIP* và dùng làm khung tham chiếu cho Logo Gate, không phải bộ biến dạng bên trong CatVTON. |
| **3. Thuật toán Phục hồi vùng lộ (`Inpaint`, 3 loại)** | `telea` (Fast Marching), `navier_stokes` (Fluid PDE), `skin_aware_hybrid` (mặc định DIP: tái tạo da hình trụ Lambertian trong Lab + Telea nền) | Xóa phần áo cũ lộ ra khi áo mới ngắn/hẹp hơn (nhất là tay dài → tay ngắn hoặc cổ rộng). | `telea` và `navier_stokes` là thuật toán OpenCV chuẩn kinh điển nhưng tô nền tường lẫn sang da gây loang màu; giữ lại để **chứng minh ưu thế của `skin_aware_hybrid`** trong Classic DIP và so sánh với khả năng tái tạo da sinh ảnh của CatVTON. | **RẤT PHÙ HỢP (Mục So sánh Baseline).** Ghi điểm cao vì cho thấy sinh viên hiểu bản chất màu da trong CIELAB và hạn chế của Telea/Navier-Stokes. |
| **4. Thuật toán Ghép ảnh (`Composite`, 7 loại)** | `hard`, `alpha`, `feather`, `gaussian`, `multiband` (Laplacian Pyramid 4 tầng), `poisson` (`seamlessClone`), `edge_aware` (mặc định DIP) | 7 kỹ thuật hòa trộn ảnh kinh điển từ thô đến nâng cao. | Là **bằng chứng thực nghiệm đắt giá nhất cho Chương 2–3**: chứng minh `poisson` tuy nổi tiếng nhưng làm **sai màu áo cực nặng ($\Delta E_{00} = 25.14$)** vì ép gradient vùng áo hòa theo nền cơ thể; còn `edge_aware` giữ đúng màu ($\Delta E_{00} = 0.27$) với biên mượt 2px. | **CỰC KỲ PHÙ HỢP — ĐIỂM SÁNG BÁO CÁO.** Liên kết trực tiếp Chương 2 (Gaussian/Alpha) và Chương 3 (Laplacian Pyramid Multi-band). |
| **5. Chế độ Bảo toàn Màu (`Color Preservation`, 5 loại)** | `none`, `alpha_border_only`, `lab_l_bounded`, `chromaticity_illumination_split`, `adaptive_cielab` (mặc định) | Cho phép bật/tắt và so sánh 5 chiến lược giữ màu sản phẩm sau ghép. | Phục vụ **Ablation Study 5 phương án** (bắt buộc để chứng minh không chọn thuật toán theo cảm tính): `none` ($\Delta E=23.04$) vs `alpha_border_only` (mất nếp gấp 3D) vs `lab_l_bounded` vs `chromaticity_illumination_split` vs `adaptive_cielab` ($\Delta E=1.48$, giữ 3D đẹp nhất). | **CỰC KỲ PHÙ HỢP.** Trực tiếp chứng minh hiệu quả cải tiến bằng chỉ số chuẩn quốc tế CIEDE2000 ($\Delta E_{00}$). |
| **6. Bật/tắt Bảo toàn Logo (`preserve_logo_detail`) & Chế độ mặc (`wear_mode`)** | `preserve_logo_detail`: True/False;<br>`wear_mode`: `auto` / `replace` / `layer` | - Bật/tắt hậu xử lý sắc nét logo 3D.<br>- Ghi đè thủ công `replace` (thay áo) hay `layer` (mặc chồng ngoài áo sơ mi/thun cho gile/vest/blazer). | - Cho phép kiểm chứng tác động độc lập của module Logo (Ablation).<br>- `wear_mode` thủ công giúp người dùng kiểm soát trường hợp muốn mặc áo khoác/gile theo kiểu mở hay thay thế hoàn toàn. | **PHÙ HỢP.** Nên trình bày ngắn gọn như cơ chế kiểm soát nghiệp vụ và ablation. |
| **7. Thông số Phom dáng (`width_scale`, `length_scale`: `0.85..1.25`)** | Thanh trượt chỉnh tỉ lệ bề rộng & chiều dài áo (mặc định `1.0`) | Cho phép điều chỉnh trực tiếp kích thước áo khi ghép (rộng/ôm hơn, dài/ngắn hơn) trong nhánh **Classic DIP**. | Giúp mô phỏng dáng áo *slim-fit* vs *oversize* một cách giải thích được bằng hình học trong Classic DIP. | **CẦN GIẢI THÍCH KHÉO KHI VẤN ĐÁP.** Phải nói rõ: thông số này tác động trực tiếp lên lưới biến dạng của nhánh **Classic DIP**; còn ở chế độ mặc định **CatVTON**, phom dáng tự học từ hình ảnh sản phẩm và khung xương, không nên nói sai là thanh trượt làm co giãn latent của CatVTON. |
| **8. Tab Kiểm tra Người mẫu (`Radius 0..3` & `Vẽ vùng bảo vệ thủ công`)** | `person_radius`: `0` (Auto), `1`, `2`, `3`; cọ vẽ tay khóa vùng cần bảo vệ | - `Radius 0..3`: điều chỉnh độ rộng dải hẹp hình thái học + Guided Filter khi tinh chỉnh mask người mẫu.<br>- `Manual Mask`: người dùng tự tô vùng tóc dài, dây chuyền, đồng hồ hoặc vùng nhạy cảm để khóa cứng (`protected_region_mask`). | - Cho phép kiểm tra chất lượng phân vùng `Male YOLO26s-seg` độc lập trước khi thử đồ.<br>- Giải quyết ngoại lệ thực tế (*human-in-the-loop*) khi ảnh đầu vào có vật che khuất nhẹ. | **RẤT PHÙ HỢP (Liên hệ Chương 4 Morphology).** Demo rất trực quan trước giảng viên khi chuyển đổi `Radius` và vẽ vùng bảo vệ. |
| **9. Tab Kiểm tra Sản phẩm (6 chế độ Seg + Trọng số `.pt` + So sánh GT)** | `Hybrid`, `Product U-Net`, `Auto traditional`, `Flood Fill`, `Lab + Flood Fill`, `Lab + GrabCut`; nạp file `.pt` & mask GT tùy chọn | Cho phép chạy riêng và so sánh trực quan cả 6 phương pháp phân vùng (từ truyền thống Chương 5 đến U-Net Chương 7 và Hybrid) ngay trên app Desktop, tính tức thời IoU, Dice, Boundary F1, thời gian. | Là **phòng thí nghiệm trực quan** ngay trong ứng dụng giúp giảng viên kiểm chứng sống trên bất kỳ ảnh áo khó nào (như `tshirt_011.jpg` áo trắng nền xám) mà không cần mở terminal. | **ĐIỂM CỘNG CỰC LỚN CHO BÁO CÁO MÔN DIP.** Minh chứng sống động cho sự tiến hóa từ Chương 4–5 sang Chương 7. |
| **10. Chế độ Nghiên cứu (`Research Mode`)** | Bật/tắt hiển thị các ảnh trung gian (mask, landmarks, agnostic mask, bảng chỉ số kỹ thuật, VRAM, thời gian) | Giao diện người dùng cuối gọn nhẹ (chỉ xem ảnh kết quả + Visual Fit); khi bật Research Mode hiện toàn bộ các tầng xử lý ảnh trung gian. | Phục vụ trực tiếp việc **báo cáo đồ án, gỡ lỗi và chứng minh minh bạch quy trình** mà không làm rối giao diện ứng dụng thực tế. | **RẤT PHÙ HỢP.** Khi bảo vệ đồ án, **nên bật sẵn Research Mode** để giảng viên nhìn thấy đủ các mặt nạ, điểm mốc và chỉ số $\Delta E_{00}$ / thời gian / VRAM. |

> **Tổng kết đánh giá cho báo cáo môn học:** Không có tính năng nào bị dư thừa vô nghĩa sau đợt tinh gọn kiến trúc (commit `0d2e949` đã xóa sạch mã web FastAPI/HTML và script cũ không dùng). Toàn bộ tính năng ngoài mặc định được giữ lại đều đóng **1 trong 3 vai trò chính đáng**: *(i) Baseline xử lý ảnh truyền thống để đối chứng khoa học (Ablation Study)*, *(ii) Công cụ kiểm định trực quan (Inspection / Research Mode) ngay lúc bảo vệ*, và *(iii) Dự phòng CPU / tương tác người dùng (Human-in-the-loop)*.

---

## 4. GIẢI PHẪU CHUYÊN SÂU MÔ HÌNH CATVTON (`mix-48k-1024`)

### 4.1. Các thuật toán bên trong CatVTON & Các lớp DIP bao bọc của FITQKM

CatVTON (*"CatVTON: Concatenation Is All You Need for Virtual Try-On with Diffusion Models"*, Chong et al., **ICLR 2025**, giấy phép `CC BY-NC-SA 4.0`) có triết lý kiến trúc cực kỳ tinh gọn: **loại bỏ hoàn toàn ReferenceNet, Image Encoder (CLIP/DINOv2), Text Encoder và Cross-Attention** — chỉ giữ lại **1 mạng Diffusion UNet duy nhất** và dùng **phép ghép không gian (Spatial Concatenation)** kết hợp **Self-Attention** để truyền đặc trưng từ áo sang người.

#### A. Các thuật toán lõi bên trong CatVTON (trọng số offline tại `models/pretrained/catvton/`, tổng `3.79 GB`)
1. **Variational Autoencoder (`stabilityai/sd-vae-ft-mse`, 334.7 MB, chạy FP32 không chia ô):**
   - Nén ảnh RGB độ phân giải $768\times 1024\times 3$ xuống không gian ẩn (*Latent Space*) nhỏ hơn $8\times$ theo mỗi chiều: $96\times 128\times 4$ (nhân hệ số chuẩn hóa `scaling_factor = 0.18215`).
   - *Tại sao FITQKM chọn `sd-vae-ft-mse` ở FP32 thay vì VAE gốc FP16?* Phiên bản `ft-mse` được tinh chỉnh bằng hàm mất mát MSE để **giữ sắc nét chữ nhỏ, logo và mắt/da**, còn chạy FP32 loại bỏ hiện tượng lệch màu xanh/xám và sai số lượng tử hóa trên vùng vải tối.
2. **Spatial Concatenation along Height (`concat_dim = -2`):**
   - Thay vì dùng mạng phụ trích xuất áo, CatVTON **nối thẳng tensor latent của người đã che áo (`masked_person`) với tensor latent của ảnh áo phẳng (`cloth`) theo trục chiều cao $H$**:
     $$Z_{\text{cond}} = \text{Concat}_{H}\big(E(I_{\text{agnostic}}),\; E(I_{\text{cloth}})\big) \in \mathbb{R}^{1 \times 4 \times 256 \times 96}$$
     $$M_{\text{concat}} = \text{Concat}_{H}\big(M_{\text{latent}},\; \mathbf{0}\big) \in \mathbb{R}^{1 \times 1 \times 256 \times 96}$$
   - Nửa trên là người cần mặc áo (có mask = 1 ở vùng áo cần sinh), nửa dưới là ảnh sản phẩm sạch (mask = 0 tức giữ nguyên làm tham chiếu).
3. **SD 1.5 Inpainting UNet (9 kênh đầu vào, 3.44 GB FP16) + `SkipAttnProcessor`:**
   - Đầu vào UNet gồm **9 kênh**: `4 kênh nhiễu latent` ($z_t$) + `1 kênh mask` ($M_{\text{concat}}$) + `4 kênh ảnh điều kiện` ($Z_{\text{cond}}$).
   - **Cắt bỏ hoàn toàn Cross-Attention (`attn2`):** Toàn bộ các lớp `attn2.processor` được thay bằng `_SkipAttnProcessor` (trả về nguyên `hidden_states`), nên không cần Text Encoder (tiết kiệm ~1–2 GB VRAM và loại bỏ nhiễu mô tả văn bản).
   - **16 khối Self-Attention (`attn1`, `mix-48k-1024/attention/model.safetensors` = `198.3 MB` ≈ `49.57 triệu` tham số):**
     $$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$
     Vì người và áo nằm chung trong một lưới không gian $256\times 96$, mỗi vị trí $(x, y)$ trên thân người (truy vấn $Q$) sẽ tự động "nhìn xuống" nửa dưới (khóa $K$ và giá trị $V$ của ảnh áo) để **tự học sự tương ứng hình học (implicit warping)**, kéo họa tiết, logo, đường sọc, nếp gấp và độ rủ 3D từ áo lên đúng vị trí vai–ngực–tay của người!
4. **DDIM Reverse Diffusion Scheduler (`DDIMScheduler`, $\eta = 1.0$, 20 bước mặc định):**
   - Bắt đầu từ nhiễu Gaussian chuẩn $z_T \sim \mathcal{N}(0, I)$, lặp 20 bước khử nhiễu ngược để dự đoán nhiễu $\hat{\epsilon}_\theta(z_t, t)$ và từng bước tái tạo ảnh latent rõ nét.
5. **Classifier-Free Guidance (`CFG = 2.5`):**
   - Chạy song song 2 nhánh mỗi bước (nhánh *unconditional*: ảnh áo bị thay bằng tensor $\mathbf{0}$; nhánh *conditional*: có ảnh áo thật):
     $$\hat{\epsilon}_{\text{cfg}} = \hat{\epsilon}_{\text{uncond}} + s \cdot (\hat{\epsilon}_{\text{cond}} - \hat{\epsilon}_{\text{uncond}}), \quad s = 2.5$$
   - Giúp khuếch đại độ bám sát hoa văn/kiểu dáng của ảnh áo gốc mà không làm cháy màu (nếu $s$ quá cao như $7.5$ sẽ bệt màu; $s=2.5$ là điểm cân bằng thực nghiệm của CatVTON).

#### B. Bốn lớp Xử lý ảnh số (DIP) do FITQKM thiết kế bao bọc CatVTON (yếu tố tạo nên chất lượng thực tế!)
Nếu chỉ chạy CatVTON thuần túy, ảnh đầu ra vẫn bị hàng loạt lỗi nghiêm trọng (lệch màu $\Delta E = 23.04$, áo gile bị sinh tay áo giả, mờ/mất logo, bị biến dạng mặt/tay hoặc sót gấu áo cũ). FITQKM đã giải quyết dứt điểm bằng 4 lớp DIP thuần túy:
1. **Tiền xử lý sản phẩm (Stage 2C + 3):** Tách nền sạch tuyệt đối bằng `ResNet18-UNet 384 + Guided Filter` đặt lên nền trắng chuẩn $255$ (84% khung 3:4) + nhận diện mù kiểu áo (`gile`/`sleeveless`/`short`/`long`) bằng đặc trưng hình dạng.
2. **Smart Pose-Guided Agnostic Mask (Stage 4–5):** Dùng `Male YOLO26s-seg` + 17 khớp `YOLO26n-pose` + phép hình thái học thích nghi để xây dựng mặt nạ che thông minh:
   - *Gile Layer Mode:* Đa giác thân trong đường nách + khóa cứng 2 cánh tay áo trong (`arm_protect_mask`) → **0% mọc tay giả**.
   - *Đổi tay dài → tay ngắn:* Lấy mẫu dọc **đúng trục tâm cẳng tay** (không chạm thân áo) để phát hiện có đang mặc tay dài không → xóa sạch cổ tay áo cũ, giữ nguyên cẳng tay trần nếu mẫu đang mặc áo ngắn tay.
3. **DIP Post-Guard (Stage 5):** Co biên `agnostic_mask` vào 2px (`erode 5×5`), làm mượt bằng `GaussianBlur 11×11` ($\sigma=3.0$) và **khóa cứng 100% pixel gốc** ở mặt, tóc, bàn tay, cổ trong, ngoài vùng mặt nạ (`protected_max_abs_diff = 0`).
4. **Hậu xử lý Bảo toàn Màu & Logo 3D (Stage 6–7):**
   - Chạy lại `Male YOLO26s-seg` (~20ms) trực tiếp trên ảnh CatVTON sinh ra để lấy `synth_cloth_mask` chính xác từng milimet → chạy `Adaptive CIELAB` (cộng nối gấu xám bằng Connected Components).
   - Chạy `detect_graphic_logo_regions` + `sharpen_3d_in_place` (Unsharp Masking trên kênh $L^*$) để làm sắc nét chữ/logo 3D mà không tạo bóng ma, kèm nhánh 4-cổng khôi phục emblem nhỏ nếu bị diffusion xóa mất.

---

### 4.2. So sánh trực diện CatVTON với Giáo trình Xử lý ảnh số (C1–C7)

| Trục kỹ thuật | Thuật toán trong Giáo trình (`Docs/C1–C7`) | Cơ chế tương ứng trong CatVTON | So sánh Ưu / Nhược điểm |
|---|---|---|---|
| **Không gian biểu diễn (C1, C3)** | Miền không gian pixel $f(x,y)$ (C1–C2) hoặc miền tần số Fourier $F(u,v)$ (C3) | Không gian ẩn nén $8\times$ qua **VAE** ($96\times 128\times 4$) | VAE nén thông tin ngữ nghĩa & giảm chi phí tính toán $64\times$ so với chạy diffusion trên pixel, nhưng gây mất nhẹ chi tiết cực nhỏ (chữ <8px) và lệch màu nhẹ → cần DIP hậu xử lý (`sd-vae-ft-mse` + `Adaptive CIELAB` + `Unsharp Masking`). |
| **Lọc không gian & Làm mịn/nét (C2)** | Tích chập với nhân cố định (Box, Gaussian, Median, Laplacian, Sobel) | Hàng chục lớp **Conv2D trọng số học được** bên trong UNet (phát triển từ C7 CNN) | Nhân cố định C2 minh bạch, nhanh (<2ms) nhưng không hiểu ngữ nghĩa vải/da; Conv2D học được trong UNet tự thích ứng ngữ cảnh nhưng cần GPU và khó giải thích trực tiếp từng kernel. |
| **Biến đổi ánh sáng & Màu sắc (C2)** | Gamma, Histogram Equalization/Matching, Shading Correction | Học phân bố ánh sáng toàn ảnh đồng thời khi khử nhiễu trong UNet | CatVTON tạo đổ bóng 3D & nếp nhăn cực tự nhiên (vượt xa C2), nhưng lại hay làm **trôi sắc độ gốc** ($\Delta E \approx 21–23$) do prior của Stable Diffusion → FITQKM phải dùng **Adaptive CIELAB** (nâng cấp C2) để kéo sắc độ về đúng chuẩn ($\Delta E = 1.48$). |
| **Hình thái học & Mặt nạ (C4)** | Erosion, Dilation, Opening, Closing, Connected Components, Region Filling | CatVTON **không tự tạo mask** — nó phụ thuộc hoàn toàn vào `agnostic_mask` đầu vào | **Bổ sung hoàn hảo:** Thuật toán C4 quyết định vùng nào CatVTON được vẽ và vùng nào bị cấm. Nếu không có C4 (`Torso-Only Arm-Lock`, `forearm centerline`), CatVTON thất bại trên áo gile và áo tay dài→ngắn. |
| **Phân vùng ảnh (C5)** | Canny, Otsu Threshold, Region Growing, Watershed, Semantic Segmentation | Không tự phân vùng người/áo; nhận đầu vào đã phân vùng sẵn | FITQKM dùng Semantic Segmentation (`ResNet18-UNet` + `Male YOLO26s-seg`) + Guided Filter cung cấp đầu vào siêu sạch (>97%–99% IoU), giúp CatVTON không bị nhiễm nhiễu nền. |
| **Trích xuất đặc trưng & So khớp (C6)** | SIFT, SURF, HOG, Moments (đặc trưng cục bộ thủ công) | **16 lớp Self-Attention (`attn1`)** trên tensor nối không gian `concat(person, cloth)` | SIFT/HOG không tìm được điểm tương ứng trên áo trơn hay vải bị gấp khúc 3D. Self-Attention tính tương đồng toàn cục giữa mọi cặp patch áo–người, vừa làm **tìm tương ứng** vừa làm **biến dạng (warping)** ngầm trong 1 bước. |
| **Biến dạng & Phục hồi vùng che khuất (C2–C5 mở rộng)** | Affine / Piecewise Affine / TPS (biến dạng 2D) + Telea / Navier-Stokes Inpainting | **Latent Diffusion Denoising (DDIM)** giải quyết đồng thời cả *Warping + Occlusion Inpainting + 3D Relighting* | Warp 2D + Telea chỉ kéo dãn phẳng ảnh áo nên không tạo được nếp gấp 3D, tay áo dễ gãy khi đổi dài↔ngắn và da tái tạo bị bệt. Diffusion giải quyết cả 3 bài toán cùng lúc nhưng chậm hơn (~22–30s vs 1.5s) và đòi hỏi ~4.9 GB VRAM. |
| **Học máy & Mạng sâu (C7)** | SVM, ANN, Deep CNN phân loại (LeNet, AlexNet, VGG, Faster R-CNN, EfficientNet) | **Generative Diffusion Model** (UNet + ResBlocks + Time Embedding + Self-Attention + VAE) | C7 tập trung mô hình phân biệt (*Discriminative* $P(y|x)$); CatVTON là mô hình sinh (*Generative* $P(x|c)$) ước lượng hàm điểm số phân bố dữ liệu ảnh thật qua chuỗi khử nhiễu. |

---

### 4.3. Dữ liệu CatVTON đã học & Vấn đề Domain Gap

#### A. Dữ liệu huấn luyện của mô hình gốc `zhengchong/CatVTON` (`mix-48k-1024`)
Theo bài báo chính thức **CatVTON (ICLR 2025)** và kho trọng số Hugging Face `zhengchong/CatVTON`:
1. **VITON-HD:** Bộ dữ liệu thử đồ thân trên độ phân giải cao ($768\times 1024$), gồm **11.647 cặp ảnh huấn luyện** và **2.032 cặp ảnh kiểm thử** (chủ yếu ảnh người mẫu nữ chụp studio + ảnh áo phẳng tách nền trắng).
2. **DressCode:** Bộ dữ liệu thử đồ toàn thân đa danh mục (áo thân trên, quần/váy thân dưới, đầm nguyên bộ) độ phân giải $768\times 1024$, gồm **48.392 cặp huấn luyện** và **5.400 cặp kiểm thử** (gồm cả ảnh nam và nữ, nhưng tỷ lệ ảnh nữ vẫn chiếm đa số).
3. **Checkpoint `mix-48k-1024` (đang dùng trong FITQKM):**
   - Được huấn luyện trên **tập trộn đa danh mục (~48k mẫu / tổng nguồn ~73k mẫu kết hợp từ VITON-HD + DressCode)** ở tầng độ phân giải cao **$768\times 1024$**, nhằm tăng mạnh khả năng tổng quát hóa trên nhiều kiểu trang phục và vóc dáng ngoài tập đơn lẻ.
   - **Cấu trúc mẫu dữ liệu học:** Mỗi mẫu là bộ 4 thành phần `(ảnh người thật I, ảnh áo phẳng C trên nền trắng, mặt nạ che vùng áo M, ảnh người đã che I_agnostic = I ⊙ (1 - M))`. Mục tiêu huấn luyện là dự đoán lại đúng ảnh người thật $I$ từ $(I_{\text{agnostic}}, M, C)$ — gọi là cơ chế **Self-Supervised / Paired Reconstruction**.

#### B. Vấn đề Domain Gap khi áp dụng vào phạm vi đồ án FITQKM & Cách xử lý
Vì `VITON-HD` và `DressCode` thiên về thời trang studio (đa số mẫu nữ, áo thun/sơ mi phổ thông, rất ít áo gile công sở nam mặc chồng áo sơ mi), khi chạy trực tiếp CatVTON vào phạm vi **mẫu nam đứng thẳng chính diện + áo gile + áo logo/màu trơn khắt khe**, đã phát sinh 4 hiện tượng *Domain Gap*:
1. **Trôi màu áo trơn** (do prior ánh sáng của SD 1.5 + cắt ROI hẹp làm lệch phân bố không gian huấn luyện $768\times 1024$) → FITQKM khắc phục bằng **Full-Frame `768×1024`** + **YOLO-masked Adaptive CIELAB** ($\Delta E_{00}$ giảm `23.04 → 1.48`).
2. **Áo gile bị mọc tay giả** (do mask che vùng vai/tay kiểu áo thun đánh lừa CatVTON nghĩ phải sinh tay áo) → FITQKM khắc phục bằng **Blind Gile Geometry Classifier** + **Torso-Only Arm-Lock** (`0%` tay áo giả).
3. **Chữ nhỏ/logo bị làm mềm nhẹ** (do nén VAE $8\times$) → FITQKM khắc phục bằng **Regime A `sharpen_3d_in_place` Unsharp Masking** (tăng độ sắc nét ngay trên tọa độ 3D, `0%` ghosting).
4. **Dải xám mờ dưới gấu áo / tay áo dài còn sót** → FITQKM khắc phục bằng **Forearm Centerline Mask** + **Connected-Component Gray Hem Absorption**.

---

### 4.4. Quy trình xử lý từng bước lúc Inference (kèm kích thước Tensor)

Sơ đồ luồng thực thi thực tế trong [`core/controller.py`](file:///D:/ThuAo/core/controller.py) và [`core/warping/catvton_engine.py`](file:///D:/ThuAo/core/warping/catvton_engine.py):

```mermaid
flowchart TD
    A["Ảnh Người mẫu (H×W×3 RGB) + Ảnh Sản phẩm (Hp×Wp×3 RGB)"] --> B["Stage 2C: ResNet18-UNet 384 + Guided Filter + Q-score Hybrid<br/>→ Product Mask (99.24% IoU) đặt trên nền trắng 255 (768×1024)"]
    A --> C["Stage 4: Male YOLO26s-seg (512px, 97.05% IoU) + YOLO26n-pose (17 khớp)<br/>→ Kiểm tra tư thế chuẩn + Worn Mask + Body Regions"]
    B --> D["Stage 3: Blind Geometry Semantics + DP Front Neckline<br/>→ garment_type, sleeve_type, wear_mode (Replace / Layer)"]
    C --> E["Stage 5a: Smart Pose-Guided Agnostic Mask (DIP Morphology)<br/>→ agnostic_mask + protected_mask (mặt, tóc, tay, cánh tay gile)"]
    D --> E
    B --> F["CatVTON Preprocessing:<br/>Pad Full-Frame 3:4 (768×1024), chuẩn hóa [-1, 1], masked_person = person * (1 - mask)"]
    E --> F
    F --> G["VAE Encoder (sd-vae-ft-mse, FP32):<br/>masked_latent (1×4×128×96) & cond_latent (1×4×128×96)"]
    G --> H["Spatial Concatenation along Height (dim=-2):<br/>masked_concat (1×4×256×96), mask_concat (1×1×256×96)"]
    H --> I["DDIM Reverse Diffusion Loop (20 steps, CFG=2.5, eta=1.0):<br/>UNet 9-ch input (2×9×256×96) → SkipAttn (attn2) + 16 CatVTON Self-Attn (attn1)"]
    I --> J["Split nửa trên (1×4×128×96) → VAE Decoder (FP32) → Unpad về H×W"]
    J --> K["Stage 5b: DIP Post-Guard<br/>erode(5×5) + GaussianBlur(11×11) + Khóa cứng protected_mask (diff=0)"]
    K --> L["Stage 6: Male YOLO26s-seg trên ảnh sinh ra (~20ms) → synth_cloth_mask<br/>+ Nối gấu xám (CC) → Adaptive CIELAB Color Preservation (ΔE=1.48)"]
    L --> M["Stage 7: Logo/Detail Preservation<br/>Regime A: Unsharp Mask 3D cục bộ (kênh L*) | Regime B: 4-Gate Compact Emblem"]
    M --> N["Ảnh Kết quả Cuối cùng + Visual Fit Score (0-100) + Metrics"]
```

**Chi tiết từng bước tính toán tensor trong `CatVTONEngine.synthesize()`:**
1. **Chuẩn hóa đầu vào (Full-Frame `768×1024`):**
   - `person_rgb` được đệm giữ đúng tỉ lệ 3:4 bằng màu trung vị viền studio (`INTER_AREA`) → `p_canvas (1024, 768, 3)`.
   - `agnostic_mask` đệm bằng `INTER_NEAREST` và nhị phân hóa cứng (`>= 128`) để tránh viền xám (*halo*).
   - `product_rgb` đã tách nền sạch đặt giữa khung trắng `255` chiếm `84%` kích thước → `c_canvas (1024, 768, 3)`.
   - Chuyển dải `[0, 255]` → `[-1.0, 1.0]`, tạo `masked_person_t = person_t * (mask_t < 0.5)`.
2. **Mã hóa Latent (`VAE Encode`, FP32):**
   - `masked_latent`: `[1, 4, 128, 96]` (nhân `0.18215`, ép sang FP16).
   - `cond_latent` (ảnh áo): `[1, 4, 128, 96]`.
   - `mask_latent`: nội suy Nearest về `[1, 1, 128, 96]`.
3. **Ghép nối Không gian (`concat_dim = -2`):**
   - `masked_latent_concat = cat([masked_latent, cond_latent], dim=-2)` → `[1, 4, 256, 96]`.
   - `mask_latent_concat = cat([mask_latent, zeros_like(mask_latent)], dim=-2)` → `[1, 1, 256, 96]`.
   - Chuẩn bị batch CFG đôi (`batch=2`): mẫu 0 đặt `cond_latent = 0` (*unconditional*), mẫu 1 giữ nguyên `cond_latent` (*conditional*).
4. **Vòng lặp Khử nhiễu DDIM (`20 bước`, `seed=42`):**
   - Khởi tạo nhiễu Gaussian `latents ~ N(0, I)` kích thước `[1, 4, 256, 96]`.
   - Tại mỗi bước thời gian $t$: ghép kênh `unet_in = cat([lat_in, mask_in, masked_in], dim=1)` kích thước `[2, 9, 256, 96]`.
   - UNet dự đoán `noise_pred` (`encoder_hidden_states=None`, bỏ qua `attn2`, chạy 16 lớp `attn1` đã tinh chỉnh).
   - Tính CFG: $\hat{\epsilon} = \hat{\epsilon}_0 + 2.5(\hat{\epsilon}_1 - \hat{\epsilon}_0)$.
   - Cập nhật `latents = scheduler.step(noise_pred, t, latents, eta=1.0)`.
5. **Tách ảnh người & Giải mã (`VAE Decode`, FP32):**
   - Cắt lấy nửa trên `latents[:, :, :128, :]` (vứt bỏ nửa dưới là ảnh sản phẩm), chia `0.18215`, giải mã về ảnh RGB `1024×768` rồi khôi phục đúng kích thước ảnh người gốc `H×W` (`INTER_CUBIC`).
6. **Chuỗi 3 tầng Hậu xử lý DIP:**
   - **DIP Post-Guard:** hòa trộn mượt chỉ bên trong `agnostic_mask` đã co 2px + gán cứng `final_rgb[protected_mask] = person_rgb[protected_mask]`.
   - **Adaptive CIELAB:** lấy `synth_cloth_mask` bằng `Male YOLO26s-seg` (~20ms) → giữ màu sản phẩm gốc với $\Delta E_{00}$ trung vị `1.48`.
   - **3D Logo Sharpening:** Unsharp Masking cục bộ trên kênh $L^*$ (`0` bóng ma) hoặc khôi phục emblem nhỏ qua 4 cổng an toàn.

---

### 4.5. Quy trình Train – Validation – Test (Phân tách Tầng Upstream vs Tầng FITQKM)

> **Lưu ý tối quan trọng khi vấn đáp:** Sinh viên phải **phân biệt rành mạch** phần nào là *mô hình pretrained do tác giả bài báo gốc huấn luyện* (FITQKM chỉ nạp trọng số đóng băng & kiểm định) và phần nào là *mô hình do chính nhóm FITQKM tự chuẩn bị dữ liệu, tự huấn luyện, validation và test độc lập*. Sự trung thực học thuật này ghi điểm rất cao trước hội đồng!

#### Tầng A: Quy trình Train / Val / Test của Mô hình Gốc CatVTON (Upstream — Chong et al., ICLR 2025)
FITQKM **KHÔNG huấn luyện lại (không fine-tune) CatVTON** vì 3 lý do kỹ thuật xác đáng: (1) Tập dữ liệu ghép đôi (*paired person + flat garment*) quy mô 48.000+ cặp vượt xa phạm vi và ngân sách thu thập của một đồ án môn học; (2) Fine-tune Diffusion độ phân giải $768\times 1024$ đòi hỏi GPU đa thẻ (A100 80GB), vượt giới hạn RTX 3060 12 GB + 11 GB RAM; (3) Các lỗi gặp phải (áo gile, lệch màu, mờ logo) đã chứng minh có thể khắc phục triệt để bằng **thuật toán Xử lý ảnh số (DIP)** ở tiền xử lý & hậu xử lý mà không làm hỏng khả năng tổng quát hóa của trọng số gốc.

Quy trình chuẩn của tác giả CatVTON khi tạo checkpoint `mix-48k-1024`:
1. **Training (Huấn luyện):**
   - Khởi tạo UNet từ `stable-diffusion-inpainting` (SD 1.5), đóng băng toàn bộ VAE và toàn bộ các khối Conv/ResBlock của UNet, **chỉ mở khóa huấn luyện đúng 16 khối Self-Attention (`attn1`) = 49.57M tham số** (~5.5% tổng số 899M tham số).
   - Loại bỏ Text Encoder và Cross-Attention (`attn2`).
   - Chiến lược huấn luyện tăng dần độ phân giải (*Progressive Training*): huấn luyện nền ở $512\times 384$, sau đó tinh chỉnh lên độ phân giải cao $1024\times 768$ trên tập trộn VITON-HD + DressCode (`mix-48k-1024`).
   - Bộ tối ưu: **AdamW**, learning rate cố định $1\times 10^{-5}$, **10% Conditional Dropout** (thay ảnh áo bằng tensor 0 ngẫu nhiên 10% để hỗ trợ CFG lúc suy luận), kết hợp kỹ thuật **DREAM** (*Diffusion Rectification and Estimation-Adaptive Models*) giúp giảm sai lệch giữa phân phối nhiễu huấn luyện và suy luận, giữ sắc nét chi tiết vải.
   - Hàm mất mát: MSE dự đoán nhiễu chuẩn của Latent Diffusion trên vùng mặt nạ kết hợp ghép không gian:
     $$\mathcal{L}_{\text{LDM}} = \mathbb{E}_{z_0, \epsilon \sim \mathcal{N}(0, I), t}\!\left[\,\|\epsilon - \epsilon_\theta(z_t, t, M_{\text{concat}}, Z_{\text{cond}})\|_2^2\,\right]$$
2. **Validation & Ablation (của bài báo gốc):**
   - Kiểm chứng chọn thành phần cần train (chỉ `attn1` đạt hiệu quả tương đương hoặc vượt train toàn UNet nhưng tốn VRAM giảm mạnh), chọn chiến lược `concat_dim=-2` (nối dọc) và ngưỡng `CFG=2.5`, `steps=20–50`.
3. **Testing (Đánh giá chuẩn của bài báo gốc):**
   - Đánh giá **Paired setting** (người mặc lại đúng áo đang mặc, có ảnh thật làm Ground Truth) bằng **SSIM ↑** và **LPIPS ↓**.
   - Đánh giá **Unpaired setting** (thử áo khác không có ảnh thật) bằng **FID ↓** và **KID ↓** trên 2.032 cặp test VITON-HD và 5.400 cặp test DressCode.

#### Tầng B: Quy trình Train / Validation / Test Thực tế do FITQKM Thực hiện trên RTX 3060 12 GB

FITQKM tự xây dựng, huấn luyện và đánh giá nghiêm ngặt trên **3 nhóm thực nghiệm tách biệt (chống data leakage 100%)**:

| Hạng mục tự thực hiện | Tập Train | Tập Validation | Tập Test độc lập (khóa cứng) | Cấu hình huấn luyện / Quy tắc đánh giá | Kết quả đạt được |
|---|---|---|---|---|---|
| **1. Product Segmentation (`ResNet18-UNet 384`)** | 15 ảnh Pilot GT đã duyệt (`approved`, có SHA-256) + Augmentation chuyên sâu (Flip, xoay nhỏ, thay nền gần màu vải, bóng đổ, nhiễu nén JPEG) | 5 ảnh Pilot GT (chọn Best Epoch, chọn độ phân giải 192→384, chọn Loss `BCE + Dice + Boundary`, chọn ngưỡng Hybrid) | 10 ảnh Pilot Benchmark (đã quan sát) + Kiểm tra trên 279 ảnh sản phẩm ngoài (bao gồm 19 áo gile) | AdamW, `imgsz=384`, Mixed Precision, lưu metadata vào `.pt`, chỉ augment tập Train, mask dùng `INTER_NEAREST` | Mean IoU **`99.24%`**, Dice **`99.62%`**, Boundary F1 **`97.00%`**, Min IoU **`97.93%`** (`tshirt_011`: `26.72% → 97.93%`), Pilot Gile IoU **`99.41%`** |
| **2. Person Segmentation (`Male Strict-Pose YOLO26s-seg`)** | **266 ảnh nam** chọn lọc tư thế đứng thẳng chính diện (loại bỏ hoàn toàn dữ liệu nữ cũ gây nhiễu) | **49 ảnh nam** (tự động chọn `best.pt`, chống overfit) | **55 ảnh nam độc lập** (chưa từng tham gia Train/Val; đối chứng trực tiếp với model cũ trên đúng 55 ảnh này) | `imgsz=512`, `batch=12`, `epochs=80`, augmentation nghiêm ngặt cho tư thế thẳng (`fliplr=0.5`, `degrees=2.0`, `scale=0.15`, `translate=0.05`, `mosaic=0.0`, `mixup=0.0`) | mAP50-95 **`90.4% → 99.3%`**, Strict Mean IoU **`91.43% → 97.05%`**, Min IoU **`0.00% → 93.30%`**, BF1 **`59.72% → 77.32%`**, tốc độ **`14.1 ms`** |
| **3. End-to-End Try-On (`CatVTON + DIP Guards` vs `Classic DIP`)** | **Không train lại CatVTON** (đóng băng `mix-48k-1024`) | **Tập Dev (`85` sản phẩm ngoài, `10` ca Ablation)** dùng để chọn 1 trong 5 thuật toán Color Preservation, ngưỡng `MAD=16.0` và quy tắc Gile Arm-Lock | **Tập Test khóa cứng (`194` sản phẩm ngoài chưa từng tinh chỉnh, tổng 279 SP × 3 mẫu nam = `837` cặp Classic DIP; `40` Test Case khóa cứng `TC-01..40`; và `58` ca kiểm định trực quan v2 gồm `TC-15..22` + `EXT-01..50`)** | Đánh giá đa chiều: $\Delta E_{00}$ (CIEDE2000), SSIM/ORB vùng logo, tỷ lệ mọc tay giả trên gile, kiểm tra `protected_max_abs_diff`, kiểm tra mắt trực quan trên contact sheet, đo thời gian & Peak VRAM | - **Gile Pass:** `0% → 87.5%` (7/8; 100% 7/7 Layer Mode, `0%` tay giả)<br>- **Màu $\Delta E_{00}$:** `23.04 → 1.48` (áo trơn `21.49 → 1.17`)<br>- **Logo & QA v2 (58 ca):** `100%` (58/58) `0` lỗi vùng bảo vệ, `100%` (58/58) `0` bóng ma, `96.6%` (56/58) `0` vết sẹo tam giác, `90.3%` (28/31) sạch tay dài→ngắn<br>- **Caro Regression:** `100%` giữ nguyên chất lượng<br>- **Hiệu năng:** `4.83–4.93 GB / 12 GB VRAM`, `22–30s`/ảnh |

---

## 5. CẨM NANG VẤN ĐÁP THỰC CHIẾN VỚI GIẢNG VIÊN (15 CÂU HỎI TRỌNG TÂM)

Dưới đây là 15 câu hỏi giảng viên môn Xử lý ảnh số (HCMUTE) rất hay đặt ra khi chấm đồ án có kết hợp mô hình Deep Learning, kèm **câu trả lời ngắn gọn, trúng trọng tâm giáo trình và có số liệu đối chứng**.

### Nhóm A: Liên hệ Giáo trình Xử lý ảnh số (C1–C7)

**Câu 1: *"Dự án của em dùng CatVTON (AI sinh ảnh), vậy đâu còn là môn Xử lý ảnh số nữa? Em đã áp dụng những gì đã học trên lớp?"***
> **Trả lời:** Thưa thầy/cô, CatVTON **chỉ là 1 khâu (tổng hợp nếp gấp 3D)** trong hệ thống 7 giai đoạn, và nếu chạy CatVTON đơn lẻ thì kết quả **thất bại nặng** (lệch màu $\Delta E_{00} = 23.04$, áo gile bị mọc tay giả 100%, logo bị mờ, vùng mặt/tay có thể bị biến dạng). Toàn bộ những cải tiến quyết định độ chính xác của hệ thống đều là **thuật toán Xử lý ảnh số từ Chương 1 đến Chương 7**:
> - **C2:** Không gian màu CIELAB (`Adaptive CIELAB`), lọc bảo toàn biên `Guided Filter`, làm nét `Unsharp Masking` cục bộ cho logo 3D (`sharpen_3d_in_place`).
> - **C3:** Phân tách dải tần thấp/cao & `Laplacian Pyramid` (Multi-band Blending trong Classic DIP).
> - **C4:** Hình thái học thích nghi (`Erosion`, `Dilation`, `Opening`, `Closing`, `Connected Components`, `Boundary Extraction` tính BF1) để dựng `Smart Agnostic Mask` và khóa cánh tay áo gile.
> - **C5:** Đầy đủ từ cổ điển (`Flood Fill`, `LAB Threshold`, `GrabCut`) đến `Semantic Segmentation` (`ResNet18-UNet` + `YOLO26s-seg` + `Hybrid Q-score`).
> - **C6:** Đặc trưng hình dạng (`armhole_slope`, `seam_ratio`, `placket_ratio`, `bot_notch`) nhận diện mù áo gile đạt 100% trên mẫu chuẩn + `Feature Matching` đánh giá logo.
> - **C7:** Huấn luyện Deep CNN (`ResNet18-UNet` và `Male YOLO26s-seg`) với kỷ luật Train/Val/Test chặt chẽ.
> Ngoài ra em vẫn tự xây dựng hoàn chỉnh nhánh **Classic DIP Baseline** (100% không dùng Generative AI) để đối chứng khoa học.

**Câu 2: *"Tại sao em không dùng Histogram Equalization hay Histogram Matching ở Chương 2 để chỉnh màu áo mà lại làm Adaptive CIELAB?"***
> **Trả lời:** Vì `Histogram Equalization` kéo dãn toàn bộ histogram làm cháy sáng hoặc mất màu thật của vải, còn `Histogram Matching` lấy ảnh người/áo cũ làm mục tiêu sẽ **biến màu áo sản phẩm thành màu áo cũ** (vi phạm yêu cầu cốt lõi của thử đồ điện tử là phải giữ đúng màu hàng bán). Trong `Adaptive CIELAB`, em tách kênh độ sáng $L^*$ khỏi sắc độ $(a^*, b^*)$, lấy **màu sản phẩm gốc làm chuẩn**, khóa sắc độ $(a^*, b^*)$ và chỉ cho phép $L^*$ thích nghi có giới hạn ($\pm 12$) để giữ nguyên nếp gấp 3D. Nhờ vậy $\Delta E_{00}$ giảm từ `23.04` xuống `1.48`.

**Câu 3: *"Em nói có dùng Unsharp Masking (Chương 2) cho logo — công thức thế nào và tại sao không dùng lọc Laplacian hay Highpass miền tần số (Chương 3)?"***
> **Trả lời:** Công thức đúng giáo trình Chương 2 là $g = f + k \cdot (f - G_\sigma * f)$, nhưng em áp dụng **chỉ trên kênh độ sáng $L^*$** và **chỉ bên trong vùng mặt nạ logo 3D** do CatVTON tạo ra. Em không dùng Ideal Highpass (Chương 3) vì gây hiện tượng gợn sóng *ringing* quanh chữ; không dùng Laplacian thô vì đạo hàm bậc 2 quá nhạy với nhiễu hạt của VAE. Dùng Gaussian Unsharp Masking trên kênh $L^*$ vừa tránh ringing, vừa không làm biến đổi màu chữ, vừa có độ lệch tọa độ $= 0$ (loại bỏ hoàn toàn lỗi bóng ma 2D).

**Câu 4: *"Chương 4 có thuật toán Region Filling và Closing. Nếu áp dụng thẳng vào mask áo sản phẩm thì có lỗi gì xảy ra?"***
> **Trả lời:** Nếu chạy `Region Filling` hay `Closing` với kernel lớn mù quáng, các vùng nền nằm lọt giữa **khe tay áo dài và thân áo**, **lỗ khoét nách áo gile/ba lỗ**, hoặc **cổ áo chữ V sâu** sẽ bị tô lấp thành màu áo. Trong FITQKM, em chỉ cho phép lấp lỗ nhỏ hơn ngưỡng diện tích an toàn bên trong vải, và trong `build_smart_agnostic_mask` em giảm kernel `Closing` từ `21×21` xuống `7×7` riêng cho áo gile không tay để bảo toàn đường khoét nách sắc nét.

**Câu 5: *"Tại sao Poisson Blending (`seamlessClone`) rất nổi tiếng trong xử lý ảnh nhưng trong báo cáo của em lại cho kết quả tệ nhất về màu ($\Delta E_{00} = 25.14$)?"***
> **Trả lời:** Vì Poisson Blending giải phương trình đạo hàm bậc 2 ($\Delta f = \text{div}\,\mathbf{v}$) với **điều kiện biên Dirichlet lấy từ màu của ảnh nền (ảnh người/áo cũ)**. Do đó toàn bộ màu nền của áo mới bị kéo hòa vào màu da/áo cũ xung quanh viền ghép (ví dụ ghép áo trắng lên áo đen làm áo trắng bị xám xịt). Trong bài toán thử đồ, ta cần giữ nguyên màu vải bên trong và chỉ hòa trộn mềm 2px ở biên, nên `edge_aware` (Classic DIP, $\Delta E = 0.27$) và `Adaptive CIELAB` (CatVTON, $\Delta E = 1.48$) vượt trội hoàn toàn.

**Câu 6: *"Trong Chương 5 em có giữ Flood Fill, LAB, GrabCut ở Tab Kiểm tra Sản phẩm, tại sao không xóa đi khi ResNet18-UNet đã đạt 99.24% IoU?"***
> **Trả lời:** Em giữ lại vì 3 lý do: (1) Dùng làm **cơ chế dự phòng (fallback)** trong chế độ `Hybrid` — nếu gặp ảnh lạ làm U-Net dự đoán mask rỗng hoặc chạm viền bất thường (chấm bằng điểm chất lượng không cần GT `Q-score`), hệ thống tự chuyển sang Flood Fill/Auto; (2) Để **so sánh thực nghiệm minh bạch** ngay trên cùng tập 10 ảnh Pilot (chứng minh Flood Fill tụt Min IoU `7.08%`, GrabCut `1.57%` trên áo trắng nền xám `tshirt_011.jpg`, trong khi ResNet18-UNet 384 đạt `97.93%`); (3) Làm công cụ demo trực tiếp cho giảng viên kiểm chứng khi vấn đáp.

**Câu 7: *"Hệ thống của em xử lý áo gile không cần train lại mô hình bằng cách nào? Liên quan gì đến Chương 6?"***
> **Trả lời:** Em phát hiện nguyên nhân gốc không phải do U-Net phân vùng sai áo gile (U-Net đạt `99.41%` IoU trên Pilot Gile!), mà do bước phân loại ngữ nghĩa gán nhầm gile thành áo thun có tay → tạo `agnostic_mask` phủ ra hai cánh tay → CatVTON tự vẽ thêm tay áo. Em áp dụng **Shape Feature Extraction (Chương 6)** trích xuất 5 đặc trưng hình dạng bất biến tỉ lệ (`armhole_slope`, `seam_ratio`, `bot_notch`, `placket_ratio`, `vneck_depth_frac`) để nhận diện mù áo gile, sau đó kích hoạt **Layer Mode với Torso-Only Arm-Lock** khóa cứng hai cánh tay áo trong. Kết quả: tỷ lệ đạt trên gile tăng từ **`0%` → `87.5%`** (100% 7/7 Layer Mode, `0%` tay áo giả).

### Nhóm B: Chuyên sâu Mô hình CatVTON & Học sâu (C7)

**Câu 8: *"CatVTON khác gì các mô hình thử đồ AI khác như IDM-VTON hay các mạng CNN trong Chương 7?"***
> **Trả lời:** So với CNN phân loại ở Chương 7 (chỉ xuất nhãn lớp hoặc mask), CatVTON là mô hình sinh ảnh khuếch tán ẩn (*Latent Diffusion*). So với các mô hình thử đồ nặng khác (như IDM-VTON dùng song song 2 mạng UNet/ReferenceNet + CLIP + Text Encoder tốn >14–16 GB VRAM), CatVTON **bỏ hoàn toàn ReferenceNet, Text Encoder và Cross-Attention**, chỉ dùng 1 UNet duy nhất và **ghép nối không gian (Spatial Concatenation)** ảnh người + ảnh áo theo chiều cao để **16 lớp Self-Attention (`attn1`, 49.57M tham số)** tự học tương ứng. Nhờ đó chạy 100% offline ở full-frame `768×1024` chỉ tốn **`~4.9 GB VRAM`** trên RTX 3060 12 GB!

**Câu 9: *"Tại sao trước đây chạy CatVTON theo vùng crop ROI lại bị biến màu áo đen thành màu be/xám, mà chuyển sang Full-Frame `768×1024` lại hết?"***
> **Trả lời:** Vì checkpoint `mix-48k-1024` được huấn luyện ở tỷ lệ cơ thể chuẩn trên khung hình **`768×1024`**. Khi ta cắt ROI quá sát thân trên, tỷ lệ thân áo chiếm diện tích lớn bất thường so với phân bố huấn luyện của các lớp Self-Attention → mô hình bị lệch phân bố độ sáng (*out-of-distribution luminance drift*). Chuyển sang Full-Frame `768×1024` đưa đầu vào về đúng miền phân bố huấn luyện, kết hợp với `YOLO synth_cloth_mask` + `Adaptive CIELAB` đã dập tắt hoàn toàn hiện tượng trôi màu.

**Câu 10: *"Em có dùng lại `Male YOLO26s-seg` trên chính ảnh đầu ra của CatVTON không? Để làm gì và tốn bao nhiêu thời gian?"***
> **Trả lời:** Có ạ! Trước đây khi chỉnh màu sau CatVTON, nếu dùng mặt nạ áo được kéo giãn bằng hình học 2D (`warped_prod_mask`) để làm vùng tô màu, các góc biên 2D không trùng khít 100% với dáng vải 3D mà CatVTON vẽ → gây viền mờ hoặc tam giác lem lên nền trắng. Bằng cách chạy `Male YOLO26s-seg` ngay trên ảnh CatVTON sinh ra (chỉ tốn **~20 ms**, không đáng kể so với 25s chạy diffusion), em lấy được **đúng từng pixel vải 3D thực sự tồn tại trên ảnh đầu ra (`synth_cloth_mask`)**, loại bỏ 100% lỗi lem viền khi hiệu chỉnh màu CIELAB.

**Câu 11: *"Em có huấn luyện lại CatVTON không? Nếu không thì đâu là công sức huấn luyện thực sự của nhóm?"***
> **Trả lời:** Em **không huấn luyện lại CatVTON** và báo cáo trung thực đây là trọng số pretrained `mix-48k-1024` (ICLR 2025, `CC BY-NC-SA 4.0`). Công sức huấn luyện thực sự của nhóm trên máy local RTX 3060 gồm:
> 1. **Tự huấn luyện `ResNet18-UNet 384`** cho phân vùng sản phẩm với bộ Augmentation chống tương phản thấp & hàm mất mát `BCE + Dice + Boundary` (đưa Mean IoU từ `88.73%` lên `99.24%`, Min IoU từ `26.72%` lên `97.93%`).
> 2. **Tự tuyển chọn lại toàn bộ dữ liệu nam tư thế chuẩn (370 ảnh: 266 Train / 49 Val / 55 Test)** vì dữ liệu cũ toàn ảnh nữ gây nhiễu, và **tự huấn luyện lại từ đầu `Male Strict-Pose YOLO26s-seg`** (đưa Strict Mean IoU từ `91.43%` lên `97.05%`, Min IoU từ `0.00%` lên `93.30%`, mAP50-95 từ `90.4%` lên `99.3%`).
> 3. **Tự thiết kế toàn bộ 4 lớp DIP kỹ thuật bọc quanh CatVTON** và thu thập, kiểm thử định lượng trên **279 sản phẩm ngoài, 837 cặp DIP, 40 TC khóa cứng và 58 ca QA v2**.

### Nhóm C: Thiết kế Thực nghiệm, Độ tin cậy & Hạn chế

**Câu 12: *"Làm sao em chứng minh kết quả đánh giá không bị rò rỉ dữ liệu (data leakage) hay chỉnh sửa riêng cho vài ảnh đẹp?"***
> **Trả lời:** Hệ thống tuân thủ 4 nguyên tắc kiểm định chặt chẽ:
> 1. Tập dữ liệu ngoài 279 sản phẩm được khóa SHA-256 và tách rạch ròi thành **`dev = 85` sản phẩm** (chỉ dùng chạy Ablation chọn thuật toán/ngưỡng) và **`final_test = 194` sản phẩm độc lập** (tuyệt đối không dùng để chỉnh tham số).
> 2. 55 ảnh Test nam của `Male YOLO26s-seg` tách biệt hoàn toàn với 266 ảnh Train và 49 ảnh Val.
> 3. Không có bất kỳ dòng code `if filename == ...` hay hard-code theo màu/tên sản phẩm nào — mọi tham số đều tính từ hình học tương đối (`sh_w`, `MAD`, `Delta E 2000`).
> 4. Em kiểm chứng lại bằng **50 trường hợp hoàn toàn mới (`EXT-01..50`)** ngoài 8 ca lỗi ban đầu và **báo cáo công khai cả các ca thất bại** (`failed_cases.csv`, `09_FAILURE_ANALYSIS.md`).

**Câu 13: *"Tại sao vẫn giữ các thông số như `width_scale`, `length_scale` và `Classic DIP` trong giao diện khi cấu hình mặc định đã là CatVTON?"***
> **Trả lời:** `Classic DIP` và các bộ điều chỉnh hình học (`width_scale`, `length_scale`, 4 Warp, 3 Inpaint, 7 Composite) được giữ trong mục Cài đặt nâng cao / Research Mode vì: (1) Đây là **hệ thống xử lý ảnh thuần túy đối chứng** chạy được trên máy chỉ có CPU (`~1.5s`, `155 MB VRAM`); (2) Cho phép thực hiện **Ablation Study** trực tiếp trên giao diện khi vấn đáp để giảng viên so sánh tại chỗ Classic DIP vs CatVTON, Poisson vs Edge-aware, hay None vs Adaptive CIELAB.

**Câu 14: *"Điểm Visual Fit (0–100) của em có đo được khách hàng mặc size M hay L không?"***
> **Trả lời:** **Không ạ** — và ứng dụng hiển thị rõ cảnh báo miễn trừ trách nhiệm ngay trên giao diện. Ảnh 2D tĩnh không có thông số đo chiều sâu 3D hay kích thước vật lý thực (cm) của người và áo (ví dụ không biết ảnh chụp xa hay gần, vải co giãn thế nào). `Visual Fit` chỉ là **điểm đánh giá độ hài hòa trực quan của ảnh ghép** dựa trên 7 tiêu chí định lượng giải thích được (độ khớp tỉ lệ vai/thân, độ sạch biên, $\Delta E_{00}$ màu sắc, bảo toàn vùng bảo vệ, không lộ áo cũ, độ sắc nét vùng áo).

**Câu 15: *"Hệ thống hiện tại còn những hạn chế trung thực nào cần cải tiến trong tương lai?"***
> **Trả lời:** Em ghi nhận trung thực 4 hạn chế kỹ thuật còn tồn tại (đều đã báo cáo trong `09_FAILURE_ANALYSIS.md`):
> 1. **Phạm vi tư thế:** Chỉ đảm bảo chính xác cao với **mẫu nam đứng thẳng chính diện, hai tay buông tự nhiên**; tư thế nghiêng mạnh, khoanh tay hoặc đút tay túi quần sẽ kích hoạt cảnh báo thay vì cố ghép sai.
> 2. **Tốc độ CatVTON:** Chạy mất `22–30 giây/ảnh` ở chế độ mặc định trên RTX 3060 (do 20 bước DDIM ở `768×1024`), chưa đạt thời gian thực (real-time webcam). Hướng cải tiến: LCM/Turbo distillation (4–8 bước) hoặc TensorRT.
> 3. **Gile có nền phức tạp / cổ áo quá sâu hoặc mặc mở cúc rộng:** Một số mẫu gile thiết kế mở cúc hoàn toàn hoặc ảnh sản phẩm bị gập vẫn còn `12.5%` (1/8) ca chưa đạt tuyệt đối; cần mở rộng bộ nhãn **Garment Semantic Parsing** (tách riêng ve áo, cúc, vùng mở trước).
> 4. **Đổi tay dài sang tay ngắn khi áo cũ tay quá rộng/bồng (`9.7%` = 3/31 ca còn vết mờ nhỏ):** Có thể khắc phục dứt điểm ở giai đoạn tiếp theo bằng cách tích hợp mô hình **Human Parsing đa lớp** (tách riêng lớp cánh tay trái/phải, cổ, da, quần) thay vì chỉ dùng YOLO26s-seg một lớp `upper`.

---

## TÀI LIỆU THAM KHẢO TRONG DỰ ÁN

- **Giáo trình môn học (HCMUTE — PGS.TS. Hoàng Văn Dũng):**
  - [`Docs/C1-Introduction.pdf`](file:///D:/ThuAo/Docs/C1-Introduction.pdf)
  - [`Docs/C2-Spatial Domain Filter.pdf`](file:///D:/ThuAo/Docs/C2-Spatial%20Domain%20Filter.pdf)
  - [`Docs/C3_Imagenhencement_FrequenyeDomain.pdf`](file:///D:/ThuAo/Docs/C3_Imagenhencement_FrequenyeDomain.pdf)
  - [`Docs/C4_Morphological Image Processing.pdf`](file:///D:/ThuAo/Docs/C4_Morphological%20Image%20Processing.pdf)
  - [`Docs/C5_Segmentation.pdf`](file:///D:/ThuAo/Docs/C5_Segmentation.pdf)
  - [`Docs/C6_FeatureExtraction.pdf`](file:///D:/ThuAo/Docs/C6_FeatureExtraction.pdf)
  - [`Docs/C7_PatternRecognition.pdf`](file:///D:/ThuAo/Docs/C7_PatternRecognition.pdf)
- **Báo cáo kỹ thuật & Thực nghiệm nội bộ:**
  - [`reports/FINAL_COURSE_TECHNICAL_REPORT.md`](file:///D:/ThuAo/reports/FINAL_COURSE_TECHNICAL_REPORT.md)
  - [`reports/garment_fidelity/10_FINAL_REPORT.md`](file:///D:/ThuAo/reports/garment_fidelity/10_FINAL_REPORT.md)
  - [`reports/garment_fidelity/06_ABLATION_STUDY.md`](file:///D:/ThuAo/reports/garment_fidelity/06_ABLATION_STUDY.md)
  - [`reports/garment_fidelity/09_FAILURE_ANALYSIS.md`](file:///D:/ThuAo/reports/garment_fidelity/09_FAILURE_ANALYSIS.md)
- **Mã nguồn lõi chính:**
  - [`core/controller.py`](file:///D:/ThuAo/core/controller.py)
  - [`core/warping/catvton_engine.py`](file:///D:/ThuAo/core/warping/catvton_engine.py)
  - [`core/compositing/color_preserve.py`](file:///D:/ThuAo/core/compositing/color_preserve.py)
  - [`core/compositing/detail_preserve.py`](file:///D:/ThuAo/core/compositing/detail_preserve.py)
  - [`core/garment_analysis/semantics.py`](file:///D:/ThuAo/core/garment_analysis/semantics.py)
  - [`desktop.py`](file:///D:/ThuAo/desktop.py)
