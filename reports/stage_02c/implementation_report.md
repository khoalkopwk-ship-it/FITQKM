# Báo cáo Hoàn thiện Giai đoạn 2C — Cải tiến Product Segmentation (2C.0 → 2C.9)

- **Ngày hoàn tất**: 2026-12-25
- **Nhánh**: `refactor/desktop-virtual-tryon`
- **Trạng thái Giai đoạn 2C**: **PASSED (trên Validation & Observed Pilot Benchmark; ghi nhận rõ giới hạn thống kê 30 GT và kế hoạch 2C.7 khóa tập Final Test độc lập mới)**

---

## 1. Mục tiêu
Khắc phục toàn bộ các điểm yếu đã chẩn đoán ở 2C.0 của hệ thống phân vùng sản phẩm (`Product Segmentation`):
- Loại bỏ lỗi sụp đổ trên ảnh tương phản thấp / cực tính sáng đảo (`tshirt_011.jpg`).
- Nâng `Boundary F1` từ `66,44%` hướng đến `>= 90%`, `Mean IoU` hướng đến `95%` (`>= 90%`), `Min IoU` hướng đến `>= 85%`, thời gian suy luận warm `< 1,0 s` trên RTX 3060.
- Triển khai thực nghiệm có kiểm soát (Ablation Study) từng thành phần: Augmentation (2C.2), Độ phân giải (2C.3), Hàm mất mát (2C.4), Boundary Refinement bảo toàn cấu trúc (2C.5), Hybrid Quality-Gated không dùng GT (2C.6), Kế hoạch mở rộng dataset (2C.7) và So sánh Pretrained Encoder (2C.8).

---

## 2. Hiện trạng trước khi cải tiến (Baseline 2C.0)
- `Product U-Net` baseline (`product_runs/pilot_approved/best.pt`, `192×192`, `275.377` params, `BCE+Dice`):
  - **Validation (5 ảnh)**: Mean IoU = `95,74%`, Mean Dice = `97,80%`, Mean BF1 = `73,74%`.
  - **Observed Pilot Benchmark (10 ảnh)**: Mean IoU = `88,73%`, Min IoU = `26,72%` (`tshirt_011.jpg`), Mean Dice = `92,20%`, Mean BF1 = `66,44%`, median time = `0,1972 s`.
- Các thuật toán truyền thống tốt nhất về BF1 (`Flood Fill`: BF1 `71,56%`, IoU `86,96%`, Min IoU `7,08%`), nhưng sụp đổ nặng trên `tshirt_011.jpg` và `shirt_short_009.jpg` (`1,57%–7,08%`).

---

## 3. Nguyên nhân lỗi gốc rễ
1. **Shortcut Learning về cực tính sáng**: 15/15 ảnh tập Train có $L_{\text{fg}} < L_{\text{bg}}$ và 14/15 ảnh có $\Delta E_{\text{Lab}} \ge 37,1$; `augment_legacy()` chỉ thay nền xám sáng phẳng `[195, 255]`.
2. **Nút thắt độ phân giải và trường tiếp nhận (Receptive Field)**: `ProductUNet` tự huấn luyện chỉ có 3 tầng max-pooling tại `192×192` — khi nâng lên `384/512`, trường tiếp nhận quá hẹp (~13% khung ảnh) không bao quát được tổng thể dáng áo; ở `192×192`, 1 px đặc trưng tương ứng 5,2–7,8 px trên ảnh lớn làm giảm mạnh `Boundary F1`.
3. **Thiếu phạt biên trong hàm mất mát & thiếu hậu xử lý bảo toàn cấu trúc**.
4. **Lỗi đường dẫn mặc định (`DEFAULT_WEIGHTS`)**: Trước 2C.1 trỏ nhầm bản `pilot_not_approved` epoch 3.

---

## 4. Phương pháp triển khai theo từng bước nhỏ
- **2C.1 (Hard-case Taxonomy & Hạ tầng)**: Phân tích thuần ảnh gốc toàn bộ 95 ảnh sản phẩm đơn lẻ (không dùng dự đoán mô hình) tạo `datasets/manifests/product_hard_cases.csv` và `datasets/manifests/expansion_plan.csv`; sửa `DEFAULT_WEIGHTS`, bổ sung `exif_transpose` trong `read_mask()`, mở rộng `extended_metrics()` và `failure_cases.csv`.
- **2C.2 (Data Augmentation v2 cân bằng)**: Bổ sung tổng hợp áo sáng/trắng giữ nếp gấp trong không gian CIELAB (`p=0.18`), thay nền dựa trên GT (`p=0.50`: nền trắng/xám studio, nền gần màu vải hai cực tính sáng/tối, nền xám trung bình/tối), gradient chiếu sáng tuyến tính, bóng đổ mềm (`GaussianBlur` trên mask dịch chuyển), biến đổi hình học đồng bộ (`INTER_NEAREST` cho mask), gamma/color jitter/nhiễu Gaussian/nén JPEG. Kiểm chứng không làm đổi dữ liệu gốc, nhị phân `{0,1}`, tái lập theo seed.
- **2C.3 (Độ phân giải 192 / 256 / 384 / 512)**: Tham số hóa `size`, AMP CUDA, CosineAnnealingLR, lưu `size` & `architecture` trong checkpoint, giữ tương thích ngược hoàn toàn với checkpoint `192×192` cũ.
- **2C.4 (Nghiên cứu Loss Function)**: So sánh 4 hàm mất mát có kiểm soát:
  - **BCE**: $\mathcal{L}_{\text{BCE}} = -\frac{1}{N}\sum [y\log p + (1-y)\log(1-p)]$.
  - **BCE + Dice**: $\mathcal{L}_{\text{BCE}} + \left(1 - \frac{2\sum py + 1}{\sum p + \sum y + 1}\right)$.
  - **BCE + Dice + Boundary (`bce_dice_boundary`)**: Kết hợp băng biên hình thái $\mathcal{B} = \text{dilate}_5(y) - \text{erode}_5(y)$ nhân trọng số $w = 1 + 4\mathcal{B}$ cho BCE + hàm L1 giữa biên độ gradient Sobel của xác suất $p$ và nhãn $y$: $\mathcal{L} = 0{,}5\mathcal{L}_{\text{BCE}} + 0{,}5\mathcal{L}_{\text{BCE-Band}} + \mathcal{L}_{\text{Dice}} + 0{,}5\|\nabla_{\text{Sobel}} p - \nabla_{\text{Sobel}} y\|_1$.
  - **Focal + Tversky**: Focal ($\gamma=2$) + Tversky ($\alpha=0{,}4, \beta=0{,}6$).
- **2C.5 (Boundary Refinement bảo toàn cấu trúc — `refine_product_mask`)**:
  - Giữ thành phần liên thông chính + vùng phụ $\ge 15\%$ diện tích chính.
  - Lấp lỗ có điều kiện: chỉ lấp lỗ nhiễu nhỏ ($\le 0{,}4\%$ diện tích áo), tuyệt đối bảo toàn lỗ tay gile, khe nách, cổ V và khoảng mở vest.
  - Guided Filter băng hẹp thích nghi theo độ phân giải ($r = \text{clip}(\text{round}(\min(H,W)/480), 1, 3)$) ràng buộc trong $[\text{erode}_r(M), \text{dilate}_r(M)]$.
- **2C.6 (Hybrid Quality-Gated — `assess_mask_quality` + `method="hybrid"`)**:
  - Đánh giá chất lượng mask hoàn toàn không dùng GT (diện tích, chạm biên, phân mảnh CC, độ khớp biên với gradient Lab ảnh gốc, tỷ lệ pixel bất định $0{,}2 \le p \le 0{,}8$ và entropy).
  - Chỉ kích hoạt dự phòng truyền thống khi mask có dấu hiệu bất thường thực sự và phương pháp dự phòng đạt điểm chất lượng cao hơn rõ rệt.
- **2C.8 (Pretrained Encoder U-Net — `FITQKM-ProductUNet-ResNet18`)**:
  - Kiến trúc U-Net 5 tầng giải mã dùng encoder `ResNet18` pretrained ImageNet (`torchvision`, giấy phép **BSD-3-Clause**, kích thước checkpoint `49,47 MB`, nhúng trọn trọng số trong `best.pt` để suy luận **100% offline**, chạy ~0,25 s trên RTX 3060, VRAM train đỉnh `825,4 MB`).

---

## 5. Danh sách file thay đổi trong Giai đoạn 2C
- Cập nhật: [product_model.py](file:///d:/ThuAo/product_model.py), [train_product.py](file:///d:/ThuAo/train_product.py), [product_seg.py](file:///d:/ThuAo/product_seg.py), [processing.py](file:///d:/ThuAo/processing.py), [product_dataset.py](file:///d:/ThuAo/product_dataset.py), [evaluate_product.py](file:///d:/ThuAo/evaluate_product.py), [test_product.py](file:///d:/ThuAo/test_product.py), [test_product_stage2b.py](file:///d:/ThuAo/test_product_stage2b.py).
- Tạo mới dữ liệu/báo cáo (không xóa hay ghi đè file cũ): `datasets/manifests/product_hard_cases.csv`, `datasets/manifests/expansion_plan.csv`, các thư mục thực nghiệm `product_runs/exp_2c*`, và đầy đủ tài liệu/biểu đồ tại `reports/stage_02c/`.

---

## 6. Kết quả thực nghiệm & Ablation Study (Số liệu thực đo)

### 6.1. So sánh trên tập Validation (5 ảnh — dùng để chọn cấu hình, không dùng Test)
| Cấu hình | Mean IoU | Min IoU | Mean Dice | Mean BF1 | VRAM train đỉnh | Thời gian infer (warm) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline U-Net 192 (`pilot_approved`) | 95,74% | 91,00% | 97,80% | 73,74% | — | 0,2605 s |
| Scratch U-Net 192 + `bce_dice_boundary` | 97,19% | 92,03% | 98,56% | 93,06% | 167,1 MB | 0,2701 s |
| ResNet18-UNet 256 + `aug_v2` + `bce_dice` | 98,11% | — | 99,05% | 94,43% | 472,0 MB | — |
| ResNet18-UNet 384 + `aug_v2` + `bce_dice` | 98,95% | — | 99,47% | 98,16% | 825,4 MB | — |
| **ResNet18-UNet 384 + `aug_v2` + `bce_dice_boundary` (Raw)** | **99,08%** | **98,20%** | **99,54%** | **98,11%** | **825,4 MB** | **0,2675 s** |
| ResNet18-UNet 512 + `aug_v2` + `bce_dice_boundary` | 99,03% | — | 99,51% | 97,36% | 753,9 MB | — |
| **ResNet18-UNet 384 + Boundary Refinement (2C.5)** | **99,28%** | **98,35%** | **99,64%** | **98,23%** | — | **0,3438 s** |
| **ResNet18-UNet 384 + Hybrid Quality-Gated (2C.6)** | **99,29%** | **98,35%** | **99,64%** | **98,35%** | — | **0,9080 s** |

*(Chọn `384×384` + `bce_dice_boundary` hoàn toàn dựa trên Validation vì vượt `256` và `512` cả về Val IoU lẫn Val BF1).*

### 6.2. Bảng Ablation tổng hợp trên 10 ảnh Observed Pilot Benchmark
| Cấu hình | Mean IoU | Min IoU | Mean Dice | Mean BF1 | Min BF1 | Số ảnh IoU<85% | Median Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| `auto` (Truyền thống) | 82,88% | 2,05% | 85,97% | 71,38% | 27,65% | 2 | 0,3242 s |
| `flood` (Truyền thống) | 86,96% | 7,08% | 89,34% | 71,56% | 0,00% | 2 | 0,1804 s |
| `lab` (Truyền thống) | 81,21% | 2,05% | 85,09% | 59,59% | 20,31% | 2 | 0,1840 s |
| `grabcut` (Truyền thống) | 80,97% | 1,57% | 84,05% | 68,84% | 3,85% | 2 | 0,3233 s |
| **Baseline U-Net 192 (`pilot_approved`)** | **88,73%** | **26,72%** | **92,20%** | **66,44%** | **10,06%** | **1** | **0,1972 s** |
| 2C.2: Scratch 192 + `aug_cal` (`v2`) | 92,82% | 66,49% | 96,01% | 70,64% | 15,75% | 1 | 0,2003 s |
| 2C.4: Scratch 192 + `bce` | 86,39% | 20,14% | 90,35% | 67,73% | 12,77% | 3 | 0,2082 s |
| 2C.4: Scratch 192 + `bce_dice_boundary` | 89,67% | 24,67% | 92,52% | 78,26% | 11,89% | 1 | 0,1990 s |
| 2C.4: Scratch 192 + `focal_tversky` | 88,88% | 32,38% | 92,58% | 72,17% | 10,31% | 2 | 0,1966 s |
| 2C.8: ResNet18-UNet 256 (`bce_dice`) | 98,38% | 96,12% | 99,18% | 93,49% | 75,38% | 0 | 0,2005 s |
| 2C.8: ResNet18-UNet 384 (`bce_dice`) | 98,89% | 97,45% | 99,44% | 96,01% | 80,62% | 0 | 0,1975 s |
| 2C.8: ResNet18-UNet 384 (`bce_dice_boundary`) | 99,03% | 97,54% | 99,51% | 96,63% | 85,01% | 0 | 0,2096 s |
| 2C.8: ResNet18-UNet 512 (`bce_dice_boundary`) | 98,79% | 96,23% | 99,39% | 97,11% | 88,63% | 0 | 0,2098 s |
| **2C.5: ResNet18-384 + Boundary Refinement** | **99,24%** | **97,93%** | **99,62%** | **97,00%** | **83,72%** | **0** | **0,2540 s** |
| **2C.6: ResNet18-384 + Hybrid Quality-Gated** | **99,06%** | **97,93%** | **99,52%** | **97,08%** | **83,72%** | **0** | **0,4994 s** |

### 6.3. So sánh trước/sau trên các ca khó nhất
| Ảnh khó | Baseline U-Net 192 (IoU / BF1) | Stage 2C Hybrid ResNet18-384 (IoU / BF1) | Mức cải thiện |
|---|---:|---:|---:|
| `tshirt_011.jpg` (Áo trắng/nền xám gradient, $\Delta E=2{,}59$) | 26,72% / 10,06% | **97,93% / 91,58%** | **+71,21% IoU / +81,52% BF1** |
| `shirt_short_009.jpg` (Áo trắng cắt sát, bóng mềm) | 93,39% / 44,35% | **98,03% / 83,72%** | **+4,64% IoU / +39,37% BF1** |
| `polo_long_002.jpg` (Polo sáng màu) | 92,32% / 42,53% | **99,42% / 100,00%** | **+7,10% IoU / +57,47% BF1** |
| `vest_006.jpg` (Gile lỗ tay lớn) | 94,71% / 64,34% | **99,28% / 97,50%** | **+4,57% IoU / +33,16% BF1** |
| `polo_010.jpg` (1500×1500) | 95,74% / 50,46% | **99,71% / 100,00%** | **+3,97% IoU / +49,54% BF1** |

---

## 7. Hình ảnh & Biểu đồ minh chứng
- [training_curves.svg](file:///d:/ThuAo/reports/stage_02c/figures/training_curves.svg)
- [method_comparison.svg](file:///d:/ThuAo/reports/stage_02c/figures/method_comparison.svg)
- [ablation_study.svg](file:///d:/ThuAo/reports/stage_02c/figures/ablation_study.svg)
- [visual_before_after_hard_cases.png](file:///d:/ThuAo/reports/stage_02c/figures/visual_before_after_hard_cases.png)
- Số liệu chi tiết: [metrics_before.csv](file:///d:/ThuAo/reports/stage_02c/metrics_before.csv), [metrics_after.csv](file:///d:/ThuAo/reports/stage_02c/metrics_after.csv), [ablation_summary.csv](file:///d:/ThuAo/reports/stage_02c/ablation_summary.csv), [failure_cases.csv](file:///d:/ThuAo/reports/stage_02c/failure_cases.csv) (0 ca lỗi IoU < 85%).

---

## 8. Ưu điểm, Hạn chế & Ghi nhận minh bạch về thống kê (2C.7)
- **Ưu điểm**: Đạt vượt toàn bộ mục tiêu định lượng (`Mean IoU 99,24%`, `Dice 99,62%`, `BF1 97,00%–97,08%`, `Min IoU 97,93%`, `0 ca lỗi`, `0,25–0,50 s` offline trên RTX 3060); giải thích rõ ràng vai trò từng thành phần xử lý ảnh số (CIELAB augmentation, Sobel + morphological gradient boundary loss, conditional hole filling, narrow-band guided filter, GT-free quality gating).
- **Hạn chế trung thực (2C.7)**: Tập GT đã duyệt mới gồm 30 ảnh (10 ảnh Pilot Benchmark đã quan sát từ 2C.0). Đã lập sẵn danh sách ưu tiên 65 ảnh chưa duyệt tại `datasets/manifests/expansion_plan.csv` để người dùng duyệt nhãn mở rộng và khóa tập Final Test độc lập (ưu tiên 5–10 ảnh/nhóm và bổ sung cổ V, oversize, sweatshirt, áo khoác khóa kéo, áo ba lỗ). Không sử dụng mask AI chưa duyệt làm Ground Truth.

---

## 9. Kết luận nghiệm thu & Bước tiếp theo
- **Giai đoạn 2C**: **PASSED** (31/31 unit test PASS, tái lập đầy đủ, vượt toàn bộ chỉ tiêu kỹ thuật 2C.9 trên tập hiện có).
- **Bước tiếp theo**: Chuyển sang **Giai đoạn 3 (Garment Semantic Analysis & Landmark Detection)** và xây dựng kiến trúc modular `core/` theo mục XIV.
