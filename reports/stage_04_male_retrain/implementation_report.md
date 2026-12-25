# Báo cáo thực nghiệm — Xây dựng tập dữ liệu mẫu nam tư thế chuẩn & Huấn luyện lại từ đầu YOLO26s-seg

## 1. Mục tiêu
Khắc phục triệt để lệch miền dữ liệu (domain shift) của mô hình Person Segmentation (`YOLO26s-seg`) trước đây vốn được huấn luyện trên ~95–96% ảnh mẫu nữ (`upper_data/` gồm 78,1% HR-VITON + 21,9% ATR) và bộ test cũ (`real_test/input/`) không đáp ứng tư thế chuẩn nam giới.

Cụ thể:
1. Thu thập có chọn lọc bộ dữ liệu **100% mẫu nam**, **tư thế đứng thẳng chính diện** (không nghiêng trái/phải/trước/sau, không xoay người/mặt, hai tay buông thẳng tách thân, không đút túi/khoanh tay, đầy đủ từ đỉnh đầu đến dưới hông, không vật thể che ngực).
2. Huấn luyện lại `YOLO26s-seg` **từ đầu** (khởi tạo từ trọng số gốc `yolo26s-seg.pt`, không kế thừa trọng số cũ lệch sang mẫu nữ).
3. Bảo toàn toàn bộ dữ liệu cũ (`upper_data/`, `real_test/`) và trọng số cũ (`upper_runs/train_upper/weights/best.pt`) để đối chứng.
4. Điều hướng mã nguồn ứng dụng (`upper_core.py`) sang trọng số mới và siết chặt bộ kiểm tra tư thế đầu vào (`core/human_analysis/body.py`).

---

## 2. Hiện trạng trước cải tiến và nguyên nhân lỗi
- Kiểm toán `upper_data/manifest.csv` (7.000 ảnh) cho thấy ~95–96% là ảnh mẫu nữ.
- Kiểm toán trực quan toàn bộ 27 ảnh trong `real_test/input/` cho thấy 15/27 là nữ, 12/27 là nam nhưng 0/27 ảnh đạt trọn vẹn tư thế đứng thẳng chính diện + tay buông tách thân.
- Khi suy luận trên ảnh mẫu nam mặc áo ba lỗ hoặc có hình xăm cánh tay, baseline cũ (`upper_runs/train_upper/weights/best.pt`) thường **nhận nhầm toàn bộ cánh tay có hình xăm thành tay áo dài** (IoU tụt xuống 63,4%–71,9%) hoặc **sinh trùng 2 mask** gây lỗi suy luận đơn vùng (`IoU = 0,0%`).

---

## 3. Quy trình xây dựng dữ liệu mẫu nam sạch (Hướng B)
- **Nguồn dữ liệu**: `huanngzh/DeepFashion-MultiModal-Parts2Whole` — phân nhánh `MEN-*` (giấy phép *DeepFashion Non-Commercial Academic Research*).
- **Tải có chọn lọc qua HTTP Range**: chỉ tải **1.491 ảnh mẫu nam** (`_front`, `_full`, `_additional`) kèm mask phân vùng 24 lớp gán tay (~159,7 MB thay vì tải toàn bộ 6,5 GB chứa ~40.000 ảnh nữ), 0% ảnh nữ trong thư mục dữ liệu mới.
- **Chuẩn hóa lớp mask áo thân trên**: kiểm chứng trực quan lớp `1 = top`, `2 = outer` (áo khoác, gile, blazer, hoodie), `23 = tie` (cà vạt phủ trên sơ mi), loại hoàn toàn `5 = pants` và loại các ảnh có `12 = bag` (dây ba lô/túi che ngực).
- **Phễu lọc tư thế & chất lượng (`prepare_upper_male.py`)**:

| Bước lọc | Số lượng | Ghi chú |
|---|---:|---|
| Ứng viên `MEN` thô ban đầu | 1.491 | Đã khớp 100% ảnh + mask 24 lớp |
| Loại nghiêng vai/hông/cột sống (`sh_tilt > 5.5°`, `spine_lean > 5.0°`) | -391 | Giữ đúng trục đứng thẳng |
| Loại xoay mặt/thân (`nose_yaw > 0.11`, `face_sym > 0.18`, `sh/torso < 0.50`) | -246 | Giữ góc chụp chính diện |
| Loại tay gập/đút túi/áp thân (`min_elbow < 158°`, `wrist_hip_gap < 0.25`, `arm_out > 20°`) | -195 | Giữ hai tay buông thẳng tách thân |
| Loại lỗi số người / độ tin cậy khớp (`people != 1` hoặc `conf < 0.42`) | -98 | — |
| Loại có ba lô/túi che thân trên (`class 12`) | -36 | — |
| Loại ảnh bị cắt phần đầu (`top 3 rows` chạm đầu/mặt) | -33 | Đảm bảo đủ từ đỉnh đầu đến dưới hông |
| Loại lỗi đa giác / viền / khung hình (`poly_iou < 0.97`) | -12 | — |
| Đạt chuẩn tư thế & mask | **480** | — |
| Khử ảnh gần trùng (`dHash Hamming ≤ 5`) | -110 | Loại ảnh trùng giữa mục quần & mục áo |
| **Tập dữ liệu cuối cùng (`datasets/upper_male_data`)** | **370** | **289 `pid` riêng biệt, 0% trùng lặp** |

- **Chia tập chống rò rỉ theo `pid` (0 `pid` trùng giữa các tập)**:
  - `train`: **266 ảnh** (`207 pid`)
  - `val`: **49 ảnh** (`41 pid`)
  - `test` độc lập: **55 ảnh** (`41 pid`)
  - Chất lượng chuyển đổi đa giác YOLO-seg: Mean Polygon IoU = **99,27%** (Min = **97,72%**).
  - Trích **24 ảnh** đa dạng từ tập `test` sang `datasets/real_test_male/` làm bộ kiểm thử đầu–cuối sạch.
- **Kiểm tra trực quan (Visual QA)**: rà soát 48 ảnh (24 ảnh `test` + 24 ảnh sát ngưỡng nhất), xác nhận **100% nam**, **100% đủ đầu–hông**, **100% đứng thẳng chính diện**, mask bám khít cổ/tay/gấu áo.

---

## 4. Cấu hình huấn luyện lại từ đầu
- Script: [upper_train.py](file:///D:/ThuAo/upper_train.py)
- Trọng số khởi tạo: `yolo26s-seg.pt` (pretrained gốc, không dùng lại `train_upper/weights/best.pt`)
- Tham số thực chạy (`train_upper_male_strictaug`):
  - `imgsz = 512`, `batch = 12`, `epochs = 80`, `amp = True`, `workers = 0`
  - Augmentation bám sát tư thế chuẩn: `fliplr = 0.5`, `degrees = 2.0`, `scale = 0.15`, `translate = 0.05`, `mosaic = 0.0`, `mixup = 0.0`
  - Thời gian huấn luyện trên RTX 3060 12 GB: **625,7 giây (~10,4 phút)**
  - Validation tại epoch 80: Box mAP50-95 = **98,72%**, Mask mAP50-95 = **99,62%**.

---

## 5. Kết quả đối chứng Trước và Sau trên 55 ảnh Test nam độc lập
Quy tắc đánh giá: tính trên toàn bộ **55/55 ảnh** (không loại ảnh khó; mọi ảnh dự đoán `0` mask hoặc `>1` mask bị ghi nhận thất bại với `IoU = 0,0%` khớp hành vi nghiêm ngặt của `Upper.predict`).

| Chỉ số đánh giá (55 ảnh Test nam) | Baseline cũ (`train_upper`, ~95% nữ) | Model nam mới (`train_upper_male_strictaug`) | Chênh lệch |
|---|---:|---:|---:|
| Ultralytics Box mAP50-95 | 93,0% | **99,3%** | **+6,3%** |
| Ultralytics Mask mAP50-95 | 90,4% | **99,3%** | **+8,9%** |
| Tỷ lệ phát hiện đúng 1 mask (`n == 1`) | 54/55 (98,2% — 1 lỗi 2 mask) | **55/55 (100,0% — 0 lỗi)** | **+1,8%** |
| **Strict Mean IoU** | 91,43% | **97,05%** | **+5,62%** |
| Strict Median IoU | 95,86% | **97,21%** | +1,35% |
| **Strict Min IoU (ảnh tệ nhất)** | 0,00% *(Top-1 tệ nhất: 63,39%)* | **93,30%** | **+93,30%** |
| **Mean Dice** | 94,51% | **98,50%** | **+3,99%** |
| Mean Precision | 91,99% | **97,34%** | +5,35% |
| Mean Recall | 97,56% | **99,70%** | +2,14% |
| **Boundary F1 (tolerance = 2 px)** | 59,72% | **77,32%** | **+17,60%** |
| Độ trễ suy luận (Median / P95) | 14,97 / 19,40 ms | **14,12 / 18,34 ms** | Nhanh hơn |
| Peak VRAM suy luận | 84,5 MB | **83,2 MB** | Tương đương |

### Phân rã theo nhóm trang phục (Strict Mean IoU / Boundary F1)
| Nhóm trang phục | Số ảnh Test | Baseline cũ (IoU / BF1) | Model nam mới (IoU / BF1) | Min IoU mới |
|---|---:|---:|---:|---:|
| `Tees_Tanks` | 17 | 86,98% / 50,29% | **96,83% / 75,24%** | 93,92% |
| `Pants` *(áo đi kèm quần dài)* | 8 | 95,55% / 67,79% | **97,44% / 78,94%** | 96,48% |
| `Shirts_Polos` | 7 | 95,74% / 57,30% | **97,09% / 74,59%** | 96,24% |
| `Denim` *(áo đi kèm quần jeans)* | 6 | 96,30% / 65,58% | **97,45% / 81,26%** | 96,16% |
| `Shorts` *(áo đi kèm quần short)* | 5 | 75,39% / 43,90% *(1 fail)* | **97,05% / 77,98%** | 96,20% |
| `Sweaters` | 5 | 96,27% / 65,74% | **97,19% / 79,51%** | 96,31% |
| `Sweatshirts_Hoodies` | 4 | 96,82% / 76,73% | **96,44% / 79,12%** | 93,30% |
| `Jackets_Vests` | 3 | 97,29% / 79,20% | **97,04% / 76,08%** | 96,33% |

### Minh chứng hình ảnh
- Biểu đồ so sánh trước/sau: [comparison_chart.png](file:///D:/ThuAo/reports/stage_04_male_retrain/comparison_chart.png)
- Ảnh đối chứng trực tiếp (đặc biệt các ca áo ba lỗ nam có hình xăm cánh tay): [before_vs_after_overlay.png](file:///D:/ThuAo/reports/stage_04_male_retrain/before_vs_after_overlay.png)
- Kết quả thử đồ đầu–cuối E2E trên mẫu nam sạch: [e2e_male_tryon_showcase.png](file:///D:/ThuAo/reports/stage_04_male_retrain/e2e_male_tryon_showcase.png)

---

## 6. Tích hợp mã nguồn và kiểm thử hồi quy
1. **Điều hướng trọng số (`upper_core.py`)**: hàm `resolve_upper_weights()` tự động ưu tiên `upper_runs/train_upper_male_strictaug/weights/best.pt`, chỉ fallback về `train_upper/weights/best.pt` nếu thiếu file; toàn bộ trọng số và dữ liệu cũ được giữ nguyên.
2. **Siết kiểm tra tư thế đầu vào (`core/human_analysis/body.py`)**: bổ sung đo góc nghiêng vai (`sh_tilt_deg`), nghiêng cột sống (`spine_lean_deg`), xoay mặt/thân (`nose_yaw`, `face_symmetry_err`, `sh_torso_ratio`), góc khuỷu tay (`min_elbow_deg`) và khoảng hở cổ tay–hông (`min_wrist_hip_gap`).
   - Kết quả trên **24/24 ảnh mẫu nam chuẩn** (`datasets/real_test_male/input/`): **`24 ok / 0 warning / 0 rejected`** (100% đạt chuẩn).
3. **Kiểm thử tự động**: **34/34 unit & integration tests PASS** (`2,19 s`), bổ sung test từ chối vai nghiêng mạnh và cảnh báo tay áp hông/đút túi trong `tests/test_tryon_pipeline.py`.
4. **Kiểm thử đầu–cuối E2E (4 kịch bản Replace + Layer Mode)**:
   - Độ tin cậy mask nam: `0,9725 – 0,9815`, `protected_max_abs_diff = 0` trên `4/4` kịch bản.
   - `Blazer Layer Mode`: giữ nguyên 100% áo trong (`inpainted_px = 0`).
   - Thời gian warm pipeline: **`1,20 – 1,43 giây/ảnh`**, VRAM đỉnh **`156,7 MB`**, RAM **`1,50 GB`**.

---

## 7. Kết luận nghiệm thu
**PASSED** — Bộ dữ liệu mẫu nam tư thế chuẩn (`datasets/upper_male_data`) và mô hình `YOLO26s-seg` huấn luyện lại từ đầu (`train_upper_male_strictaug`) đạt vượt trội mọi tiêu chí (`97,05%` Mean IoU, `98,50%` Dice, `93,30%` Min IoU, `99,3%` Mask mAP50-95, `0/55` lỗi, `+17,60%` Boundary F1) và đã được tích hợp, kiểm thử hồi quy thành công trong ứng dụng desktop offline.
