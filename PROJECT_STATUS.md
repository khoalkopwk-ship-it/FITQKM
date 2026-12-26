# FITQKM — Trạng thái Dự án (PROJECT_STATUS)

- **Đồ án**: Xử lý ảnh số — Trường Đại học Sư phạm Kỹ thuật TP.HCM (HCMUTE)
- **Mục tiêu tổng thể**: Ứng dụng desktop offline thử trang phục thân trên nam trên ảnh tĩnh, kết hợp thuật toán xử lý ảnh số cổ điển và học sâu, có cơ sở lý thuyết rõ ràng và kiểm chứng thực nghiệm đầy đủ.
- **Thư mục local**: `D:\ThuAo`
- **Repository**: `https://github.com/khoalkopwk-ship-it/FITQKM.git`
- **Nhánh phát triển**: `refactor/desktop-virtual-tryon`
- **Cập nhật lần cuối**: 2026-12-26

---

## 1. Bảng tiến độ toàn bộ các giai đoạn

| Giai đoạn | Mô tả | Trạng thái | Báo cáo / Minh chứng |
|---|---|---|---|
| **Baseline Person Seg (Cũ)** | YOLO26s-seg cũ (~95% mẫu nữ, `upper_runs/train_upper/weights/best.pt`) | `PASSED` | Giữ nguyên làm baseline đối chứng |
| **Person Seg Mẫu Nam (Mới)** | Dữ liệu nam tư thế chuẩn (`datasets/upper_male_data`, 370 ảnh sạch) & train lại từ đầu (`train_upper_male_strictaug/weights/best.pt`) | `PASSED` | [stage_04_male_retrain/implementation_report.md](file:///D:/ThuAo/reports/stage_04_male_retrain/implementation_report.md) |
| **Giai đoạn 2C.0** | Kiểm kê mã nguồn, toàn vẹn 30 GT, tái lập baseline & phân tích lỗi | `PASSED` | [stage_02c/metrics_before.csv](file:///d:/ThuAo/reports/stage_02c/metrics_before.csv) |
| **Giai đoạn 2C.1–2C.6, 2C.8–2C.9** | Hard-case taxonomy, Aug v2, Resolution, Loss Ablation, Boundary Refinement, Hybrid Gating, ResNet18-UNet 384, Charts & Report | `PASSED` | [stage_02c/implementation_report.md](file:///d:/ThuAo/reports/stage_02c/implementation_report.md) |
| **Giai đoạn 2C.7** | Kế hoạch mở rộng 65 ảnh GT & khóa Final Test độc lập | `IN_PROGRESS` | Đã lập [expansion_plan.csv](file:///d:/ThuAo/datasets/manifests/expansion_plan.csv); chờ người dùng duyệt nhãn mở rộng bằng `product_labeler.py` |
| **Giai đoạn 3** | Garment Semantic Analysis, RGB+Mask Front Neckline & Landmark Detection | `PASSED` | [stage_03/implementation_report.md](file:///d:/ThuAo/reports/stage_03/implementation_report.md) |
| **Giai đoạn 4** | Human Pose, Input Condition Validator, Anatomical Parsing & Body Anchors | `PASSED` | [stage_04/implementation_report.md](file:///d:/ThuAo/reports/stage_04/implementation_report.md) |
| **Giai đoạn 5** | Invertible Coords & 4-Method Warping Study (`piecewise_affine` selected) | `PASSED` | [stage_05/implementation_report.md](file:///d:/ThuAo/reports/stage_05/implementation_report.md) |
| **Giai đoạn 6** | 10 Intermediate Masks, Replace vs Layer Mode & 3-Method Inpainting | `PASSED` | [stage_06/implementation_report.md](file:///d:/ThuAo/reports/stage_06/implementation_report.md) |
| **Giai đoạn 7** | 7-Method Compositing Study & CIELAB Luminance Harmonization (Classic DIP Baseline) | `PASSED` | [stage_07/implementation_report.md](file:///d:/ThuAo/reports/stage_07/implementation_report.md) |
| **Giai đoạn 5/7 Nâng cấp (CatVTON)** | Kiến trúc lai **FITQKM DIP + CatVTON Offline** (`mix-48k-1024`, `sd-vae-ft-mse`, Smart Agnostic Mask, Upper-Body ROI, DIP Post-Guard) | `PASSED` | [stage_07_catvton/implementation_report.md](file:///D:/ThuAo/reports/stage_07_catvton/implementation_report.md) |
| **Giai đoạn 8** | Weighted Visual Fit Assessment + Physical Size Disclaimer | `PASSED` | [stage_08/implementation_report.md](file:///d:/ThuAo/reports/stage_08/implementation_report.md) |
| **Giai đoạn 9** | Offline Desktop Tkinter App (User + Research Mode, Worker, Cancel, CLI) | `PASSED` | [stage_09/implementation_report.md](file:///d:/ThuAo/reports/stage_09/implementation_report.md) |
| **Giai đoạn 10** | Full Test Plan (15 TCs + 36 unit tests), DIP Textbook Mapping & E2E Showcase | `PASSED` | [stage_10/test_plan_and_report.md](file:///d:/ThuAo/reports/stage_10/test_plan_and_report.md) |
| **Nhiệm vụ Garment Fidelity (Gile, Màu, Logo & Regression)** | Phân tích nguyên nhân gốc, bộ test 279 SP / 837 cặp, khóa Baseline, sửa nhận diện mù Gile + Torso-Only Arm-Lock + Full-Frame CatVTON + YOLO-masked Adaptive CIELAB + Artifact-Free Logo Detail Preserve (v2) + kiểm chứng mở rộng 8+50 ca mới | `COMPLETED` | [10_FINAL_REPORT.md](file:///D:/ThuAo/reports/garment_fidelity/10_FINAL_REPORT.md) · [11_VISUAL_DEFECT_FIX_REPORT.md](file:///D:/ThuAo/reports/garment_fidelity/11_VISUAL_DEFECT_FIX_REPORT.md) |
| **Tinh gọn Kiến trúc & Báo cáo Đồ án Cuối kì** | Dọn mã legacy (`upper_core.py`, `benchmark_product.py`), cập nhật `README.md` / `desktop.py`, kiểm thử 37/37 PASS & viết báo cáo tổng hợp chi tiết mọi tính năng phục vụ bảo vệ HCMUTE | `COMPLETED` | [FINAL_COURSE_TECHNICAL_REPORT.md](file:///D:/ThuAo/reports/FINAL_COURSE_TECHNICAL_REPORT.md) |

---

## 2. Kết quả thực nghiệm nổi bật nhất

- **Nhiệm vụ Garment Fidelity (Gile, Bảo toàn màu sắc, Logo/Chữ & Regression — [10_FINAL_REPORT.md](file:///D:/ThuAo/reports/garment_fidelity/10_FINAL_REPORT.md))**:
  - **Nhận diện & ghép áo Gile**: Pilot GT Gile Mean IoU **99,41%** / Dice **99,70%**; nhận diện mù (`category_hint=None`) tăng từ **0,0%** → **100% (3/3 Pilot GT & 6/6 gile nam chuẩn)** và **63,2% (12/19 toàn bộ nhóm `01_vest`)**; tỷ lệ PASS ghép Gile CatVTON tăng từ **0,0% (0/8)** → **87,5% (7/8, 100% trên 7/7 ca Layer Mode)** với tỷ lệ mọc tay áo giả giảm từ **100% → 12,5% (0% ở Layer Mode)**.
  - **Bảo toàn màu sắc (CIEDE2000 $\Delta E_{00}$)**: Áo phông trơn CatVTON trung vị $\Delta E_{00}$ giảm từ **21,49 → 1,17** (8/8 `TC-07..14` PASS, đạt mục tiêu `≤ 3`); toàn bộ 40-TC trung vị $\Delta E_{00}$ giảm từ **23,04 → 1,48**; Classic DIP 837 cặp đạt trung vị **0,27** / P90 **1,05**.
  - **Bảo toàn Logo & Hình in**: `DAVIES` (`TC-16`) giảm $\Delta E_{00}$ từ **37,27 → 1,37** và phục hồi chữ trắng sắc nét; `ONTOP Adventure` (`TC-20`) giảm từ **40,12 → 0,71**; trung bình Logo Edge Retention tăng **0,371 → 0,888** (+139%), Logo SSIM tăng **0,206 → 0,368** (+78%).
  - **Tổng thể & Hiệu năng**: CatVTON 40-TC PASS tăng từ **2,5% (1/40) → 55,0% (22/40)**; Regression nhóm caro/họa tiết/polo/sơ mi tăng **0,0% → 46,2%** (không suy giảm); Peak VRAM **4,93 GB / 12 GB**, thời gian warm **22,17 s** (+18,2%, trong ngưỡng `≤ +20%`).
  - **Unit & Regression Tests**: **26/26 PASS** (`tests/test_tryon_pipeline.py` 8/8 + `test_processing.py` & `test_product.py` 18/18) + xác minh CLI E2E `desktop.py --tryon` thành công (`wear_mode=layer`, `protected_max_abs_diff=0`).

- **Unit & Integration Tests**: **35/35 PASS** (`2,54s`, 0 warning — đã bổ sung kiểm thử `Smart Agnostic Mask` Replace vs Layer Mode).
- **Nâng cấp Biến dạng & Ghép ảnh bằng CatVTON Offline (`core/warping/catvton_engine.py`, tích hợp mặc định trong `TryOnController` & `desktop.py`)**:
  - Chạy hoàn toàn offline (`local_files_only=True`) từ `models/pretrained/catvton/` (`mix-48k-1024` + SD 1.5 Inpainting UNet + `stabilityai/sd-vae-ft-mse` FP32 untiled) được điều khiển bởi Smart Agnostic Mask (Male YOLO26s-seg + Pose + Garment Semantics) và Upper-Body `3:4` ROI.
  - Đối chứng 6 kịch bản mẫu nam sạch ([classic_vs_catvton_showcase.png](file:///D:/ThuAo/reports/stage_07_catvton/classic_vs_catvton_showcase.png)): `protected_max_abs_diff = 0` trên 6/6 kịch bản, trung vị độ lệch màu $\Delta E_{ab} = 6{,}65$ (`tshirt_011.jpg` trắng đạt `1,85`, sơ mi sọc dài tay `5,69`), Peak VRAM **`5,05 GB` / 12 GB**, Peak RAM **`1,96 GB` / 11 GB**, tốc độ warm `30,35s` (giữ `Classic DIP` `1,60s` làm baseline đối chứng trực tiếp trên UI).
- **Person Segmentation Mẫu Nam (`upper_runs/train_upper_male_strictaug/weights/best.pt`, đã điều hướng mặc định trong `upper_core.py`)**:
  - Dữ liệu sạch hướng B (`datasets/upper_male_data`): **370 ảnh 100% mẫu nam tư thế đứng thẳng chính diện** (Train `266` / Val `49` / Test độc lập `55`, `289 pid` tách biệt, khử trùng lặp `dHash ≤ 5`, Mean Poly IoU `99,27%`).
  - Đối chứng trên 55 ảnh Test nam độc lập (so với baseline cũ `train_upper`): Mask mAP50-95 **90,4% → 99,3%** (+8,9%), Strict Mean IoU **91,43% → 97,05%** (+5,62%), Strict Min IoU **0,00% → 93,30%**, Mean Dice **94,51% → 98,50%**, Boundary F1 **59,72% → 77,32%** (+17,60%), lỗi đơn mask **1/55 → 0/55**, tốc độ `14,1 ms` / `83,2 MB` VRAM.
  - Bộ kiểm tra tư thế đầu vào sau khi siết đạt **24/24 `ok`** trên `datasets/real_test_male/input/`; E2E 4 kịch bản Replace + Layer chạy `1,20–1,43s` (warm), `protected_max_abs_diff = 0`, `156,7 MB` VRAM.
- **Product Segmentation (Stage 2C — Champion `product_runs/exp_2c8_resnet18_384_boundary/best.pt`)**:
  - Validation (5 ảnh): Mean IoU **99,28%** (từ 95,74%), Mean BF1 **98,23%** (từ 73,74%).
  - Observed Pilot Benchmark (10 ảnh): Mean IoU **99,24%** (từ 88,73%), Min IoU **97,93%** (từ 26,72%), Mean Dice **99,62%**, Mean BF1 **97,00%** (từ 66,44%), `0/10` ảnh lỗi, tốc độ `0,25 s`.
  - Trường hợp khó nhất `tshirt_011.jpg`: **26,72% → 97,93% IoU** và **10,06% → 91,58% BF1**.
- **Garment Semantics (Stage 3)**: Auto sleeve accuracy **90,0%** (27/30), sleeveless `not_applicable` **100%** (3/3), dịch chuyển đáy cổ trước RGB+Mask **+26,04 px**.
- **Human Validation (Stage 4)**: Kiểm thử 27 ảnh người thật (`7 ok / 7 warning / 13 rejected`), bắt đúng ca giơ tay, khoanh tay, nhiều người và mất hông (`0,30 s`).
- **Warping (Stage 5)**: `piecewise_affine` đạt NME **0,0065**, Jacobian `fold_rate` **0,46%** (giảm 33× so với TPS cũ), stretch **1,027**, `0,066 s`.
- **Occlusion, Inpainting & Compositing (Stages 6–7)**: `protected_max_abs_diff = 0` trên **12/12** kịch bản, Layer Mode giữ nguyên 100% áo trong (`inpainted_px = 0`), `edge_aware` giữ chuẩn sắc độ áo ($\Delta E_{ab} = 0{,}15$) và `0,00%` loang nền.
- **Desktop Offline Performance (Stage 9)**: Cold start **2,48 s**, Warm median **1,73 s**, P95 **2,72 s**, RAM đỉnh **1,60 GB**, VRAM đỉnh **155,2 MB**, Unicode Windows path & Offline **PASS**.

---

## 3. Các file mã nguồn đã tạo / cập nhật
- **Core modular (`core/`)**:
  - [core/garment_analysis/semantics.py](file:///d:/ThuAo/core/garment_analysis/semantics.py)
  - [core/human_analysis/body.py](file:///d:/ThuAo/core/human_analysis/body.py)
  - [core/warping/align.py](file:///d:/ThuAo/core/warping/align.py), [core/warping/catvton_engine.py](file:///D:/ThuAo/core/warping/catvton_engine.py)
  - [core/occlusion/masks.py](file:///d:/ThuAo/core/occlusion/masks.py)
  - [core/inpainting/restore.py](file:///d:/ThuAo/core/inpainting/restore.py)
  - [core/compositing/blend.py](file:///d:/ThuAo/core/compositing/blend.py)
  - [core/evaluation/visual_fit.py](file:///d:/ThuAo/core/evaluation/visual_fit.py)
  - [core/controller.py](file:///d:/ThuAo/core/controller.py)
- **Stage 2C & Desktop nâng cấp (tương thích ngược)**:
  - [product_model.py](file:///d:/ThuAo/product_model.py), [train_product.py](file:///d:/ThuAo/train_product.py), [product_seg.py](file:///d:/ThuAo/product_seg.py), [processing.py](file:///d:/ThuAo/processing.py), [product_dataset.py](file:///d:/ThuAo/product_dataset.py), [evaluate_product.py](file:///d:/ThuAo/evaluate_product.py), [desktop.py](file:///d:/ThuAo/desktop.py)
- **Huấn luyện & Dữ liệu mẫu nam sạch**:
  - [prepare_upper_male.py](file:///D:/ThuAo/prepare_upper_male.py), [upper_train.py](file:///D:/ThuAo/upper_train.py), [upper_core.py](file:///D:/ThuAo/upper_core.py)
- **Tests & Manifests**:
  - [test_product.py](file:///d:/ThuAo/test_product.py), [test_product_stage2b.py](file:///d:/ThuAo/test_product_stage2b.py), [tests/test_tryon_pipeline.py](file:///d:/ThuAo/tests/test_tryon_pipeline.py)
  - [datasets/manifests/product_hard_cases.csv](file:///d:/ThuAo/datasets/manifests/product_hard_cases.csv), [datasets/manifests/expansion_plan.csv](file:///d:/ThuAo/datasets/manifests/expansion_plan.csv)

---

## 4. Lỗi tồn đọng & Việc có thể mở rộng thêm
1. Duyệt nhãn bổ sung 65 ảnh trong `datasets/manifests/expansion_plan.csv` bằng `product_labeler.py` để lập tập Final Test độc lập cho 2C.7 (không dùng mask AI chưa duyệt làm GT).
2. Bổ sung 5 nhóm sản phẩm chưa có thư mục ảnh gốc (`áo thun cổ V`, `oversize`, `sweatshirt`, `áo khoác khóa kéo`, `áo ba lỗ`).
3. Thu thập ảnh thử đồ paired (cùng người mặc áo thật) và tọa độ mốc gán tay nếu cần đo SSIM/LPIPS paired và PCK tuyệt đối trong báo cáo khóa luận.
4. Lưu ý tệp nén lớn untracked `FITQKM_Stage2C_Input.zip.zip` (~422,8 MB) — không nên commit lên GitHub.

---

## 5. Lệnh chạy nhanh cho người dùng
- Mở ứng dụng Desktop Offline:
  ```powershell
  & D:\ThuAo\.venv\Scripts\python.exe desktop.py
  ```
- Chạy thử đồ qua CLI (chọn `--engine catvton` hoặc `--engine classic_dip`):
  ```powershell
  & D:\ThuAo\.venv\Scripts\python.exe desktop.py --tryon --engine catvton --quality fast --person datasets\real_test_male\input\MEN-Tees_Tanks-id_00006208-05_4_full.jpg --product datasets\products_raw\01_Ao_thun_tay_ngan\tshirt_011.jpg --out evaluation_runs
  ```
- Chạy toàn bộ 35 bài kiểm thử tự động:
  ```powershell
  & D:\ThuAo\.venv\Scripts\python.exe -m unittest -v test_product test_processing test_product_stage2b tests.test_tryon_pipeline
  ```
