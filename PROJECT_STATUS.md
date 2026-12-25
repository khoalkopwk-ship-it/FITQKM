# FITQKM — Trạng thái Dự án (PROJECT_STATUS)

- **Đồ án**: Xử lý ảnh số — Trường Đại học Sư phạm Kỹ thuật TP.HCM (HCMUTE)
- **Mục tiêu tổng thể**: Ứng dụng desktop offline thử trang phục thân trên nam trên ảnh tĩnh, kết hợp thuật toán xử lý ảnh số cổ điển và học sâu, có cơ sở lý thuyết rõ ràng và kiểm chứng thực nghiệm đầy đủ.
- **Thư mục local**: `D:\ThuAo`
- **Repository**: `https://github.com/khoalkopwk-ship-it/FITQKM.git`
- **Nhánh phát triển**: `refactor/desktop-virtual-tryon`
- **Cập nhật lần cuối**: 2026-12-25

---

## 1. Bảng tiến độ toàn bộ các giai đoạn

| Giai đoạn | Mô tả | Trạng thái | Báo cáo / Minh chứng |
|---|---|---|---|
| **Baseline Person Seg** | YOLO26s-seg lớp `upper` (`upper_runs/train_upper/weights/best.pt`) | `PASSED` | Giữ nguyên baseline |
| **Giai đoạn 2C.0** | Kiểm kê mã nguồn, toàn vẹn 30 GT, tái lập baseline & phân tích lỗi | `PASSED` | [stage_02c/metrics_before.csv](file:///d:/ThuAo/reports/stage_02c/metrics_before.csv) |
| **Giai đoạn 2C.1–2C.6, 2C.8–2C.9** | Hard-case taxonomy, Aug v2, Resolution, Loss Ablation, Boundary Refinement, Hybrid Gating, ResNet18-UNet 384, Charts & Report | `PASSED` | [stage_02c/implementation_report.md](file:///d:/ThuAo/reports/stage_02c/implementation_report.md) |
| **Giai đoạn 2C.7** | Kế hoạch mở rộng 65 ảnh GT & khóa Final Test độc lập | `IN_PROGRESS` | Đã lập [expansion_plan.csv](file:///d:/ThuAo/datasets/manifests/expansion_plan.csv); chờ người dùng duyệt nhãn mở rộng bằng `product_labeler.py` |
| **Giai đoạn 3** | Garment Semantic Analysis, RGB+Mask Front Neckline & Landmark Detection | `PASSED` | [stage_03/implementation_report.md](file:///d:/ThuAo/reports/stage_03/implementation_report.md) |
| **Giai đoạn 4** | Human Pose, Input Condition Validator, Anatomical Parsing & Body Anchors | `PASSED` | [stage_04/implementation_report.md](file:///d:/ThuAo/reports/stage_04/implementation_report.md) |
| **Giai đoạn 5** | Invertible Coords & 4-Method Warping Study (`piecewise_affine` selected) | `PASSED` | [stage_05/implementation_report.md](file:///d:/ThuAo/reports/stage_05/implementation_report.md) |
| **Giai đoạn 6** | 10 Intermediate Masks, Replace vs Layer Mode & 3-Method Inpainting | `PASSED` | [stage_06/implementation_report.md](file:///d:/ThuAo/reports/stage_06/implementation_report.md) |
| **Giai đoạn 7** | 7-Method Compositing Study & CIELAB Luminance Harmonization | `PASSED` | [stage_07/implementation_report.md](file:///d:/ThuAo/reports/stage_07/implementation_report.md) |
| **Giai đoạn 8** | Weighted Visual Fit Assessment + Physical Size Disclaimer | `PASSED` | [stage_08/implementation_report.md](file:///d:/ThuAo/reports/stage_08/implementation_report.md) |
| **Giai đoạn 9** | Offline Desktop Tkinter App (User + Research Mode, Worker, Cancel, CLI) | `PASSED` | [stage_09/implementation_report.md](file:///d:/ThuAo/reports/stage_09/implementation_report.md) |
| **Giai đoạn 10** | Full Test Plan (15 TCs + 36 unit tests), DIP Textbook Mapping & E2E Showcase | `PASSED` | [stage_10/test_plan_and_report.md](file:///d:/ThuAo/reports/stage_10/test_plan_and_report.md) |

---

## 2. Kết quả thực nghiệm nổi bật nhất

- **Unit & Integration Tests**: **36/36 PASS** (`2.047s`, 0 warning).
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
  - [core/warping/align.py](file:///d:/ThuAo/core/warping/align.py)
  - [core/occlusion/masks.py](file:///d:/ThuAo/core/occlusion/masks.py)
  - [core/inpainting/restore.py](file:///d:/ThuAo/core/inpainting/restore.py)
  - [core/compositing/blend.py](file:///d:/ThuAo/core/compositing/blend.py)
  - [core/evaluation/visual_fit.py](file:///d:/ThuAo/core/evaluation/visual_fit.py)
  - [core/controller.py](file:///d:/ThuAo/core/controller.py)
- **Stage 2C & Desktop nâng cấp (tương thích ngược)**:
  - [product_model.py](file:///d:/ThuAo/product_model.py), [train_product.py](file:///d:/ThuAo/train_product.py), [product_seg.py](file:///d:/ThuAo/product_seg.py), [processing.py](file:///d:/ThuAo/processing.py), [product_dataset.py](file:///d:/ThuAo/product_dataset.py), [evaluate_product.py](file:///d:/ThuAo/evaluate_product.py), [desktop.py](file:///d:/ThuAo/desktop.py)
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
- Chạy thử đồ qua CLI:
  ```powershell
  & D:\ThuAo\.venv\Scripts\python.exe desktop.py --tryon --person real_test\input\01_ao-thun-trang_UzccOMYmrog.jpg --product datasets\products_raw\03_So_mi_tay_dai\shirt_long_013.jpg --out evaluation_runs
  ```
- Chạy toàn bộ 36 bài kiểm thử tự động:
  ```powershell
  & D:\ThuAo\.venv\Scripts\python.exe -m unittest -v test_product test_processing test_product_stage2b test_engine tests.test_tryon_pipeline
  ```
