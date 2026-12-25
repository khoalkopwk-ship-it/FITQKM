# Báo cáo Kiểm thử Tổng thể & Ablation Study — Giai đoạn 10 (FITQKM)

- **Ngày hoàn tất**: 2026-12-25
- **Nhánh**: `refactor/desktop-virtual-tryon`
- **Tổng số Unit & Integration Tests**: **36/36 PASS** (`2.047s`, 0 warning)

---

## 1. Kế hoạch & Kết quả Kiểm thử Chức năng (Test Plan — Mục 10.1)

| Test ID | Mục đích | Đầu vào / Điều kiện | Kết quả mong đợi | Kết quả thực tế | Kết luận |
|---|---|---|---|---|---|
| `TC-01` | Bộ kiểm thử đơn vị toàn dự án | `unittest` 5 suite (`test_product`, `test_processing`, `test_product_stage2b`, `test_engine`, `tests.test_tryon_pipeline`) | 100% PASS, 0 lỗi | **36/36 PASS** trong `2,047s` | **PASS** |
| `TC-02` | Ảnh sản phẩm tương phản cực thấp (`tshirt_011.jpg`, $\Delta E=2{,}59$) | ResNet18-384 Hybrid (`analyze_product`) | IoU $\ge 90\%$, BF1 $\ge 85\%$ | **IoU 97,93%, Dice 98,95%, BF1 91,58%** | **PASS** |
| `TC-03` | Ảnh sản phẩm cắt sát có bóng (`shirt_short_009.jpg`) | ResNet18-384 Hybrid | Không sụp đổ như truyền thống (2,05%), IoU $\ge 95\%$ | **IoU 98,03%, BF1 83,72%** | **PASS** |
| `TC-04` | PNG có kênh alpha trong suốt | Synthetic RGBA alpha (`test_alpha_exact`, `test_png_alpha_preserved`) | Giữ nguyên chính xác 100% alpha gốc | Khớp từng pixel (`array_equal=True`) | **PASS** |
| `TC-05` | Bảo toàn lỗ tay gile & lấp lỗ nhiễu nhỏ | Gile mask + pinhole + large armhole (`test_refine_preserves_large_opening_fills_pinhole`) | Lấp pinhole, giữ nguyên lỗ tay lớn | Lấp đúng lỗ 3×3, giữ nguyên lỗ 50×20 | **PASS** |
| `TC-06` | Áo không tay không đặt mốc cửa tay giả | `06_Ao_gile` (3 ảnh GT + synthetic) | 4 mốc `cuff_*` = `None` (`not_applicable`) | **100% (3/3)** gile gắn đúng `not_applicable` | **PASS** |
| `TC-07` | Từ chối ảnh đầu vào sai (khoanh tay) | `03_ao-dai-tay-trang_j893KVq9xK0.jpg` | Từ chối kèm thông báo khoanh tay | Bị từ chối đúng lý do (`ValueError`) | **PASS** |
| `TC-08` | Từ chối ảnh nhiều người | `01_hoa-tiet-do-kin-than_LvPRNMgCR5E.jpg` | Từ chối kèm thông báo >1 người | Bị từ chối đúng lý do (`Phát hiện 2 người`) | **PASS** |
| `TC-09` | Từ chối ảnh cắt mất hông | `01_ao-thun-den_dmaT2aD2CY8.jpg` | Từ chối do thiếu `left_hip, right_hip` | Bị từ chối đúng lý do | **PASS** |
| `TC-10` | Cảnh báo ca giơ tay | `04_ao-dai-tay-trang-nang-tay_EdLOP7hoki0.jpg` | Cảnh báo cánh tay không buông xuôi | `severity = warning`, cảnh báo rõ ràng | **PASS** |
| `TC-11` | Replace Mode (Tay ngắn↔Tay dài, Oversize, Polo, Sơ mi, Len, Hoodie) | 10 kịch bản `S01–S08, S11–S12` | Ghép đúng dáng, `protected_max_diff = 0` | 10/10 thành công, Fit `85,2–96,0`, `protDiff = 0` | **PASS** |
| `TC-12` | Layer Mode (Blazer, Gile mặc ngoài áo cũ) | `S09` (Blazer), `S10` (Gile) | Giữ nguyên áo trong (`inpainted_px = 0`), mở vùng chữ V | `inpainted_px = 0`, Fit `90,2` & `92,5`, `protDiff = 0` | **PASS** |
| `TC-13` | Xử lý lỗi thiếu checkpoint | Truyền `--weights missing.pt` | Báo `FileNotFoundError` rõ ràng | Bắt đúng `FileNotFoundError` | **PASS** |
| `TC-14` | Đường dẫn Windows có dấu Tiếng Việt + Lưu & kiểm tra kết quả | `Thư_mục_Tiếng_Việt_ảnh_thử/người_mẫu_01.jpg` | Chạy thành công, lưu đủ PNG & JSON | `unicode_ok = True`, `save_ok = True` | **PASS** |
| `TC-15` | CLI Desktop trọn quy trình (`desktop.py --tryon`) | `01_ao-thun-trang` + `blazer_006` (`layer`) | Trả JSON đầy đủ meta, visual_fit, disclaimer | Chạy exit code 0, đầy đủ trường dữ liệu | **PASS** |

---

## 2. Bảng Đánh giá Tổng hợp theo từng Module (Mục 10.2)

| Module | Chỉ số thực đo chính | Kết quả đạt được | Trạng thái |
|---|---|---|---|
| **Product Segmentation (Stage 2C)** | Mean IoU / Min IoU / Dice / BF1 / Time | **99,24% / 97,93% / 99,62% / 97,00% / 0,25s** (Refined); **99,06% / 97,93% / 97,08% / 0,50s** (Hybrid) trên 10 ảnh Pilot Benchmark; **99,28% IoU / 98,23% BF1** trên Val | **PASSED** |
| **Person Segmentation (Baseline)** | YOLO26s-seg upper + Guided Refinement | 24/27 ảnh người thật tách đúng 1 vùng áo (3 ảnh trùng nền/2 người báo lỗi rõ) | **PASSED (Baseline)** |
| **Garment Semantics & Landmarks (Stage 3)** | Auto Sleeve Acc / Sleeveless `N/A` Acc / Front-Neck Shift | **90,0%** (27/30) / **100,0%** (3/3) / **+26,04 px** (RGB+Mask vs đường bao ngoài) | **PASSED** |
| **Human Analysis & Input Validator (Stage 4)** | Validation trên 27 ảnh thật / Raised-arm detection / Time | `7 ok`, `7 warning`, `13 rejected`; bắt đúng giơ tay, khoanh tay, nhiều người, mất hông; **0,30s** | **PASSED** |
| **Warping (Stage 5)** | Landmark NME / Jacobian Fold Rate / Stretch / Time | **`piecewise_affine`: NME 0,0065 / fold 0,46% / stretch 1,027 / 0,066s** (tốt nhất trong 4 phương pháp) | **PASSED** |
| **Occlusion & Inpainting (Stage 6)** | 10 mask invariants / Layer `inpaint=0` / Protected Max Diff | **100% bất biến đúng**, Layer Mode không xóa áo trong, **`protected_max_diff = 0`** | **PASSED** |
| **Compositing & Harmonization (Stage 7)** | Protected Max Diff / Chroma $\Delta E_{ab}$ / Exterior Changed / Seam | **`edge_aware`: protDiff=0 / $\Delta E_{ab}=0{,}15$ / ext=0,00% / seam=114,9** (giảm 44% so với `hard`) | **PASSED** |
| **Visual Fit Assessment (Stage 8)** | Weighted Score (12 kịch bản) & Physical Size Disclaimer | Mean **91,48/100** (85,2–96,0); luôn đính kèm cảnh báo không khẳng định size vật lý | **PASSED** |
| **Desktop Offline App (Stage 9)** | Cold / Warm Median / P95 / RAM / VRAM / Unicode | **2,48s / 1,73s / 2,72s / 1,60 GB / 155 MB**; Unicode & Offline **PASS** | **PASSED** |

---

## 3. Kết quả 12 Kịch bản Thử đồ Đa dạng (Easy / Medium / Hard — Mục 10.3)

| ID | Mức độ | Kịch bản | Chế độ | Visual Fit | Fold Rate | Protected Diff | Color $\Delta E$ | Thời gian |
|---|---|---|---|---:|---:|---:|---:|---:|
| `S01` | Easy | Short→Short (Áo trắng tương phản thấp `tshirt_011`) | Replace | 91,5 | 0,33% | 0 | 2,08 | 2,44 s |
| `S02` | Easy | Short→Polo Short (Mẫu nữ tóc dài) | Replace | 90,3 | 0,19% | 0 | 1,48 | 2,78 s |
| `S03` | Medium | Short→Long Shirt (Kẻ sọc dài tay) | Replace | 95,6 | 0,73% | 0 | 1,51 | 1,45 s |
| `S04` | Hard | Long→Short (Tái tạo da cánh tay) | Replace | 90,8 | 0,33% | 0 | 2,15 | 2,66 s |
| `S05` | Medium | Long→Long Hoodie (Tư thế cầm máy ảnh `warning`) | Replace | 85,2 | 1,32% | 0 | 3,75 | 1,41 s |
| `S06` | Medium | Slim→Oversize (Mẫu nữ tóc dài) | Replace | 93,5 | 0,20% | 0 | 0,26 | 1,84 s |
| `S07` | Medium | Shirt→Short White Shirt (`shirt_short_009`) | Replace | 96,0 | 0,55% | 0 | 2,67 | 1,62 s |
| `S08` | Medium | Oversize→Long Polo (`polo_long_002`) | Replace | 91,1 | 0,60% | 0 | 6,72 | 1,60 s |
| `S09` | Hard | **Layer Mode**: Blazer mặc ngoài áo thun | Layer | 90,2 | 0,45% | 0 | 1,45 | 1,49 s |
| `S10` | Hard | **Layer Mode**: Gile mặc ngoài sơ mi | Layer | 92,5 | 0,80% | 0 | 1,38 | 1,55 s |
| `S11` | Medium | Oversize→Sweater | Replace | 89,1 | 1,14% | 0 | 2,14 | 1,87 s |
| `S12` | Hard | Oversize→Long Sleeve | Replace | 92,0 | 0,54% | 0 | 1,14 | 2,19 s |

- Minh chứng trực quan 12 kịch bản Trước/Sau:
  - [tryon_showcase_part1.png](file:///d:/ThuAo/reports/stage_10/figures/tryon_showcase_part1.png) (`S01–S06`)
  - [tryon_showcase_part2.png](file:///d:/ThuAo/reports/stage_10/figures/tryon_showcase_part2.png) (`S07–S12`)

---

## 4. Hạn chế còn tồn tại & Hướng phát triển tiếp theo (Báo cáo trung thực)
1. **Quy mô Ground Truth & Tập Final Test độc lập (2C.7)**: Tập GT phân vùng sản phẩm mới có 30 ảnh đã duyệt (trong đó 10 ảnh Pilot Benchmark đã quan sát). Đã lập sẵn `datasets/manifests/expansion_plan.csv` cho 65 ảnh chưa duyệt; cần người dùng duyệt nhãn mở rộng và bổ sung 5 nhóm còn thiếu (`áo thun cổ V`, `oversize`, `sweatshirt`, `áo khoác khóa kéo`, `áo ba lỗ`) để khóa tập Final Test độc lập thống kê chặt chẽ hơn.
2. **Nhãn điểm mốc gán tay & Ảnh thử đồ có cặp thật (Paired Try-On GT)**: Chưa có bộ ảnh chụp cùng 1 người mặc cả áo cũ và áo đích thật để đo SSIM/LPIPS paired, và chưa có tọa độ 13 điểm mốc gán tay để đo PCK tuyệt đối.
3. **Biến dạng 2D hình học trên tư thế xoay ngang/vật che khuất phức tạp**: Như thể hiện rõ ở `S05` (người xoay nghiêng cầm máy ảnh), phương pháp biến dạng hình học 2D không thể suy diễn nếp vải 3D hay vật thể lạ cầm trước ngực; các ca tư thế chuẩn chính diện (`S01`, `S03`, `S07`, `S10`) cho chất lượng tốt và ổn định nhất.
4. **Dải biên nhỏ áo cũ ở vai rộng**: Khi vai áo cũ phồng hơn lưới tam giác vai của áo mới (`S01`, `S09`), có thể còn dải viền hẹp cần mở rộng vùng nới nhẹ ở vai hoặc kết hợp Human Parsing pretrained chuyên sâu hơn trong phiên bản sau.
