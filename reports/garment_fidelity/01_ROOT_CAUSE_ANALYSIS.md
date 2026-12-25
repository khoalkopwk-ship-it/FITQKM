# Giai đoạn 1 — Báo cáo Phân tích Nguyên nhân Gốc (Root Cause Analysis)

**Ngày thực hiện**: 2026-12-26  
**Phạm vi kiểm tra**: Toàn bộ pipeline FITQKM hiện tại (`product_seg.py`, `processing.py`, `core/garment_analysis/semantics.py`, `core/human_analysis/body.py`, `core/warping/catvton_engine.py`, `core/warping/align.py`, `core/compositing/blend.py`, `core/controller.py`) trên 8 ảnh minh họa người dùng cung cấp + các ca đại diện từ kho sản phẩm local.  
**Ảnh trung gian 13 bước đã lưu đầy đủ tại**: `reports/garment_fidelity/diag_stage1/` (`case_davies_black_logo`, `case_ontop_black_graphic`, `case_gile_vest006`, `case_plain_white_polo`, `case_plaid_regression`).

---

## 1. Tổng hợp kiến trúc pipeline hiện tại

| Thành phần | Mô hình / Thuật toán | File & Hàm chính | Trọng số |
|---|---|---|---|
| Phân vùng người mẫu | YOLO26s-seg mẫu nam (train từ đầu, 97,05% IoU) | `upper_core.py::Upper.predict`, `core/human_analysis/body.py::analyze_human` | `upper_runs/train_upper_male_strictaug/weights/best.pt` |
| Khung xương & lọc tư thế | YOLO26n-pose + validator đứng thẳng chính diện | `core/human_analysis/body.py::validate_person_input` | `yolo26n-pose.pt` |
| Phân vùng sản phẩm | Hybrid (ResNet18-UNet 384 + Boundary Refinement + Quality-Gated Fallback Flood/Lab/GrabCut) | `processing.py::analyze_product`, `product_seg.py::refine_product_mask`, `assess_mask_quality` | `product_runs/exp_2c8_resnet18_384_boundary/best.pt` |
| Nhận diện kiểu áo & landmarks | Hình học đường bao + RGB/Mask neckline | `core/garment_analysis/semantics.py::_infer_geometry_type`, `analyze_garment` | Không dùng weights (thuật toán DIP) |
| Biến dạng & ghép (Chính) | CatVTON Offline (`mix-48k-1024`, SD1.5 Inpainting UNet + `sd-vae-ft-mse` FP32) + Smart Agnostic Mask + DIP Post-Guard | `core/warping/catvton_engine.py::build_smart_agnostic_mask`, `CatVTONEngine.synthesize` | `models/pretrained/catvton/` |
| Biến dạng & ghép (Baseline DIP) | Piecewise Affine / TPS + Skin-Aware Inpainting + Edge-Aware CIELAB Blending | `core/warping/align.py`, `core/inpainting/restore.py`, `core/compositing/blend.py` | Không dùng weights |

---

## 2. Phân tích từng lỗi đã xác minh bằng dữ liệu thực nghiệm

### Lỗi 1 — Áo phông đen có logo (`DAVIES`) bị đổi màu sang nâu và mất hoàn toàn logo/chữ in
- **Điều kiện xuất hiện**: Xảy ra ở cả `CatVTON Nhanh` và `CatVTON Nét cao` khi chạy trên ảnh người mẫu toàn thân với áo đen trơn/logo tương phản cao (`media_1798223846301_0d8b67c1.jpg`, `RGB median = [10, 10, 10]`).
- **File & hàm gây lỗi**: `core/warping/catvton_engine.py` → `build_smart_agnostic_mask()` (sinh `upper_roi`) và `CatVTONEngine.synthesize()` (cắt `roi_rgb = person_rgb[ry0:ry1, rx0:rx1]` trước khi resize về `768×1024`).
- **Bằng chứng thực nghiệm A/B (`reports/garment_fidelity/diag_stage1/case_davies_black_logo/`)**:
  - **Có `upper_roi` (hiện tại)**: `13_catvton_final.png` và `test_B_roi_cfg35.png` biến áo đen `RGB=[10,10,10]` thành áo nâu be `RGB=[185,154,139]`, `ΔE_ab = 11,94`, chữ `"DAVIES"` biến dạng mất màu trắng, xuất hiện đường dọc giả giữa thân áo.
  - **Tắt `upper_roi` (đưa toàn khung ảnh người chuẩn tỉ lệ `768×1024` khớp đúng miền huấn luyện `mix-48k-1024`)**: `test_A_fullbody_no_roi.png` khôi phục ngay **áo thun đen tuyền**, **chữ `"DAVIES"` trắng sắc nét**, thậm chí giữ được **tem trắng nhỏ ở gấu áo phải**, `ΔE_ab` giảm từ **`11,94` → `3,16`**.
- **Nguyên nhân gốc đã xác minh**:
  1. `upper_roi` phóng to thân trên chiếm ~60% khung `768×1024`, phá vỡ tỷ lệ không gian giữa người mẫu (`top half`) và ảnh áo (`bottom half`) mà self-attention của `CatVTON mix-48k-1024` học trên tập DressCode/VITON-HD, làm lệch tương ứng màu sắc và kết cấu.
  2. Thiếu lớp hậu xử lý **Color-Preserving Guard** (kiểm soát độ lệch màu CIELAB so với màu vải gốc khi đổi áo sáng ↔ tối cực mạnh) và thiếu cơ chế **Detail/Logo-Preserving Fusion** để bảo vệ các chi tiết chữ/logo nhỏ khỏi độ mờ 8× của không gian latent VAE.

---

### Lỗi 2 — Áo gile bị tự sinh thêm tay áo giả và thiếu phân loại tổng quát cho các kiểu gile
- **Điều kiện xuất hiện**: Ảnh minh họa #3 (gile xám có nút mặc ngoài áo thun đỏ) và `diag_stage1/case_gile_vest006/13_catvton_final.png` (gile kem mặc ngoài sơ mi ngắn tay hồng).
- **File & hàm gây lỗi**:
  1. `core/warping/catvton_engine.py::build_smart_agnostic_mask()` (dòng 104–166):
     - `base_mask = cv2.dilate(worn, ...)` kế thừa **toàn bộ vùng tay áo đang mặc trên người mẫu**.
     - `arm_mask` lại vẽ thêm vòng tròn vai (`cap_r`) và đoạn tay trên (`0.38 * upper_arm`).
     - `torso_env` mở rộng `half_w = 0.66 * sh_w` tràn ra ngoài khớp vai vào phần ống tay áo.
     - Kết quả: trên `05_agnostic_mask.png`, toàn bộ hai ống tay áo cũ nằm trong vùng trắng (`inpaint`) → CatVTON mặc định tô màu vải gile thành **hai tay áo ngắn giả**!
  2. `core/garment_analysis/semantics.py::_infer_geometry_type()` (dòng 120–125):
     - Luật nhận diện gile hiện tại quá hẹp (`aspect < 0.78`, `upper_w < 1.18 * mid_w`, `top_center_dip < 0.50`), không phân biệt được **gile cổ tròn, gile len dáng rộng, gile khóa kéo, gile cổ V kín khuy** với `tank_top` hoặc `tshirt_short` khi không có gợi ý tên thư mục (`category_hint = None`).
  3. `core/warping/catvton_engine.py` chưa phân biệt rõ hai trường hợp của gile:
     - **Gile mặc nhiều lớp (`layer` mode)**: phải **khóa bảo vệ (protect) toàn bộ hai ống tay áo trong + cửa sổ cổ/ngực áo trong**, chỉ mở `agnostic_mask` đúng vùng thân áo gile trong giới hạn hai đường khoét nách!
     - **Gile mặc trực tiếp (`replace` mode)**: phải bảo đảm vùng cánh tay tái tạo da tự nhiên hoặc giữ da thật, không sinh vải tay áo.

---

### Lỗi 3 — Áo phông trơn / áo sáng đổi màu trên nền áo cũ tương phản cao
- **Điều kiện xuất hiện**: Đổi áo cũ đen sang áo len kem (`ΔE_ab = 11,1`), hoặc áo thun đen trên mẫu mặc áo đỏ (`ΔE_ab = 11,94` khi bật `upper_roi`), hoặc áo trơn ở Classic DIP khi `harmonize_strength = 0.65` quá mạnh.
- **File & hàm gây lỗi**:
  1. `core/warping/catvton_engine.py::CatVTONEngine.synthesize()`: ngoài nguyên nhân `upper_roi` (đã chứng minh ở Lỗi 1), khi chuyển màu đối lập mạnh (đen ↔ trắng/kem), diffusion bị ảnh hưởng bởi ngữ cảnh ánh sáng của vùng da/quần tối xung quanh → cần bước **Bounded CIELAB Color Preservation** giữ nguyên Hue/Saturation theo sản phẩm gốc và chỉ giữ thành phần bóng đổ/nếp vải trên kênh độ sáng `L` có giới hạn!
  2. `core/compositing/blend.py::composite_tryon()`: `harmonize_strength = 0.65` có thể kéo sáng/tối áo trơn theo màu áo cũ nếu không giới hạn theo kênh `L` và loại trừ màu áo cũ.

---

### Lỗi 4 — Tỷ lệ kích hoạt `Hybrid Fallback` quá cao ở tầng phân vùng sản phẩm
- **Bằng chứng thực nghiệm**: 4/5 ảnh sản phẩm nền trắng sạch (`DAVIES`, `ONTOP`, `polo_010`, `shirt_long_013`) bị gắn cờ bất thường ở U-Net và chuyển sang `Hybrid Fallback (Flood Fill / Lab + GrabCut)` dù mask cuối vẫn tốt (`quality_score = 1.0`).
- **File liên quan**: `processing.py::analyze_product()` và `product_seg.py::assess_mask_quality()`.
- **Nhận xét**: Trên ảnh nền trắng đơn sắc, `Flood Fill` / `Lab + GrabCut` cho biên cực sắc, nhưng cần kiểm tra chỉ số IoU của cả ResNet18-UNet và Fallback trên 40 ảnh áo gile + 260 ảnh ngoài để xác định rõ ngưỡng `assess_mask_quality` có đang quá nhạy với `uncertain_frac` hay không (không giả định trước khi đo).

---

## 3. Phương án khắc phục tổng thể (được kiểm chứng bằng Ablation Study ở Giai đoạn 4–5)

1. **Tắt `upper_roi` mặc định trong `CatVTONEngine`** (dùng đúng framing `768×1024` bảo toàn tỉ lệ khớp hoàn toàn với phân bố huấn luyện `mix-48k-1024`), giải quyết triệt để lỗi mất màu & mất logo trên áo tối/trơn/logo.
2. **Nâng cấp nhận diện & xử lý hình học Áo Gile (`semantics.py` + `catvton_engine.py` + `align.py`)**:
   - Nâng cấp `_infer_geometry_type()` phân biệt đa đặc trưng (tỷ lệ khung, độ lõm khoét nách, chiều rộng dây vai, nẹp khuy/khóa kéo/đường mở giữa thân bằng RGB + gradient) cho đủ 9 nhóm gile (công sở, vest nút, len, cổ V, cổ tròn, khóa kéo, họa tiết, logo, dáng ôm/rộng).
   - Thiết kế riêng `build_sleeveless_gile_mask()` trong `build_smart_agnostic_mask()`: ở `layer` mode khóa bảo vệ tuyệt đối hai ống tay áo trong + cổ/ngực áo trong, thu `agnostic_mask` gọn trong lồng ngực giữa hai đường khoét nách → **triệt tiêu 100% tay áo giả**.
3. **Bổ sung module Bảo toàn Màu sắc có kiểm soát (`core/compositing/color_preserve.py`)**:
   - So sánh thực nghiệm 5 phương án (theo Mục 2.2): (1) giữ nguyên màu + alpha biên, (2) điều chỉnh L giới hạn trong LAB, (3) tách sắc độ `a,b` sản phẩm gốc + chiếu sáng `L` từ ảnh ghép 3D, (4) Adaptive CIELAB Illumination Blending có giới hạn, (5) hiện trạng hệ thống.
   - Bật/tắt độc lập để chạy Ablation Study, đo bằng **CIEDE2000 ($\Delta E_{00}$)**, sai lệch Hue, Saturation và Luminance trên vùng áo đã căn chỉnh (loại bỏ nền và biên).
4. **Bổ sung module Bảo toàn Logo, Chữ & Hình in (`core/compositing/detail_preserve.py`)**:
   - Tự động định vị vùng graphic/logo/chữ có độ tương phản cao bên trong mask sản phẩm (không cần nhận diện tên thương hiệu), ánh xạ tọa độ tương đối sang thân áo đích, kết hợp truyền chi tiết tần số cao (High-Frequency Detail Transfer) + bảo vệ khỏi làm mượt/mờ màu.
5. **Regression Testing bắt buộc** trên áo sơ mi caro, sọc ngang/dọc, họa tiết phức tạp, polo, sơ mi trơn, tay dài và oversize để đảm bảo không suy giảm nhóm đang hoạt động tốt.
