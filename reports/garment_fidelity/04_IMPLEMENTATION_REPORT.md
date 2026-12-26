# BÁO CÁO TRIỂN KHAI CẢI TIẾN MÃ NGUỒN (GIAI ĐOẠN 4)

## 1. Danh sách file tạo mới và chỉnh sửa
### File tạo mới
1. [core/evaluation/fidelity_metrics.py](file:///D:/ThuAo/core/evaluation/fidelity_metrics.py): Cài đặt chuẩn công thức CIEDE2000 ($\Delta E_{00}$, Sharma et al. 2005) dạng vector hóa, đo lệch Hue/Saturation/Luminance, SSIM + ORB + Edge Retention vùng logo, Texture Consistency cho họa tiết, và bộ phát hiện rò rỉ tay áo giả cho áo gile.
2. [core/compositing/color_preserve.py](file:///D:/ThuAo/core/compositing/color_preserve.py): Triển khai đầy đủ 5 phương pháp bảo toàn màu (`none`, `alpha_border_only`, `lab_l_bounded`, `chromaticity_illumination_split`, `adaptive_cielab`), sử dụng mặt nạ áo 3D thực tế (`synth_cloth_mask`) từ Male YOLO26s-seg để không tạo viền halo hay tô nhầm nền, đảm bảo `protected_max_abs_diff == 0`.
3. [core/compositing/detail_preserve.py](file:///D:/ThuAo/core/compositing/detail_preserve.py): Phát hiện vùng logo/chữ/hình in cục bộ không phụ thuộc thương hiệu (`detect_graphic_logo_regions`, tự động bỏ qua họa tiết toàn áo như caro/sọc khi `mad >= 16.0` hoặc `area_frac > 0.45`), căn chỉnh đa tỷ lệ NCC (`_find_local_shift_multiscale`) và ghép chi tiết sắc nét theo bản đồ bóng đổ 3D (`L_rel`) chống bóng ma.

### File chỉnh sửa
1. [core/garment_analysis/semantics.py](file:///D:/ThuAo/core/garment_analysis/semantics.py): Viết lại `_infer_geometry_type(mask, rgb=None)` dựa trên bất biến hình học vật lý (`armhole_slope = w25 - w10`, `aspect`, `hem_outer`, `multi_part_frac`) kết hợp đường may dọc nách bên trong (`seam_ratio` đã lọc biên ngoài) và đặc trưng gile (`bot_notch`, `placket_ratio`, `vneck_depth_frac`) phân biệt rõ `gile` (`layer`) vs `tank_top` (`replace`) vs tay ngắn/dài mà không cần `category_hint`.
2. [core/warping/catvton_engine.py](file:///D:/ThuAo/core/warping/catvton_engine.py):
   - Sửa `build_smart_agnostic_mask()` cho `sleeve == 'sleeveless'` ở chế độ `layer`: tạo đa giác thân áo gile nằm gọn trong đường khoét nách (`vest_torso_b`), khóa cứng 100% hai cánh tay & tay áo trong (`arm_protect_mask`) và cửa sổ cổ chữ V (`inner_garment_keep_mask`), triệt tiêu hoàn toàn tay áo giả.
   - Mở rộng vùng xóa tay dưới cho chế độ chuyển dài tay → ngắn tay.
   - Hỗ trợ `upper_roi=None` (full-frame `768×1024`) khớp phân bố huấn luyện `CatVTON mix-48k-1024`.
3. [core/compositing/__init__.py](file:///D:/ThuAo/core/compositing/__init__.py): Export các module bảo toàn màu & logo.
4. [core/controller.py](file:///D:/ThuAo/core/controller.py): Tích hợp `catvton_full_frame`, `color_preserve_method`, `preserve_logo_detail`, `catvton_steps` vào `TryOnConfig`; trích xuất `synth_cloth_mask` bằng `upper_core.upper.predict()` (~20 ms) cho bảo toàn màu sắc sạch viền; giữ nguyên khả năng rollback về Baseline qua cấu hình.
5. [desktop.py](file:///D:/ThuAo/desktop.py): Bổ sung combobox `Màu sắc` (5 chế độ), checkbox `Bảo toàn Logo/Chữ` trên thanh Chế độ nghiên cứu và tham số CLI `--color-preserve`, `--no-detail-preserve`, `--catvton-roi-crop`.
6. [tests/test_tryon_pipeline.py](file:///D:/ThuAo/tests/test_tryon_pipeline.py): Bổ sung kiểm thử đơn vị cho nhận diện mù gile, khóa tay áo gile, 5 phương pháp màu, công thức CIEDE2000, khôi phục logo bị mất và tự động bỏ qua họa tiết caro.

## 2. Trọng số & Dependency
- **Không cần huấn luyện lại bất kỳ mô hình nào** (ResNet18-UNet 384 đã đạt 99,41% IoU trên gile; Male YOLO26s-seg đã đạt 97,05% IoU; CatVTON `mix-48k-1024` đã tương thích khi truyền đúng tỷ lệ khung hình `768×1024` và mask).
- **Không phát sinh dependency ngoài mới** — hoạt động 100% offline trong `D:\ThuAo\.venv`.

## 3. Hướng dẫn chạy lại kiểm thử & Khôi phục Baseline
- Chạy kiểm thử đơn vị (26 tests):
  ```powershell
  D:\ThuAo\.venv\Scripts\python.exe -m unittest discover -s D:\ThuAo\tests -v
  D:\ThuAo\.venv\Scripts\python.exe -m unittest D:\ThuAo\test_processing.py D:\ThuAo\test_product.py -v
  ```
- Chạy ứng dụng Desktop hoặc CLI:
  ```powershell
  D:\ThuAo\.venv\Scripts\python.exe D:\ThuAo\desktop.py
  # Hoặc khôi phục hành vi Baseline bằng CLI:
  D:\ThuAo\.venv\Scripts\python.exe D:\ThuAo\desktop.py --tryon --person <person.jpg> --product <prod.jpg> --catvton-roi-crop --color-preserve none --no-detail-preserve
  ```
