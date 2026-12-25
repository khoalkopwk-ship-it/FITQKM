# Báo cáo Giai đoạn 6 — Xử lý Che khuất (Occlusion) & Tái tạo Ảnh (Inpainting)

- **Trạng thái**: `PASSED` (Ngày: 2026-12-25)
- **Module triển khai**: [masks.py](file:///d:/ThuAo/core/occlusion/masks.py), [restore.py](file:///d:/ThuAo/core/inpainting/restore.py)

## 1. Hệ thống 10 Mặt nạ Trung gian & Phân tách Replace / Layer Mode
- Xây dựng và kiểm định bất biến toán học (`validate_mask_relationships`) cho đủ 10 mặt nạ: `old_garment_mask`, `new_garment_mask`, `overlap_mask`, `old_garment_visible_mask`, `new_coverage_mask`, `skin_mask`, `background_mask`, `protected_region_mask` (mặt, tóc, bàn tay, vùng cọ người dùng), `occlusion_mask`, `inpaint_mask` (tách tiếp `inpaint_skin_mask` và `inpaint_bg_mask`).
- **Replace Mode**: Loại bỏ phần áo cũ bị lộ ngoài áo mới, tách vùng da cần tái tạo (trục cổ & cánh tay) khỏi vùng nền.
- **Layer Mode (Vest, Blazer, Gile)**: Tuyệt đối giữ nguyên áo đang mặc (`inpaint_mask = ∅`), mở vùng chữ V phía trước (`front_opening`) để áo trong hiển thị tự nhiên.

## 2. So sánh 3 phương pháp tái tạo vùng lộ (`S04` Long→Short, `S01` Short→Short, `S09` Layer)
| Phương pháp | Nguyên lý xử lý ảnh | Max diff vùng bảo vệ | Seam Gradient | Thời gian |
|---|---|---:|---:|---:|
| `telea` | OpenCV Fast Marching Method (truyền cường độ theo khoảng cách) | **0 px** | 120,22 | 0,0612 s |
| `navier_stokes` | OpenCV Fluid Dynamics (bảo toàn đường đẳng sáng isophote) | **0 px** | 119,52 | 0,0684 s |
| **`skin_aware_hybrid` (Mặc định)** | Tách nền (Telea) và da (CIELAB thích nghi theo người mẫu + đổ bóng trụ Lambertian theo trục cánh tay + chuyển tiếp mượt) | **0 px** | 123,19 | 0,1669 s |

- Minh chứng trực quan: [inpaint_methods_comparison.png](file:///d:/ThuAo/reports/stage_06/figures/inpaint_methods_comparison.png), số liệu tại [metrics_after.csv](file:///d:/ThuAo/reports/stage_06/metrics_after.csv).
- **Cảnh báo minh bạch**: Khi diện tích vùng da tái tạo vượt `18%` diện tích áo cũ (ví dụ tay dài sang tay ngắn che sâu), hệ thống chủ động phát cảnh báo để người dùng kiểm tra độ tự nhiên cánh tay.
