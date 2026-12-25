# Báo cáo Giai đoạn 5 — Geometric Alignment & Garment Warping

- **Trạng thái**: `PASSED` (Ngày: 2026-12-25)
- **Module triển khai**: [align.py](file:///d:/ThuAo/core/warping/align.py)

## 1. Biến đổi tọa độ thuận/nghịch & Các thuật toán so sánh
- `CoordTransform`: Ánh xạ thuận/nghịch giữa tọa độ ảnh gốc ↔ tọa độ crop ↔ tọa độ chuẩn hóa `[0, 1]`, đã kiểm thử đơn vị sai số $< 10^{-6}$.
- Triển khai & so sánh 4 thuật toán biến dạng ngược (dùng RGB nhân trước với alpha để khử quầng viền trắng):
  1. `similarity` (4 DOF: quay, tỉ lệ đều, tịnh tiến).
  2. `affine` (6 DOF: biến đổi tuyến tính toàn cục).
  3. `piecewise_affine` (lưới 11 tam giác giải phẫu cho áo có tay / 7 tam giác cho áo không tay, kiểm tra dấu diện tích chống đảo tam giác, không sinh bóng ma ngoài lưới).
  4. `tps` (Thin Plate Spline chuẩn hóa tọa độ $[0,1]$ với hệ số điều chuẩn $\lambda = 0{,}12$).

## 2. Kết quả thực nghiệm so sánh 4 thuật toán (4 kịch bản đại diện: Short→Short, Short→Long, Long→Short, Layer Blazer)
| Thuật toán | Landmark NME | Jacobian Fold Rate ($\det J \le 0$) | Anisotropy Stretch | Visual Fit Score | Thời gian Warp |
|---|---:|---:|---:|---:|---:|
| `similarity` | 0,1497 | 0,00% | 1,000 | 90,03 | 0,0779 s |
| `affine` | 0,1263 | 0,00% | 1,015 | 90,45 | 0,0780 s |
| **`piecewise_affine` (Chọn mặc định)** | **0,0065** | **0,46%** | **1,027** | **92,03** | **0,0662 s** |
| `tps` (chuẩn hóa, $\lambda=0{,}12$) | 0,0289 | 1,79% | 1,174 | 90,70 | 0,0842 s |

## 3. Phân tích & Quyết định kỹ thuật
- Trước khi chuẩn hóa tọa độ TPS, TPS ở hệ tọa độ pixel đạt `NME = 0,0053` nhưng gây gập lưới nặng tới `15,45%` (lên tới `38,68%` ở ca tay dài). Sau khi chuẩn hóa TPS về $[0,1]$ với $\lambda=0{,}12$, tỷ lệ gập giảm mạnh xuống `1,79%`.
- **`piecewise_affine`** đạt đồng thời NME thấp nhất (`0,0065`), tỷ lệ gập rất nhỏ (`0,46%`), độ kéo giãn họa tiết gần như bằng 1 (`1,027`), điểm Visual Fit cao nhất (`92,03`) và tốc độ nhanh nhất (`0,066 s`) → **chọn làm phương pháp mặc định**, giữ cả 4 phương pháp để đối chiếu trong Chế độ nghiên cứu.
- Minh chứng trực quan: [warp_methods_comparison.png](file:///d:/ThuAo/reports/stage_05/figures/warp_methods_comparison.png), số liệu tại [metrics_after.csv](file:///d:/ThuAo/reports/stage_05/metrics_after.csv).
