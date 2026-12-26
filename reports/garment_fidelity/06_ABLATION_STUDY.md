# BÁO CÁO ABLATION STUDY (TRÊN TẬP `dev` ĐỘC LẬP)

Mọi thử nghiệm tối ưu và lựa chọn phương pháp chỉ thực hiện trên **10 cặp thuộc tập `dev` + 2 ảnh minh họa (`DAVIES`, `ONTOP`)**, tuyệt đối không dùng tập `final_test`.

## 1. So sánh 5 phương pháp Bảo toàn màu sắc (cùng đầu ra Full-Frame CatVTON)
| Phương pháp | ΔE2000 Swatch Median | ΔE2000 P90 | Hue Diff (°) | Sat Diff | Lum Diff | Fold L* Std | Plaid SSIM | Nhận xét |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `none` | 11.081 | 34.655 | 29.0 | 0.12 | 17.77 | 17.66 | 0.1746 | Lệch màu nặng (áo đen/trắng bị xám/be) |
| `alpha_border_only` | 0.027 | 1.136 | 0.0 | 0.0 | 0.0 | 15.32 | 0.8972 | ΔE thấp nhất nhưng đè phẳng 2D, mất nếp gấp 3D tự nhiên |
| `lab_l_bounded` | 4.21 | 6.692 | 1.0 | 0.02 | 7.71 | 13.5 | 0.7301 | Khóa chroma theo warp 2D, dễ lộ biên khi dáng 3D lệch warp |
| `chromaticity_illumination_split` | 0.421 | 1.02 | 16.0 | 0.07 | 6.58 | 14.51 | 0.2232 | Giữ tốt nếp gấp nhưng dịch sắc mạnh trên áo nhiều họa tiết |
| `adaptive_cielab` | 3.495 | 5.315 | 19.0 | 0.06 | 7.36 | 15.4 | 0.2179 | **Được chọn**: Tự điều chỉnh cường độ theo ΔE & loại vải (trơn vs họa tiết) + mặt nạ YOLO 3D |

## 2. Phân tích đóng góp từng thành phần (A0 → A4)
| Cấu hình | ΔE2000 Median | ΔE2000 P90 | Vest Fake Sleeve | Arm Leak | Logo SSIM | Logo Edge Ret | Plaid SSIM |
|---|---:|---:|---:|---:|---:|---:|---:|
| `A0_Baseline` | 13.387 | 50.593 | 100% | 0.8805 | 0.1439 | 0.4036 | 0.1668 |
| `A1_FullFrame` | 6.081 | 17.409 | 100% | 0.8180 | 0.1287 | 0.5143 | 0.1746 |
| `A2_GileTorsoLock` | 11.081 | 34.655 | 0% | 0.0013 | 0.1026 | 0.6003 | 0.1746 |
| `A3_AdaptiveColor` | 3.495 | 5.315 | 0% | 0.0026 | 0.1490 | 0.6093 | 0.2179 |
| `A4_FullProposed` | 3.518 | 5.32 | 0% | 0.0026 | 0.4280 | 0.9071 | 0.3104 |

## 3. Phát hiện quan trọng từ kiểm tra trực quan tập `dev`
Khi kiểm tra trực quan các strip `ablation_*.png`, phát hiện dùng `warped_prod_mask` (2D) làm vùng áp dụng màu tạo viền gờ ở gấu áo và tam giác xám ở vai nền trắng. Đã nâng cấp `color_preserve.py` dùng **mặt nạ áo 3D thực tế từ Male YOLO26s-seg (`synth_cloth_mask`)** trước khi khóa phiên bản đánh giá cuối.