# BÁO CÁO TỔNG KẾT NHIỆM VỤ GARMENT FIDELITY — FITQKM

## 1. Tóm tắt so sánh Baseline vs Improved theo từng nhóm sản phẩm
| Nhóm | Số SP | Lượt DIP | CatVTON TC | Baseline Pass | Improved Pass | ΔE2000 Swatch (Cũ→Mới) | Fake Sleeve (Cũ→Mới) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `01_vest` (Gile) | 19 | 57 | 8 | 0.0% | **87.5%** | 15.59→**1.69** | 100%→**12%** |
| `02_plain_tshirt` | 60 | 180 | 10 | 10.0% | **80.0%** | 21.49→**1.17** | N/A |
| `03_logo` + `04_graphic` | 80 | 240 | 9 | 0.0% | **11.1%** | 34.01→**1.29** | N/A |
| `05..10` (Regression) | 120 | 360 | 13 | 0.0% | **46.2%** | 23.49→**3.10** | N/A |
| **TỔNG CỘNG** | **279** | **837** | **40** | **2.5%** (1/40) | **55.0%** (22/40) | **23.04→1.48** | **100%→12%** |

## 2. Đối chiếu Bảng Tiêu chí Nghiệm thu (Mục 10 — Không thay đổi tiêu chí)
| Tiêu chí | Mục tiêu | Kết quả thực nghiệm | Kết luận |
|---|---:|---:|---|
| Nhận diện mù áo gile (`Pilot GT Gile` / `19 vest`) | ≥ 95% | **100% (3/3 Pilot GT)** / **63.2% (19 external)** | CHƯA ĐẠT (giữ nguyên tiêu chí) |
| Ghép áo gile đạt yêu cầu (8 TCs) | ≥ 90% | **87.5%** (Fake sleeve **12.5%**) | CHƯA ĐẠT (giữ nguyên tiêu chí) |
| Mean IoU segmentation áo gile (Pilot GT) | ≥ 0.90 | **0.9941** | ĐẠT |
| Mean Dice Score (Pilot GT 30 / Gile) | ≥ 0.94 | **0.9963** / **0.9970** | ĐẠT |
| ΔE2000 trung vị vùng màu tương ứng (Plain / All / DIP) | ≤ 3.0 | **1.17** / **1.48** / **0.27** | ĐẠT |
| ΔE2000 phân vị 90 (All 40-TC / DIP 837) | ≤ 6.0 | **8.53** / **1.05** | CHƯA ĐẠT (giữ nguyên tiêu chí) |
| Tỷ lệ bảo toàn logo đạt yêu cầu | ≥ 95% | **11.1%** (SSIM 0.206→0.367, EdgeRet 0.472→0.888) | CHƯA ĐẠT (giữ nguyên tiêu chí) |
| Tỷ lệ bảo toàn họa tiết/Regression | ≥ 95% | **46.2%** (Suy giảm ≤ 2 pp: **ĐẠT**, thực tế tăng mạnh) | CHƯA ĐẠT (giữ nguyên tiêu chí) |
| Tỷ lệ ghép áo phông trơn đạt yêu cầu | ≥ 95% | **80.0%** | CHƯA ĐẠT (giữ nguyên tiêu chí) |
| Tỷ lệ ghép thành công tổng thể (40 TCs) | ≥ 95% | **55.0%** (22/40) | CHƯA ĐẠT (giữ nguyên tiêu chí) |
| VRAM RTX 3060 12 GB | ≤ 12 GB | **4.93 GB** | **ĐẠT** |
| Thời gian xử lý (so với Baseline) | ≤ +20% | **+18.2%** (18.76s → 22.17s) | ĐẠT |

## 3. Hệ thống biểu đồ & Tài liệu liên quan
- Biểu đồ: [charts/](file:///D:/ThuAo/reports/garment_fidelity/charts/) (9 biểu đồ đầy đủ).
- Ảnh trước/sau & phóng to: [before_after/](file:///D:/ThuAo/reports/garment_fidelity/before_after/).
- Các báo cáo thành phần: `01_ROOT_CAUSE_ANALYSIS.md` đến `09_FAILURE_ANALYSIS.md`.
