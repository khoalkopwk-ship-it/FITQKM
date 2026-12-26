# BÁO CÁO ĐÁNH GIÁ BASELINE (TRƯỚC CẢI TIẾN)

## 1. Cấu hình cố định
- **Tập dữ liệu khóa cứng**: `datasets/garment_fidelity_test/` — **279 sản phẩm thực tế độc lập** (`dev=85`, `final_test=194`) × **20 người mẫu nam đứng thẳng chính diện** = **837 cặp ghép khóa cứng** + **30 Pilot GT đã duyệt**.
- **Seed**: `42`, **CatVTON steps**: `16`, **Framing Baseline**: `upper_roi` crop ON, **Color Preservation**: `none`, **Logo/Detail Preservation**: `OFF`, **Blind Recognition**: `category_hint=None`.
- **Thư mục lưu kết quả gốc**: [evaluation/garment_fidelity/baseline/](file:///D:/ThuAo/evaluation/garment_fidelity/baseline/summary.json).

## 2. Kết quả Baseline định lượng
| Hạng mục | Chỉ số Baseline | Nhận xét |
|---|---:|---|
| Part A — Product Seg OK (279 SP) | **100.0%** (279/279) | Ổn định 100%, không crash |
| Part A — Pilot GT 30 Mean IoU / Dice | **99.27%** / **99.63%** | Rất cao, không cần train lại U-Net |
| Part A — Pilot GT Gile Mean IoU / Dice | **99.41%** / **99.70%** | Mask áo gile đã đạt >99% IoU |
| Part A — Nhận diện mù áo Gile (`category_hint=None`) | **0.0%** (0/19) | **Thất bại hoàn toàn**: 19/19 gile bị gán nhầm `tshirt_long` |
| Part B — Classic DIP (837 cặp) OK Rate | **100.0%** | 837/837 chạy thành công |
| Part B — Classic DIP Median / P90 ΔE2000 | **0.72** / **2.43** | Màu chuẩn nhưng phẳng 2D |
| Part B — Classic DIP Vest Fake-Sleeve Rate | **98.2%** | Gần 100% sai hình học do nhận nhầm dài tay |
| Part C — CatVTON 40-TC Overall Pass | **1/40 (2.5%)** | Lệch màu & mất logo nghiêm trọng |
| Part C — CatVTON Gile Pass / Fake-Sleeve Rate | **0.0%** / **100.0%** | 8/8 gile bị mọc tay áo giả |
| Part C — CatVTON Plain Tee Median ΔE2000 | **21.49** | Vượt xa mục tiêu ≤ 3 |
| Part C — CatVTON All 40-TC Median / P90 ΔE2000 | **23.04** / **41.12** | Áo đen bị biến thành màu be/nâu |
| Part C — CatVTON Logo SSIM / Edge Retention | **0.2061** / **0.4720** | Logo nhỏ & chữ in bị mất/nhòe |
| Part C — Thời gian trung vị (warm) | **18.76 s** | Trên RTX 3060 12 GB |
| Part C — Peak VRAM / RAM | **5048.4 MB** / **873.6 MB** | Trong giới hạn 12 GB VRAM |

## 3. Kết luận Baseline
Baseline xác minh rõ 3 lỗi chí mạng nằm ở **hậu phân vùng** (geometry classifier, agnostic mask, ROI framing & color/detail post-processing), KHÔNG nằm ở mô hình ResNet18-UNet 384 (99,41% IoU trên gile) hay Male YOLO26s-seg (97,05% IoU).
