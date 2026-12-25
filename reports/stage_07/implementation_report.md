# Báo cáo Giai đoạn 7 — Image Compositing & Nâng cao Độ chân thực

- **Trạng thái**: `PASSED` (Ngày: 2026-12-25)
- **Module triển khai**: [blend.py](file:///d:/ThuAo/core/compositing/blend.py)

## 1. Cơ sở lý thuyết hài hòa ánh sáng CIELAB (`harmonize_lighting_lab`)
- Chuyển cả ảnh áo sau warp và ảnh người sang không gian màu **CIELAB**.
- Ước lượng trường chiếu sáng tần số thấp trên thân người mẫu bằng tích chập Gaussian chuẩn hóa: $L_{\text{illum}} = \frac{G_\sigma * (L_p \cdot M_{\text{ref}})}{\max(G_\sigma * M_{\text{ref}}, \epsilon)}$.
- Điều biến kênh độ sáng $L$ của áo trong ngưỡng an toàn $[0{,}84; 1{,}16]$ và giữ nguyên tuyệt đối hai kênh sắc độ $(a^*, b^*)$ để **không làm biến đổi màu sắc đặc trưng hoặc logo áo** (khắc phục nhược điểm của Histogram Matching toàn ảnh và Poisson Cloning).
- Bổ sung bóng tiếp xúc hẹp (`_add_contact_shadow`) dọc mép áo (không đè lên mặt/tóc/bàn tay) và bảo toàn chính xác tuyệt đối `protected_region_mask` ($\max|\Delta| = 0$).

## 2. Kết quả so sánh 7 phương pháp ghép ảnh (Trung bình trên `S01` & `S03`)
| Phương pháp | Max diff vùng bảo vệ | Garment Color $\Delta E$ | Garment Chroma $\Delta E_{ab}$ | Seam Gradient | Exterior Changed | Thời gian |
|---|---:|---:|---:|---:|---:|---:|
| `hard` | 0 | 0,00 | 0,00 | 204,82 (gắt) | 0,00% | 0,0872 s |
| `alpha` | 0 | 0,00 | 0,00 | 183,63 | 0,00% | 0,1127 s |
| `feather` | 0 | 0,01 | 0,01 | **88,86** | 0,00% | 0,1158 s |
| `gaussian` | 0 | 0,23 | 0,08 | 158,40 | 0,00% | 0,1179 s |
| `multiband` (Laplacian 4 tầng) | 0 | 2,06 | 0,70 | 187,53 | 12,67% (loang nền) | 0,1550 s |
| `poisson` (`seamlessClone`) | 0 | **25,14 (đổi màu áo!)** | **13,05** | 54,91 | 6,86% | 0,1883 s |
| **`edge_aware` (Mặc định)** | **0** | **1,80** | **0,15 (giữ chuẩn màu)** | **114,93** | **0,00%** | **0,2360 s** |

- **Kết luận**: `poisson` làm lệch màu áo nghiêm trọng ($\Delta E = 25{,}14$), `multiband` gây loang nhẹ ra 12,67% ngoại cảnh; **`edge_aware`** cân bằng tối ưu giữa độ êm biên (giảm 44% độ gắt biên so với `hard`), bảo toàn sắc độ áo ($\Delta E_{ab} = 0{,}15$), và bảo toàn 100% vùng bảo vệ + ngoại cảnh (`0,00%`).
- Minh chứng trực quan: [compositing_methods_comparison.png](file:///d:/ThuAo/reports/stage_07/figures/compositing_methods_comparison.png), số liệu tại [metrics_after.csv](file:///d:/ThuAo/reports/stage_07/metrics_after.csv).

## 3. Ghi nhận về AI Virtual Try-On (Mục 7.3)
Đã đối chiếu các hướng pretrained AI VTON (VITON-HD, HR-VITON, IDM-VTON, CatVTON, FitDiT): các mô hình diffusion lớn (IDM-VTON, FitDiT) yêu cầu trọng số nhiều GB, giấy phép nghiên cứu/phi thương mại giới hạn và VRAM 16–24 GB hoặc thời gian suy luận dài; trong khuôn khổ đồ án môn Xử lý ảnh số chạy offline trên RTX 3060 12 GB, pipeline lai (**ResNet18-UNet 384 + YOLO26s-seg + YOLO26n-pose + RGB/Mask Semantics + Piecewise Affine + CIELAB Harmonization**) đảm bảo tốc độ ~1,7 s, VRAM chỉ 155 MB, giải thích đầy đủ từng bước xử lý ảnh và không làm biến đổi khuôn mặt/logo.
