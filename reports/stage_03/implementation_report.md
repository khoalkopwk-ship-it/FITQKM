# Báo cáo Giai đoạn 3 — Garment Semantic Analysis & Landmark Detection

- **Trạng thái**: `PASSED` (Ngày: 2026-12-25)
- **Module triển khai**: [semantics.py](file:///d:/ThuAo/core/garment_analysis/semantics.py)

## 1. Mục tiêu & Hiện trạng trước cải tiến
Phiên bản cũ chỉ dò 13 điểm mốc dọc theo đường bao ngoài của mask (`fit_contour`), dẫn tới 2 hạn chế lớn: (i) ép đặt 4 điểm cửa tay giả lên áo không tay (gile/ba lỗ) và (ii) nhầm viền cổ phía sau trên đường bao ngoài là đáy cổ trước.

## 2. Phương pháp triển khai
1. **Chuẩn hóa Schema (`GarmentAnalysis`)**: Gồm `garment_type`, `sleeve_type`, `neckline_type`, `wear_mode` (`replace`/`layer`), `landmarks`, `visibility` (`visible`/`occluded`/`uncertain`/`not_applicable`), `confidence`, `coordinate_space` và `semantic_regions` (`torso_front`, `inner_back_collar`, `front_neckline_band`, `sleeve_left`, `sleeve_right`, `hem_band`, `front_opening`).
2. **Bảo toàn cấu trúc áo không tay**: Với `gile` / `tank_top`, 4 mốc `cuff_*` được gắn `None` và `visibility = "not_applicable"`, không đặt mốc giả.
3. **Phát hiện đường cổ trước bằng kết hợp RGB + Mask (`_detect_front_neckline_rgb_mask`)**:
   - Kết hợp biên độ gradient Sobel theo trục dọc $\nabla_y$ trên không gian CIELAB và chênh lệch màu sắc giữa hốc cổ sau tối/lệch sắc so với vải thân trước.
   - Quy hoạch động (DP) truy vết đường cong cổ trước mượt và tách riêng mặt nạ `inner_back_collar` (phần cổ sau cần ẩn khi mặc lên người) cùng `front_opening` (vùng mở chữ V cho Layer Mode).

## 3. Kết quả thực nghiệm trên 30 sản phẩm Ground Truth đã duyệt
| Chỉ số | Kết quả thực đo |
|---|---:|
| Số sản phẩm đánh giá | 30 (10 nhóm trang phục) |
| Độ chính xác suy luận `sleeve_type` tự động (không gợi ý nhóm) | **90,0%** (27/30) |
| Độ chính xác gắn nhãn `not_applicable` cho cửa tay áo không tay (Gile) | **100,0%** (3/3) |
| Độ dịch chuyển trung bình đáy cổ trước (RGB+Mask so với đường bao ngoài) | **+26,04 px** |
| Tỷ lệ diện tích `inner_back_collar` tách được trung bình | **0,79%** diện tích áo |
| Độ tin cậy trung bình đường cổ trước | **0,98** |

- Hình ảnh minh chứng: [stage3_garment_semantics_grid.png](file:///d:/ThuAo/reports/stage_03/figures/stage3_garment_semantics_grid.png)
- Số liệu từng ảnh: [metrics_after.csv](file:///d:/ThuAo/reports/stage_03/metrics_after.csv), [summary.json](file:///d:/ThuAo/reports/stage_03/summary.json).

## 4. Hạn chế & Ghi nhận trung thực
- Chưa có bộ nhãn Ground Truth tọa độ 13 điểm mốc gán tay độc lập nên chưa tính PCK@0.05/0.10 theo nhãn tay; hiện đã đo độ dịch đáy cổ trước so với baseline đường bao, độ chính xác phân loại kiểu tay, tỷ lệ `not_applicable` và chi phí khớp DP.
- Bước tiếp theo khi mở rộng đồ án: bổ sung bộ gán nhãn điểm mốc độc lập để đo PCK/NME pixel tuyệt đối.
