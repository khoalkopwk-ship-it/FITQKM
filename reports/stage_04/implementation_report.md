# Báo cáo Giai đoạn 4 — Phân tích Thân người, Kiểm tra Đầu vào & Body Anchors

- **Trạng thái**: `PASSED` (Ngày: 2026-12-25)
- **Module triển khai**: [body.py](file:///d:/ThuAo/core/human_analysis/body.py)

## 1. Kiến trúc Pipeline
`Ảnh người mẫu → YOLO26s-seg (upper baseline, giữ nguyên trọng số) → Mask Refinement (OpenCV/SciPy) → Cắt áo đang mặc & phân tích Stage 3 → YOLO26n-pose (COCO 17 khớp) → Input Condition Validator → Adaptive YCrCb/CIELAB Skin & Anatomical Parsing → Body Anchors`

## 2. Bộ kiểm tra điều kiện đầu vào (`validate_person_input`)
Kiểm tra nghiêm ngặt toàn bộ điều kiện Mục III.2: đúng 1 người, đủ khớp vai–khuỷu–hông (`conf >= 0,35`), độ rộng vai hợp lệ, độ nghiêng vai $\le 20^\circ$, hai tay không bắt chéo/khoanh trước ngực, cảnh báo khi giơ tay hoặc đút tay vào túi, cảnh báo khi thiếu cổ tay hoặc cắt sát hông.

## 3. Phân vùng cơ thể & Body Anchors (`compute_body_anchors`)
- **Adaptive Skin Sampling**: Lấy mẫu màu da trong không gian CIELAB + YCrCb trực tiếp từ vùng mặt của từng người mẫu (không dùng màu da cố định), tách riêng `face`, `hair`, `neck_skin`, `arm_skin`, `hand`, `lower_body`, `background`.
- **Body Anchors độc lập hình dạng áo cũ**: Vị trí cổ, vai, nách, gấu và cửa tay đích kết hợp pose cơ thể với kiểu dáng áo mới (cho phép áo oversize mở rộng hơn áo cũ, áo dài tay kéo tới cổ tay pose khi người mẫu đang mặc áo tay ngắn, áo gile/ba lỗ không ép theo cửa tay cũ).

## 4. Kết quả thực nghiệm trên 27 ảnh người thật (`real_test/input/`)
| Chỉ số | Kết quả thực đo |
|---|---:|
| Tổng ảnh người thật kiểm thử | 27 |
| Chạy hoàn tất pipeline phân tích | 24/27 (3 ảnh YOLO không phát hiện đúng 1 áo do áo trùng nền/2 người) |
| Phân loại điều kiện đầu vào (`ok` / `warning` / `rejected`) | **7 `ok` / 7 `warning` / 13 `rejected`** |
| Phát hiện & cảnh báo ca giơ tay (`04_ao-dai-tay-trang-nang-tay`) | **PASS (`True`)** |
| Từ chối ca khoanh tay (`03_ao-dai-tay-trang`), nhiều người (`01_hoa-tiet-do`), mất hông (`01_ao-thun-den`) | **3/3 PASS (Từ chối rõ lý do)** |
| Thời gian xử lý trung vị | **0,2965 s** |

- Minh chứng trực quan: [stage4_human_parsing_grid.png](file:///d:/ThuAo/reports/stage_04/figures/stage4_human_parsing_grid.png)
- Dữ liệu chi tiết: [metrics_after.csv](file:///d:/ThuAo/reports/stage_04/metrics_after.csv), [summary.json](file:///d:/ThuAo/reports/stage_04/summary.json).
