# Báo cáo Giai đoạn 8 — Đánh giá Mức độ Phù hợp Trực quan (Visual Fit Assessment)

- **Trạng thái**: `PASSED` (Ngày: 2026-12-25)
- **Module triển khai**: [visual_fit.py](file:///d:/ThuAo/core/evaluation/visual_fit.py)

## 1. Hệ tiêu chí định lượng có trọng số (Giải thích được)
| Tiêu chí | Trọng số | Cách tính định lượng |
|---|---:|---|
| Căn chỉnh vai (`shoulder_alignment`) | 20% | Tỷ lệ rộng vai đích / vai pose + sai lệch tâm vai |
| Căn chỉnh cổ áo (`neckline_alignment`) | 16% | Độ đồng trục ngang với trục thân + độ sâu cổ hợp lý |
| Chiều dài thân áo (`torso_length_fit`) | 14% | Tỷ lệ chiều dài vai–gấu so với vai–hông |
| Độ khớp tay áo (`sleeve_fit`) | 14% | Khoảng cách cửa tay đích tới cổ tay (tay dài) / khuỷu (tay ngắn) hoặc vòng nách (không tay) |
| Tỷ lệ rộng/dáng (`silhouette_proportion`) | 12% | Tỷ lệ bề rộng gấu áo so với vai theo kiểu dáng |
| Độ tự nhiên biến dạng (`warp_naturalness`) | 12% | Phạt theo Jacobian `fold_rate`, `anisotropy_stretch` và `landmark_nme` |
| Độ tin cậy pipeline (`pipeline_confidence`) | 12% | Kết hợp Input Validation, chất lượng mask sản phẩm (2C.6), confidence YOLO26s-seg và bất biến vùng bảo vệ |

## 2. Phân biệt rõ Phù hợp Trực quan vs Độ vừa vặn Vật lý
Hệ thống bắt buộc đính kèm thông báo minh bạch (`PHYSICAL_SIZE_DISCLAIMER`) trên cả giao diện Desktop và báo cáo JSON: chỉ đánh giá mức độ phù hợp trực quan 2D từ ảnh đơn, **không khẳng định size S/M/L/XL hay số đo vòng ngực vật lý** nếu không có chiều cao, số đo cơ thể và bảng size hiệu chuẩn.

## 3. Kết quả thực nghiệm trên 12 kịch bản thử đồ thực tế
- Mean Visual Fit Score: **91,48 / 100** (Min: `85,2` trên `S05` pose cầm máy ảnh; Max: `96,0` trên `S07`).
- Dữ liệu: [summary.json](file:///d:/ThuAo/reports/stage_08/summary.json), [e2e_scenarios.csv](file:///d:/ThuAo/reports/stage_10/e2e_scenarios.csv).
