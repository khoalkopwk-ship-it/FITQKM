# FITQKM — Kế hoạch Giai đoạn 2C: Cải tiến Product Segmentation

- **Phiên bản**: 2C.0 (khởi lập ngày 2026-12-25)
- **Nhánh phát triển**: `refactor/desktop-virtual-tryon`
- **Commit baseline**: `f3b4f32`

---

## 1. Mục tiêu Giai đoạn 2C

Cải thiện chất lượng phân vùng ảnh sản phẩm (Product Segmentation) về đồng thời 4 khía cạnh:
1. Độ ổn định trên ảnh tương phản thấp (áo trắng/sáng trên nền xám/trắng, cực tính sáng đảo, bóng đổ).
2. Khả năng tổng quát hóa trên các kiểu dáng thân trên nam (10+ nhóm trang phục).
3. Độ chính xác đường biên (`Boundary F1` tăng từ 66,44% hướng đến 90%).
4. Cơ chế kiểm tra chất lượng mask không cần Ground Truth và kết hợp lai (Hybrid) có kiểm soát.

### Chỉ tiêu nghiệm thu đề xuất (2C.9)
- Mean IoU: hướng đến 95%, tối thiểu 90%.
- Mean Dice: hướng đến $\ge 95\%$.
- Boundary F1 (tolerance `max(1, round(0.005 * hypot(H, W)))`): hướng đến 90%.
- Min IoU trên bộ ảnh hợp lệ: hướng đến $\ge 85\%$.
- Thời gian suy luận (warm, RTX 3060): $< 1{,}0\text{ s}$.
- Đánh giá trên **Tập Final Test độc lập mới** (tập 10 ảnh Pilot Test hiện tại chỉ dùng làm **Benchmark phát triển đã được quan sát**).

---

## 2. Thứ tự triển khai có kiểm soát (Ablation-friendly)

Mỗi bước chỉ thay đổi 1 nhóm biến số có kiểm soát, lưu riêng kết quả vào thư mục chạy mới (`product_runs/exp_2cX_...`), tuyệt đối không ghi đè `product_runs/pilot_approved/best.pt`.

| Bước | Nội dung | Biến số thay đổi | File dự kiến chỉnh sửa / thêm | Điều kiện chuyển bước |
|---|---|---|---|---|
| **2C.0** | Kiểm kê, toàn vẹn dataset, tái lập baseline & phân tích lỗi | Không sửa thuật toán | `PROJECT_STATUS.md`, `reports/stage_02c/*` | Tái lập khớp 100% baseline + 26/26 test PASS |
| **2C.1** | Bộ phân loại trường hợp khó (Hard-case Taxonomy) & manifest đặc tính | Thêm manifest đặc tính khó cho 95 ảnh đơn lẻ (không sửa GT/ảnh gốc) | `datasets/manifests/product_hard_cases.csv` (hoặc script gắn thẻ tự động + kiểm tra mắt) | Gắn thẻ đầy đủ 30 ảnh GT + phân loại 65 ảnh chưa duyệt; rà lỗi kỹ thuật cơ bản (`DEFAULT_WEIGHTS`, EXIF mask) |
| **2C.2** | Cải thiện Data Augmentation (Train only) | Giữ nguyên kiến trúc `ProductUNet` + `SIZE=192` + `BCE+Dice` + cùng 15/5 split; chỉ nâng cấp `augment()` (nền gần màu vải, cực tính sáng đảo, gradient, bóng đổ, tương phản thấp, JPEG/noise/blur) + tăng bước huấn luyện hợp lý | `train_product.py`, `test_product_stage2b.py` (thêm unit test augmentation) | Test augmentation PASS; Val IoU & Val Boundary F1 cải thiện rõ so với baseline 192×192 |
| **2C.3** | So sánh độ phân giải Product U-Net (`192`, `256`, `384`, `512`) | Parameterize `size`, AMP CUDA, batch size theo VRAM, ghi `size` + metadata vào checkpoint, giữ tương thích ngược checkpoint 192 | `product_model.py`, `train_product.py`, `evaluate_product.py`, `desktop.py`, `test_product_stage2b.py` | Bảng so sánh Val IoU, Val Dice, Val BF1, VRAM, thời gian train/infer cho các mức độ phân giải |
| **2C.4** | Nghiên cứu Loss Function | Giữ độ phân giải & augmentation tốt nhất từ 2C.3; so sánh `BCE`, `BCE+Dice`, `BCE+Dice+Boundary`, `Focal/Tversky` | `train_product.py`, `test_product_stage2b.py` | Chọn loss theo Validation (IoU + BF1), ghi rõ công thức & thực nghiệm |
| **2C.5** | Boundary Refinement (hậu xử lý không làm hỏng cấu trúc áo) | So sánh adaptive threshold, CC filtering, hole-filling có điều kiện, morphology thích nghi theo kích thước, edge-aware Guided Filter | `product_seg.py`, `processing.py`, `test_product.py` | Tăng Boundary F1 trên Validation mà không mất khe tay/lỗ tay gile/cổ V/ve áo |
| **2C.6** | Hybrid Product Segmentation (Quality-gated) | Xây dựng bộ đánh giá chất lượng mask không cần GT (diện tích, chạm biên, CC, uncertainty/entropy, đồng thuận phương pháp, hỗ trợ biên ảnh gốc) & cơ chế fallback/cảnh báo | `product_seg.py`, `processing.py`, `desktop.py`, `test_product.py` | Không dùng GT lúc inference; giảm thiểu mask sụp đổ nghiêm trọng; cảnh báo rõ ca bất định |
| **2C.7** | Mở rộng Ground Truth Dataset (cần người dùng duyệt nhãn) | Kiểm tra trùng/gần trùng trên 65 ảnh chưa duyệt + bổ sung nhóm thiếu; lập split Train / Val / Observed Dev Benchmark (10 ảnh cũ) / Final Independent Test (khóa danh sách) | `product_labeler.py` (nếu cần cải tiến nhẹ), `datasets/product_gt_expanded/` | **Checkpoint dừng hỏi người dùng** để duyệt GT mới và chốt tập Final Test |
| **2C.8** | So sánh Pretrained Model (nếu U-Net tự train chưa đạt mục tiêu) | Thử 1–2 ứng viên phù hợp RTX 3060 12 GB (ví dụ U-Net pretrained encoder / DeepLabV3+ / U²-Net / BiRefNet) kèm kiểm tra license, SHA-256, offline | Module riêng trong `product_model.py` hoặc nhánh tùy chọn | Báo cáo so sánh đầy đủ chất lượng, tốc độ, VRAM, khả năng giải thích |
| **2C.9** | Nghiệm thu Giai đoạn 2C | Đánh giá cuối trên Final Test độc lập, vẽ biểu đồ, hoàn thiện báo cáo 2C | `reports/stage_02c/*`, `PROJECT_STATUS.md` | Đạt chỉ tiêu hoặc báo cáo rõ giới hạn & xin quyết định người dùng |

---

## 3. Khung phân loại trường hợp khó (Chuẩn bị cho 2C.1)

Danh sách thuộc tính khó sẽ được gán cho từng ảnh sản phẩm (dựa trên phân tích ảnh gốc, không dùng dự đoán của mô hình):
- **Tương phản & màu nền**: `low_contrast_white_on_white`, `low_contrast_white_on_gray`, `inverted_brightness_polarity` ($L_{\text{fg}} > L_{\text{bg}}$), `dark_on_dark`, `gradient_or_vignette_bg`, `complex_or_noisy_bg`.
- **Chi tiết bề mặt & ánh sáng**: `multicolor_print_or_logo`, `strong_or_soft_drop_shadow`, `high_reflectance_fabric`, `soft_or_blurred_boundary`, `jpeg_compression_artifacts`.
- **Cấu trúc hình học trang phục**: `sleeves_close_to_torso`, `narrow_armpit_gap`, `oversize_silhouette`, `v_neck`, `polo_or_shirt_collar`, `open_front_lapel_blazer`, `gile_large_armholes`, `hoodie_hood_and_drawstrings`, `zipper_jacket`, `sleeveless_tank`.
- **Khung hình & định dạng**: `tight_crop_or_border_touch`, `off_center_product`, `wide_background_margin`, `png_alpha_channel`.

---

## 4. Ghi chú về tệp báo cáo bắt buộc

- `metrics_after.csv`: **Chưa áp dụng tại 2C.0** (giai đoạn 2C.0 chỉ kiểm kê và tái lập baseline, chưa chỉnh sửa thuật toán hay huấn luyện lại; không tạo số liệu giả). Sẽ được tạo bắt đầu từ bước 2C.2 sau khi có mô hình cải tiến thực nghiệm.
