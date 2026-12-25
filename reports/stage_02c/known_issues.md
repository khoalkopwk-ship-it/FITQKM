# Danh sách Lỗi & Hạn chế Kỹ thuật — Giai đoạn 2C.0

## Mức ưu tiên P0 (Ảnh hưởng trực tiếp độ chính xác & hành vi ứng dụng)

1. **`DEFAULT_WEIGHTS` trong `product_model.py:10` trỏ tới bản pilot cũ chưa duyệt**
   - Hiện trạng: `product_runs/best.pt` (`sha256: 86ce9d01...`, `status=pilot_not_approved`, `best_epoch=3`) trùng hoàn toàn với `product_best_pilot.pt`.
   - Trong khi checkpoint đã train trên 30 nhãn duyệt nằm tại `product_runs/pilot_approved/best.pt` (`sha256: da9a7330...`, `best_epoch=20`).
   - Tác động: Chạy `desktop.py` chọn `Product U-Net (pilot)` mà không chọn tay `Weights áo` sẽ nạp nhầm checkpoint epoch 3 cũ.
   - Hướng xử lý: Không ghi đè file cũ; cập nhật đường dẫn mặc định có kiểm soát và hiển thị rõ tên/status checkpoint đang dùng trong giao diện.

2. **Product U-Net bị Shortcut Learning về cực tính độ sáng trên ảnh tương phản thấp (`tshirt_011.jpg`, IoU 26,72%)**
   - Nguyên nhân: 15/15 ảnh tập Train có $L_{\text{fg}} < L_{\text{bg}}$ (14/15 có $\Delta E \ge 37,1$); `augment()` chỉ tạo nền sáng phẳng `[195, 255]`.
   - Tác động: Khi áo trắng nằm trên nền xám nhạt tối hơn vải có gradient ánh sáng, U-Net nhận nhầm nền tối thành áo và bỏ sót vải trắng (`pred_border_frac = 21,7%`, `prob_uncertain_frac = 54,9%`).
   - Hướng xử lý: Cải tiến Data Augmentation tại bước 2C.2 (thay nền gần màu vải, cực tính đảo, gradient, bóng đổ, giảm tương phản) và kiểm chứng không rò rỉ dữ liệu test.

3. **Boundary F1 của Product U-Net thấp (66,44% trên Pilot Test; 73,52% trên Val) do nút thắt 192×192**
   - Nguyên nhân: `SIZE = 192` làm 1 pixel đặc trưng tương ứng 5,2–7,8 px trên ảnh lớn (vượt dung sai BF1 4–7 px); `augment()` chạy sau `letterbox(192)`; loss chưa tối ưu biên; chưa có hậu xử lý biên.
   - Hướng xử lý: So sánh độ phân giải 192/256/384/512 (2C.3), nghiên cứu Boundary Loss (2C.4), và Boundary Refinement (2C.5).

## Mức ưu tiên P1 (Ổn định thuật toán & huấn luyện)

4. **`lab_seed` / `auto` / `grabcut` sụp đổ trên ảnh cắt sát viền có bóng đổ (`shirt_short_009.jpg`, IoU 1,57%–2,05%)**
   - Nguyên nhân: Pixel cổ áo và bóng đổ chạm viền ảnh làm phình độ phân tán viền (`spread`), đẩy ngưỡng `lab_seed` lên quá cao khiến flood-fill ăn xuyên qua áo trắng.
   - Hướng xử lý: Cải tiến cơ chế lọc ngoại lai viền + Hybrid quality-gated fallback tại bước 2C.6.

5. **Thiếu cơ chế phát hiện mask bất thường không cần Ground Truth lúc inference**
   - Quan sát thực nghiệm: Ca lỗi nặng `tshirt_011.jpg` có tín hiệu cảnh báo rất rõ (`pred_border_frac = 21,7%`, `prob_uncertain_frac = 54,9%`, `mean_entropy = 0,677`) nhưng `analyze_product()` hiện chưa khai thác các tín hiệu này để kích hoạt tinh chỉnh/dự phòng.
   - Hướng xử lý: Xây dựng bộ đánh giá chất lượng không cần GT & Hybrid gating tại bước 2C.6.

6. **Ngân sách huấn luyện nhỏ & thiếu theo dõi `val_boundary_f1` trong `train_product.py`**
   - Hiện trạng: Chỉ 7 batch/epoch (~140 bước tại best epoch 20), xác suất đầu ra còn mềm (`entropy ≈ 0,56`), chọn checkpoint chỉ dựa trên `val_iou`, và `SIZE=192` bị hardcode.
   - Hướng xử lý: Tham số hóa `size`, tăng số bước/epoch hợp lý + AMP, log đầy đủ `val_iou`, `val_dice`, `val_boundary_f1` tại 2C.2–2C.3.

## Mức ưu tiên P2 (Dữ liệu, chuẩn hóa đánh giá & vệ sinh repo)

7. **Sai lệch lịch sử giữa `train_summary.json` (`test=9`) và `labels.csv` (`test=10`)**
   - Ghi nhận minh bạch trong báo cáo; tất cả các lần huấn luyện mới từ 2C.2 trở đi sẽ ghi nhận đúng `labels_sha256` và số lượng split hiện tại.

8. **Chênh lệch độ phân giải đánh giá giữa `train_product.evaluate()` (độ phân giải gốc) và `evaluate_product.py` (`LIMIT = 1000`)**
   - Cần giữ nhất quán quy ước và bổ sung đầy đủ Precision, Recall, Boundary Precision, Boundary Recall, Min/Median vào `evaluate_product.py`.

9. **Thiếu `ImageOps.exif_transpose()` khi đọc file mask trong `processing.read_mask()` và `product_dataset.py`**
   - Chưa gây lỗi trên 100 ảnh hiện tại (vì 0 ảnh có EXIF $\ne 1$), nhưng cần bổ sung để an toàn với ảnh/mask từ nguồn ngoài.

10. **Cỡ mẫu GT còn nhỏ (30 ảnh) và thiếu một số nhóm trang phục trong phạm vi**
    - Hiện mới có 30/95 ảnh được duyệt GT; 3 nhóm (`09_Polo_tay_dai`, `10_Ao_len`, `11_Hoodie`) chỉ có 4 ảnh gốc; chưa có thư mục riêng cho `Áo thun cổ V`, `Áo thun oversize`, `Sweatshirt`, `Áo khoác có khóa kéo`, `Áo ba lỗ`; chưa có tập Final Test độc lập mới.
    - Hướng xử lý: Lập kế hoạch mở rộng tại bước 2C.7 (sẽ dừng xin người dùng duyệt GT và bổ sung dữ liệu).

11. **Tệp nén lớn untracked `FITQKM_Stage2C_Input.zip.zip` (422,8 MB) trong `D:\ThuAo`**
    - Không tự ý xóa; lưu ý không để bị `git add` nhầm vào repository.
