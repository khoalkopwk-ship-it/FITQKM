# Các hạn chế và lỗi còn tồn tại — Giai đoạn 4 (Huấn luyện lại Person Segmentation mẫu nam)

1. **Giới hạn kích thước dữ liệu theo từng nhóm nhỏ**:
   - Tập `upper_male_data` sau khi lọc cực nghiêm ngặt và khử trùng lặp (`dHash ≤ 5`) còn **370 ảnh** (266 train / 49 val / 55 test). Một số nhóm như `Jackets_Vests` (16 train / 3 val / 3 test) và `Suiting` (2 train) có số lượng mẫu ít hơn `Tees_Tanks` (90 train / 17 test).
   - Dù kết quả hiện tại đạt **97,05% Mean IoU** và **93,30% Min IoU**, nếu mở rộng sang ảnh ngoại cảnh (nền phức tạp ngoài studio) sẽ cần bổ sung thêm mẫu nam đứng chính diện trên nền đa dạng.

2. **Thư mục chạy dở dang `upper_runs/train_upper_male/`**:
   - Thư mục `upper_runs/train_upper_male/` chỉ chạy tới epoch 5 trước khi dừng theo yêu cầu người dùng; checkpoint chính thức đang được điều hướng trong `upper_core.py` là `upper_runs/train_upper_male_strictaug/weights/best.pt` (80 epoch đầy đủ).

3. **Quan sát E2E ở các tầng sau (Warping & Inpainting — ngoài phạm vi Person Seg)**:
   - Khi thử áo thun ngắn lên người đang mặc áo ba lỗ dài (`T-shirt Replace`), viền gấu áo cũ sát quần đôi lúc để lại dải màu nhạt do bộ inpainting cổ điển khó tái tạo đường chuyển tiếp giữa áo cũ và quần.
   - Khi thử áo `Hoodie` có mũ lớn, phần mũ phía trên vai bị `piecewise_affine` kéo sát vào vùng cổ; cần tách riêng vùng mũ (`hood` semantic region) ở vòng cải tiến Giai đoạn 3/5 tiếp theo.
   - Ở `Blazer Layer Mode`, độ rộng tay áo vest trên cẳng tay trần còn hơi bó nhẹ so với tay áo sơ mi ngắn bên trong.
