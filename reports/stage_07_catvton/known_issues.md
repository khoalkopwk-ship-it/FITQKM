# Các hạn chế và lỗi còn tồn tại — CatVTON Offline Engine (Giai đoạn 5/7)

1. **Chuyển từ áo tay dài sang áo tay ngắn (`long → short`)** (quan sát trên Kịch bản 2 — `Polo Replace`):
   - Khi người mẫu đang mặc áo dài tay kín cổ tay mà thử áo polo ngắn tay, CatVTON có xu hướng giữ dạng tay dài thay vì tự sinh hoàn toàn hai cẳng tay trần mới (vì phần mask cẳng tay vẫn gợi hình ống tay dài).
   - *Hướng cải tiến*: mở rộng mask cẳng tay thành vùng nền chữ nhật thoáng hơn (như VITON-HD agnostic arm box) khi `old_sleeve == 'long'` và `new_sleeve == 'short'`, hoặc thử nghiệm phương án dự phòng **FitDiT** nếu cần xử lý triệt để trường hợp tay dài → tay ngắn.

2. **Đổi áo màu rất tối sang áo màu rất sáng (đen → kem/be)** (quan sát trên Kịch bản 4 — `Sweater Replace`):
   - Độ chân thực vải len 3D rất tốt nhưng tông màu áo kem bị ngả nâu ấm hơn so với áo sản phẩm gốc (`ΔE_ab = 11,1`) do ảnh hưởng ngữ cảnh ánh sáng tối của bộ đồ đen xung quanh.

3. **Thời gian suy luận ở độ phân giải chuẩn `768×1024`**:
   - Để giữ đúng phân phối độ phân giải huấn luyện của `mix-48k-1024` (tránh lệch màu/độ sáng ở độ phân giải nhỏ hơn), chế độ `CatVTON Nhanh` (`768×1024`, 20 bước) mất trung bình **`30,4 giây/ảnh`** trên RTX 3060 12 GB (cao hơn mục tiêu 10 giây của xử lý ảnh cổ điển; vẫn cho phép người dùng chuyển sang `Classic DIP Baseline` chạy `1,6 giây/ảnh` hoặc nhấn nút **Hủy** ngay giữa bước denoising).

4. **Trọng số pretrained ~4,1 GB lưu ngoài Git**:
   - Thư mục `models/pretrained/` đã được đưa vào `.gitignore` (không đẩy lên GitHub vì vượt giới hạn dung lượng tệp); để chạy offline trên máy mới cần sao chép `models/pretrained/catvton/` hoặc tải lại 1 lần từ HuggingFace (`zhengchong/CatVTON`, `booksforcharlie/stable-diffusion-inpainting`, `stabilityai/sd-vae-ft-mse`).
